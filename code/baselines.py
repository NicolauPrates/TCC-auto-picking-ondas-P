"""
baselines.py
============
Pickers clássicos (não-neurais) de primeira chegada, para servir de linha de
base na comparação com a CNN.

Por que isso importa no TCC
---------------------------
Reportar "a CNN alcançou MAE de X us" isolado não diz nada: o leitor não sabe se
X é bom. A pergunta que a banca vai fazer é *"quanto disso a estatística
clássica já resolvia?"*. Os dois métodos abaixo são os padrões da literatura de
picking automático e rodam sem qualquer treinamento — eles quantificam o ganho
real trazido pelo aprendizado profundo.

Métodos implementados
---------------------
1. STA/LTA (Short-Term Average / Long-Term Average)
   Razão entre a energia média em uma janela curta e em uma janela longa, ambas
   terminando na amostra corrente. Quando a frente de onda chega, a janela curta
   "enche" de energia antes da longa e a razão dispara. O pick é a primeira
   amostra em que a razão cruza um limiar. É rápido e robusto, porém enviesado:
   a razão só cruza o limiar DEPOIS que energia suficiente entrou na janela
   curta, de modo que o pick tende a atrasar em relação ao onset verdadeiro.

2. AIC (Akaike Information Criterion, formulação de Maeda 1985)
   Trata o traço como duas séries autorregressivas distintas — ruído antes da
   chegada, sinal depois — e procura o ponto de divisão k que minimiza

       AIC(k) = k*log(var(x[:k])) + (n-k-1)*log(var(x[k:]))

   Não usa limiar nem parâmetro de janela, e é preciso na localização do onset.
   Em compensação é frágil se aplicado ao traço inteiro: qualquer transiente
   anterior à onda P cria um mínimo global espúrio.

3. HÍBRIDO STA/LTA -> AIC  (o baseline forte, e o padrão da prática)
   Usa o STA/LTA para uma estimativa grosseira e robusta, depois refina com AIC
   em uma janela estreita ao redor dela. Combina a robustez do primeiro com a
   precisão do segundo, e é contra este que a CNN deve ser comparada.

Todas as funções são vetorizadas sobre lotes (B, n) via somas cumulativas —
custo O(n) por traço, viável para os ~7,4 mil traços do conjunto de teste.
"""

from __future__ import annotations

import numpy as np

from data_loader import DT, T_START

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _trailing_mean(c: np.ndarray, length: int) -> np.ndarray:
    """Média móvel causal (janela terminando em i) a partir de um cumsum.

    `c` é o cumsum com zero à esquerda, shape (B, n+1). Retorna (B, n).
    As primeiras `length-1` posições usam janela truncada (divisor menor),
    o que evita descartar o início do traço.
    """
    b, n1 = c.shape
    n = n1 - 1
    idx = np.arange(n)
    lo = np.maximum(0, idx - length + 1)
    div = (idx - lo + 1).astype(np.float64)
    return (c[:, 1:] - c[:, lo]) / div


def _as_2d(x: np.ndarray) -> tuple[np.ndarray, bool]:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return x[None, :], True
    return x, False


def idx_to_us(idx: np.ndarray, t0: float = T_START, dt: float = DT) -> np.ndarray:
    """Converte índice de amostra para tempo absoluto em microssegundos."""
    return t0 + np.asarray(idx, dtype=np.float64) * dt


# --------------------------------------------------------------------------- #
# 1. STA/LTA
# --------------------------------------------------------------------------- #
def sta_lta_ratio(
    x: np.ndarray,
    sta_us: float = 1.0,
    lta_us: float = 10.0,
    dt: float = DT,
) -> np.ndarray:
    """Razão STA/LTA sobre a função característica de energia (x^2)."""
    x2d, _ = _as_2d(x)
    n_sta = max(1, int(round(sta_us / dt)))
    n_lta = max(n_sta + 1, int(round(lta_us / dt)))

    cf = x2d ** 2                                     # função característica
    c = np.concatenate([np.zeros((cf.shape[0], 1)), np.cumsum(cf, axis=1)], axis=1)
    sta = _trailing_mean(c, n_sta)
    lta = _trailing_mean(c, n_lta)
    return sta / np.maximum(lta, _EPS)


def sta_lta_pick(
    x: np.ndarray,
    sta_us: float = 1.0,
    lta_us: float = 10.0,
    threshold: float = 3.0,
    dt: float = DT,
    t0: float = T_START,
    guard_us: float = 2.0,
) -> np.ndarray:
    """Pick por primeiro cruzamento do limiar. Retorna tempos em us.

    `guard_us` ignora o trecho inicial do traço, onde a LTA ainda não acumulou
    estatística suficiente e a razão é numericamente instável.

    Se nenhuma amostra cruzar o limiar, cai para o argmax da razão — assim a
    função sempre devolve um pick (uma comparação justa não pode simplesmente
    omitir os casos difíceis).
    """
    x2d, was1d = _as_2d(x)
    r = sta_lta_ratio(x2d, sta_us, lta_us, dt)

    guard = max(1, int(round(guard_us / dt)))
    r_masked = r.copy()
    r_masked[:, :guard] = 0.0

    over = r_masked > threshold
    any_over = over.any(axis=1)
    first = np.argmax(over, axis=1)                   # primeiro True
    fallback = np.argmax(r_masked, axis=1)            # sem cruzamento
    idx = np.where(any_over, first, fallback)

    out = idx_to_us(idx, t0, dt)
    return out[0] if was1d else out


# --------------------------------------------------------------------------- #
# 2. AIC
# --------------------------------------------------------------------------- #
def aic_curve(x: np.ndarray) -> np.ndarray:
    """Curva AIC de Maeda, vetorizada. Bordas recebem +inf (nunca vencem)."""
    x2d, _ = _as_2d(x)
    b, n = x2d.shape

    z = np.zeros((b, 1))
    s1 = np.concatenate([z, np.cumsum(x2d, axis=1)], axis=1)
    s2 = np.concatenate([z, np.cumsum(x2d ** 2, axis=1)], axis=1)

    k = np.arange(1, n - 1, dtype=np.float64)          # divisões válidas
    n1 = k
    n2 = n - k

    m1 = s1[:, 1:n - 1] / n1
    v1 = s2[:, 1:n - 1] / n1 - m1 ** 2
    m2 = (s1[:, -1:] - s1[:, 1:n - 1]) / n2
    v2 = (s2[:, -1:] - s2[:, 1:n - 1]) / n2 - m2 ** 2

    v1 = np.maximum(v1, _EPS)
    v2 = np.maximum(v2, _EPS)
    aic = k * np.log(v1) + (n - k - 1) * np.log(v2)

    full = np.full((b, n), np.inf)
    full[:, 1:n - 1] = aic
    return full


def aic_pick(
    x: np.ndarray,
    dt: float = DT,
    t0: float = T_START,
) -> np.ndarray:
    """AIC aplicado ao traço inteiro. Retorna tempos em us."""
    x2d, was1d = _as_2d(x)
    idx = np.argmin(aic_curve(x2d), axis=1)
    out = idx_to_us(idx, t0, dt)
    return out[0] if was1d else out


# --------------------------------------------------------------------------- #
# 3. Híbrido STA/LTA -> AIC
# --------------------------------------------------------------------------- #
def hybrid_pick(
    x: np.ndarray,
    sta_us: float = 1.0,
    lta_us: float = 10.0,
    threshold: float = 3.0,
    refine_us: float = 10.0,
    dt: float = DT,
    t0: float = T_START,
    guard_us: float = 2.0,
) -> np.ndarray:
    """STA/LTA para localização grosseira + AIC para refino local.

    `refine_us` é o semi-comprimento da janela de refino ao redor do pick
    grosseiro. Precisa ser largo o bastante para conter o onset verdadeiro
    (o STA/LTA atrasa), mas estreito o bastante para o AIC não ser atraído por
    outros transientes.
    """
    x2d, was1d = _as_2d(x)
    b, n = x2d.shape

    coarse_us = sta_lta_pick(x2d, sta_us, lta_us, threshold, dt, t0, guard_us)
    coarse_idx = np.round((coarse_us - t0) / dt).astype(int)

    half = max(2, int(round(refine_us / dt)))
    width = 2 * half
    # janela de refino, deslocada para trás: o STA/LTA erra atrasando o pick
    start = np.clip(coarse_idx - int(1.5 * half), 0, n - width)

    rows = np.arange(b)[:, None]
    cols = start[:, None] + np.arange(width)[None, :]
    sub = x2d[rows, cols]                              # (B, width)

    local = np.argmin(aic_curve(sub), axis=1)
    idx = start + local

    out = idx_to_us(idx, t0, dt)
    return out[0] if was1d else out


# --------------------------------------------------------------------------- #
# Métricas e tuning
# --------------------------------------------------------------------------- #
def pick_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    """Mesmas métricas usadas para a CNN, para comparação direta."""
    err = np.asarray(y_pred, np.float64) - np.asarray(y_true, np.float64)
    a = np.abs(err)
    return {
        "mae_us": float(a.mean()),
        "rmse_us": float(np.sqrt((err ** 2).mean())),
        "medae_us": float(np.median(a)),
        "bias_us": float(err.mean()),
        "acc_0p5us": float((a <= 0.5).mean()),
        "acc_1us": float((a <= 1.0).mean()),
        "acc_2us": float((a <= 2.0).mean()),
        "acc_5us": float((a <= 5.0).mean()),
    }


def tune_sta_lta(
    x: np.ndarray,
    y_true: np.ndarray,
    sta_grid=(0.5, 1.0, 2.0, 3.0),
    lta_grid=(5.0, 10.0, 20.0, 30.0),
    thr_grid=(2.0, 3.0, 5.0, 8.0),
    dt: float = DT,
    t0: float = T_START,
    objective: str = "mae_us",
    verbose: bool = True,
) -> tuple[dict, list]:
    """Busca em grade dos parâmetros do STA/LTA.

    IMPORTANTE: rode isto no conjunto de VALIDAÇÃO, nunca no de teste. Ajustar
    os parâmetros do baseline no teste o favoreceria indevidamente e invalidaria
    a comparação — o mesmo cuidado metodológico que se toma com a CNN.
    """
    results = []
    best = None
    for sta in sta_grid:
        for lta in lta_grid:
            if lta <= sta * 2:
                continue
            for thr in thr_grid:
                p = sta_lta_pick(x, sta, lta, thr, dt, t0)
                m = pick_metrics(p, y_true)
                row = {"sta_us": sta, "lta_us": lta, "threshold": thr, **m}
                results.append(row)
                if best is None or row[objective] < best[objective]:
                    best = row
    if verbose and best is not None:
        print(f"  melhor STA/LTA: sta={best['sta_us']} lta={best['lta_us']} "
              f"thr={best['threshold']} -> {objective}={best[objective]:.3f}")
    return best, results


def tune_hybrid(
    x: np.ndarray,
    y_true: np.ndarray,
    sta_us: float,
    lta_us: float,
    threshold: float,
    refine_grid=(3.0, 5.0, 8.0, 12.0, 20.0),
    dt: float = DT,
    t0: float = T_START,
    objective: str = "mae_us",
    verbose: bool = True,
) -> tuple[dict, list]:
    """Ajusta apenas a largura da janela de refino do AIC (na validação)."""
    results, best = [], None
    for r in refine_grid:
        p = hybrid_pick(x, sta_us, lta_us, threshold, r, dt, t0)
        m = pick_metrics(p, y_true)
        row = {"refine_us": r, **m}
        results.append(row)
        if best is None or row[objective] < best[objective]:
            best = row
    if verbose and best is not None:
        print(f"  melhor refino AIC: refine_us={best['refine_us']} -> "
              f"{objective}={best[objective]:.3f}")
    return best, results
