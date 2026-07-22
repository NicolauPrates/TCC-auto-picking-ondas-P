"""
data_loader.py
==============
Pipeline de dados para auto-picking de ondas P em traços acústicos de alta
frequência (10 MHz, 2500 amostras, janela de -50 us a +199.9 us).

Problema de engenharia
----------------------
O dataset tem ~49k arquivos CSV independentes. Ler CSV a cada batch, a cada
epoch, é inviável: o parsing de texto domina o tempo de treino (o disco/CPU
viram o gargalo e a GPU fica ociosa). A estratégia adotada aqui é:

    1) CONVERSÃO ÚNICA  : todos os CSV são lidos uma vez e gravados em um único
                          arquivo .npy contíguo (float32).
    2) ACESSO POR MEMMAP: o treino lê fatias do .npy via np.memmap. O SO faz
                          paginação sob demanda, então a RAM nunca "estoura"
                          mesmo que o array seja maior que a memória física.
    3) BATCHING LAZY    : uma subclasse de keras.utils.PyDataset entrega os
                          batches já normalizados (e aumentados, no treino).

Custo do cache: 49213 x 2500 x 4 bytes ~ 492 MB em disco. A conversão roda uma
única vez (alguns minutos); todas as epochs seguintes leem do memmap.

Convenção de rótulo (target)
----------------------------
O alvo `y` é o tempo de chegada da onda P em MICROSSEGUNDOS, exatamente como no
CSV de labels. Optou-se por NÃO normalizar o alvo para [0, 1] porque:
  * toda métrica reportada (MAE, RMSE) já sai em unidade física, diretamente
    comparável ao período de amostragem (0.1 us) e ao erro de picking manual;
  * o `delta` da Huber loss passa a ter significado físico ("a partir de quantos
    microssegundos de erro eu considero o exemplo um outlier?");
  * a faixa dos valores (mediana 1.4, desvio 6.0 us) já é numericamente bem
    condicionada para a saída linear de uma rede — não há ganho em reescalar.

Uso típico
----------
    from data_loader import build_cache, get_datasets, DatasetConfig

    build_cache()                       # roda 1x; no-op se o cache existir
    cfg = DatasetConfig(batch_size=64)
    train, val, test = get_datasets(cfg)
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Sequence as _Seq

import keras
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constantes do domínio (derivadas por inspeção direta dos arquivos)
# --------------------------------------------------------------------------- #
LABELS_CSV = "Manual_pickings.csv"
WAVEFORM_DIR = "dataset"
CACHE_DIR = "cache"

N_SAMPLES = 2500          # amostras por traço
T_START = -50.0           # us (primeira amostra)
DT = 0.1                  # us (10 MHz)
T_END = T_START + (N_SAMPLES - 1) * DT   # 199.9 us

VOLTAGE_COL = "Voltage (V)"
TIME_COL = "Time (Microsecond)"
ID_COL = "Waveform ID"

_WAVE_NPY = os.path.join(CACHE_DIR, "waveforms_f32.npy")
_LABEL_NPY = os.path.join(CACHE_DIR, "labels_f32.npy")
_META_JSON = os.path.join(CACHE_DIR, "meta.json")


# --------------------------------------------------------------------------- #
# Leitura dos rótulos
# --------------------------------------------------------------------------- #
def _find_pick_column(df: pd.DataFrame) -> str:
    """Localiza a coluna do pick de forma tolerante.

    ATENÇÃO: no arquivo fornecido o cabeçalho contém um typo —
    'P-wave arrrival relative to trigger time (microsecond)' (três 'r').
    Casar o nome literalmente quebraria caso o typo fosse corrigido no futuro,
    então a busca é feita por substring.
    """
    for col in df.columns:
        low = col.lower()
        if "arr" in low and "microsecond" in low:
            return col
    raise KeyError(
        f"Coluna de pick não encontrada. Colunas disponíveis: {list(df.columns)}"
    )


def load_labels(labels_csv: str = LABELS_CSV) -> tuple[np.ndarray, np.ndarray]:
    """Retorna (waveform_ids, picks_em_us), ordenados por Waveform ID."""
    df = pd.read_csv(labels_csv)
    pick_col = _find_pick_column(df)
    df = df[[ID_COL, pick_col]].dropna().sort_values(ID_COL).reset_index(drop=True)
    return df[ID_COL].to_numpy(np.int64), df[pick_col].to_numpy(np.float32)


# --------------------------------------------------------------------------- #
# Construção do cache (CSV -> .npy)
# --------------------------------------------------------------------------- #
def _read_one(path: str) -> np.ndarray:
    """Lê apenas a coluna de tensão de um CSV, como float32."""
    arr = pd.read_csv(path, usecols=[VOLTAGE_COL], dtype=np.float32).to_numpy(
        np.float32
    ).ravel()
    if arr.shape[0] != N_SAMPLES:
        # Traços com comprimento divergente são padronizados (trunca ou zero-pad)
        out = np.zeros(N_SAMPLES, dtype=np.float32)
        n = min(N_SAMPLES, arr.shape[0])
        out[:n] = arr[:n]
        return out
    return arr


def build_cache(
    labels_csv: str = LABELS_CSV,
    waveform_dir: str = WAVEFORM_DIR,
    cache_dir: str = CACHE_DIR,
    force: bool = False,
    workers: int = 8,
    verbose: bool = True,
) -> dict:
    """Converte os CSV para um único .npy (memmap-friendly). Idempotente.

    Threads (e não processos) porque o parser C do pandas libera o GIL durante a
    leitura — o gargalo aqui é I/O + parsing em C, não bytecode Python.
    """
    os.makedirs(cache_dir, exist_ok=True)

    if os.path.exists(_META_JSON) and not force:
        with open(_META_JSON) as f:
            meta = json.load(f)
        if verbose:
            print(f"[cache] já existe ({meta['n_traces']} traços). "
                  f"Use force=True para reconstruir.")
        return meta

    ids, picks = load_labels(labels_csv)
    n = len(ids)
    if verbose:
        print(f"[cache] convertendo {n} traços -> {_WAVE_NPY} ...")

    waves = np.lib.format.open_memmap(
        _WAVE_NPY, mode="w+", dtype=np.float32, shape=(n, N_SAMPLES)
    )

    paths = [os.path.join(waveform_dir, f"Waveform_{i}.csv") for i in ids]
    missing: list[int] = []

    def _job(k: int) -> int:
        try:
            waves[k] = _read_one(paths[k])
        except Exception:
            waves[k] = 0.0
            return k
        return -1

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for done, res in enumerate(ex.map(_job, range(n)), start=1):
            if res >= 0:
                missing.append(res)
            if verbose and done % 5000 == 0:
                print(f"  {done}/{n} ({100 * done / n:5.1f}%)")

    waves.flush()
    np.save(_LABEL_NPY, picks.astype(np.float32))

    meta = {
        "n_traces": int(n),
        "n_samples": N_SAMPLES,
        "t_start": T_START,
        "dt": DT,
        "missing_count": len(missing),
        "missing_ids": [int(ids[k]) for k in missing[:50]],
    }
    with open(_META_JSON, "w") as f:
        json.dump(meta, f, indent=2)

    if verbose:
        print(f"[cache] pronto. {n} traços, {len(missing)} falhas de leitura.")
    return meta


def load_cache() -> tuple[np.ndarray, np.ndarray]:
    """Abre o cache em modo memmap read-only (não carrega tudo na RAM)."""
    if not os.path.exists(_WAVE_NPY):
        raise FileNotFoundError("Cache ausente. Rode build_cache() primeiro.")
    waves = np.load(_WAVE_NPY, mmap_mode="r")
    picks = np.load(_LABEL_NPY)
    return waves, picks


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def make_splits(
    n: int,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partição aleatória, determinística (seed fixa) e mutuamente exclusiva.

    O embaralhamento é essencial: os arquivos são numerados sequencialmente e a
    ordem de aquisição costuma correlacionar com condições experimentais
    (profundidade, amostra de rocha, sessão de ensaio). Um split por corte
    sequencial vazaria essa estrutura e inflaria artificialmente a métrica de
    validação.
    """
    assert abs(sum(fractions) - 1.0) < 1e-6, "As frações devem somar 1.0"
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(fractions[0] * n)
    n_val = int(fractions[1] * n)
    return (
        np.sort(idx[:n_train]),
        np.sort(idx[n_train:n_train + n_val]),
        np.sort(idx[n_train + n_val:]),
    )


# --------------------------------------------------------------------------- #
# Configuração
# --------------------------------------------------------------------------- #
@dataclass
class DatasetConfig:
    """Hiperparâmetros do pipeline de dados."""

    batch_size: int = 64
    normalization: str = "peak"      # 'peak' | 'std' | 'none'
    seed: int = 42
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15)

    # --- Recorte da janela de entrada (None, None = traço inteiro) ---
    # Ver docstring de WaveformDataset, seção "Recorte da janela".
    crop_start_us: float | None = None
    crop_end_us: float | None = None
    crop_margin_us: float = 2.0      # folga mínima entre o pick e a borda

    # --- Data augmentation (aplicada SOMENTE no split de treino) ---
    aug_shift_samples: int = 100     # deslocamento temporal máx., em amostras (+-10 us)
    aug_noise_std: float = 0.0       # ruído gaussiano, em frações do pico
    aug_polarity_flip: bool = False  # inverte o sinal (ver docstring do dataset)

    shuffle: bool = True


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class WaveformDataset(keras.utils.PyDataset):
    """Gerador de batches sobre o cache memmap.

    Normalização das amplitudes
    ---------------------------
    'peak' (padrão): cada traço é dividido pelo seu próprio máximo em módulo.
        A amplitude absoluta de um traço acústico depende de ganho do
        amplificador, acoplamento transdutor-amostra e atenuação do meio —
        variáveis experimentais que NÃO carregam informação sobre o *instante*
        da primeira chegada. Normalizar por traço remove essa variância de
        nuisance e preserva a forma de onda, que é o que determina o onset.
        (Nos dados inspecionados o pico varia ~3x entre traços: 0.16 a 0.45 V.)

    'std': padroniza para média 0 / desvio 1. Mais robusto a um único spike
        anômalo, porém comprime a razão sinal-ruído quando o traço é dominado
        por ruído. Disponível para ablação.

    Data augmentation (só no treino)
    --------------------------------
    * Deslocamento temporal: o traço é deslocado em s amostras e o rótulo é
      corrigido em s*DT. Essa é a augmentação mais valiosa aqui — ensina à rede
      a relação equivariante "sinal desloca => pick desloca", que é exatamente a
      física do problema, e multiplica a diversidade efetiva do conjunto. As
      bordas criadas pelo deslocamento são preenchidas com ruído reamostrado da
      janela pré-trigger do próprio traço (não com zeros, que introduziriam um
      degrau DC artificial — um falso onset).
    * Inversão de polaridade: válida quando a polaridade da fonte/receptor não é
      padronizada; o instante de chegada não muda. Desligada por padrão porque
      em ensaios de laboratório com fonte única a polaridade costuma ser
      consistente e a inversão destruiria essa pista legítima.

    Recorte da janela (`crop_start_us` / `crop_end_us`)
    ---------------------------------------------------
    98% dos picks estão em [-14, +14] us, mas o traço cobre 250 us. A rede gasta
    a maior parte do cálculo em amostras que jamais contêm a primeira chegada.
    Recortar para [-30, +60] us mantém 99,8% dos picks e reduz a entrada a 900
    amostras (36% do custo), encolhendo o vetor achatado do head denso de 2496
    para 896.

    DUAS CONSEQUÊNCIAS IMPORTANTES, ambas tratadas aqui:

    1. O ALVO PASSA A SER RELATIVO AO INÍCIO DA JANELA. Com recorte aleatório, a
       rede não tem como saber onde a janela começa no eixo absoluto — ela só vê
       o conteúdo recortado. Pedir um tempo absoluto seria pedir o impossível.
       O alvo entregue é `y_abs - t(início da janela)`; use `to_absolute_us()`
       para voltar ao eixo físico. MAE, RMSE e as taxas de acerto são invariantes
       a esse deslocamento constante, então as métricas continuam diretamente
       comparáveis às do modelo de traço inteiro.

    2. A AUGMENTAÇÃO FICA MELHOR, NÃO PIOR. Com recorte, o deslocamento temporal
       é feito DESLIZANDO A JANELA sobre o traço completo, em vez de preencher a
       borda com ruído sintético. Todas as amostras entregues são dado real. O
       deslocamento é sorteado dentro da faixa que mantém o pick a pelo menos
       `crop_margin_us` da borda.

    Os poucos traços (~0,2%) cujo pick cai fora da janela viram exemplos
    impossíveis. Eles não são descartados — remover exemplos difíceis inflaria a
    métrica artificialmente. A Huber loss limita o estrago que causam, e
    `get_datasets()` reporta quantos são.
    """

    def __init__(
        self,
        waves: np.ndarray,
        picks: np.ndarray,
        indices: _Seq[int],
        cfg: DatasetConfig,
        training: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.waves = waves
        self.picks = picks
        self.indices = np.asarray(indices, dtype=np.int64)
        self.cfg = cfg
        self.training = training
        self._rng = np.random.default_rng(cfg.seed + (1 if training else 0))
        self._order = self.indices.copy()
        if self.training and cfg.shuffle:
            self._rng.shuffle(self._order)

        # -- geometria da janela de entrada --
        self.cropped = (cfg.crop_start_us is not None
                        and cfg.crop_end_us is not None)
        if self.cropped:
            i0 = int(round((cfg.crop_start_us - T_START) / DT))
            i1 = int(round((cfg.crop_end_us - T_START) / DT))
            self.i0 = int(np.clip(i0, 0, N_SAMPLES - 2))
            self.i1 = int(np.clip(i1, self.i0 + 2, N_SAMPLES))
        else:
            self.i0, self.i1 = 0, N_SAMPLES
        self.width = self.i1 - self.i0

    # -- Geometria / conversão de eixo --------------------------------------- #
    @property
    def input_length(self) -> int:
        """Comprimento da entrada da rede — passe para `build_model`."""
        return self.width

    @property
    def window_start_us(self) -> float:
        """Tempo absoluto da primeira amostra da janela (offset=0)."""
        return T_START + self.i0 * DT

    @property
    def target_offset_us(self) -> float:
        """Constante a somar às predições para voltar ao eixo absoluto."""
        return self.window_start_us if self.cropped else 0.0

    def to_absolute_us(self, y) -> np.ndarray:
        """Converte alvo/predição da janela para o eixo de tempo absoluto."""
        return np.asarray(y, dtype=np.float64) + self.target_offset_us

    def true_targets(self) -> np.ndarray:
        """Rótulos na MESMA convenção que o gerador entrega, na ordem emitida.

        Use isto (e não `picks[indices]`) ao comparar com `model.predict`,
        para que a convenção relativa/absoluta nunca fique dessincronizada.
        """
        return self.picks[self._order].astype(np.float64) - self.target_offset_us

    # -- API do PyDataset ---------------------------------------------------- #
    def __len__(self) -> int:
        return int(np.ceil(len(self._order) / self.cfg.batch_size))

    def __getitem__(self, i: int):
        bs = self.cfg.batch_size
        sel = self._order[i * bs:(i + 1) * bs]

        # np.sort acelera a leitura do memmap (acesso mais sequencial em disco)
        order = np.argsort(sel)
        sel_sorted = sel[order]
        x = np.asarray(self.waves[sel_sorted], dtype=np.float32).copy()
        y = self.picks[sel_sorted].astype(np.float32).copy()
        # desfaz a ordenação para não induzir correlação entre posição no batch e ID
        inv = np.argsort(order)
        x, y = x[inv], y[inv]

        if self.cropped:
            # janela deslizante sobre o traço completo (sem preenchimento
            # sintético) e alvo relativo ao início da janela
            x, y = self._crop(x, y)
            if self.training:
                x, y = self._augment_amplitude(x, y)
        elif self.training:
            x, y = self._augment(x, y)

        x = self._normalize(x)
        return x[..., np.newaxis], y[:, np.newaxis]

    def on_epoch_end(self):
        if self.training and self.cfg.shuffle:
            self._rng.shuffle(self._order)

    # -- Internos ------------------------------------------------------------ #
    def _normalize(self, x: np.ndarray) -> np.ndarray:
        mode = self.cfg.normalization
        if mode == "peak":
            scale = np.max(np.abs(x), axis=1, keepdims=True)
            return x / np.maximum(scale, 1e-8)
        if mode == "std":
            mu = x.mean(axis=1, keepdims=True)
            sd = x.std(axis=1, keepdims=True)
            return (x - mu) / np.maximum(sd, 1e-8)
        if mode == "none":
            return x
        raise ValueError(f"normalization inválida: {mode!r}")

    def _crop(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Recorta a janela e converte o alvo para relativo ao início dela.

        No treino, a janela desliza aleatoriamente (augmentação por
        deslocamento, porém com dado real em vez de preenchimento sintético).
        O deslocamento é limitado a manter (a) a janela dentro do traço e
        (b) o pick a pelo menos `crop_margin_us` de cada borda.
        """
        b = x.shape[0]
        off = np.zeros(b, dtype=np.int64)

        if self.training and self.cfg.aug_shift_samples > 0:
            m = int(self.cfg.aug_shift_samples)
            margin = int(round(self.cfg.crop_margin_us / DT))
            pick_idx = (y.astype(np.float64) - T_START) / DT

            # faixa de offsets que mantém a janela dentro do traço
            lo = np.full(b, max(-m, -self.i0), dtype=np.float64)
            hi = np.full(b, min(m, N_SAMPLES - self.i1), dtype=np.float64)
            # ... e o pick dentro da janela, com folga
            lo = np.maximum(lo, np.ceil(pick_idx - self.i1 + margin))
            hi = np.minimum(hi, np.floor(pick_idx - self.i0 - margin))

            ok = lo <= hi          # vazio => pick fora da janela: mantém offset 0
            u = self._rng.random(b)
            cand = np.floor(lo + u * (hi - lo + 1))
            off = np.where(ok, np.clip(cand, lo, hi), 0).astype(np.int64)

        rows = np.arange(b)[:, None]
        cols = (self.i0 + off)[:, None] + np.arange(self.width)[None, :]
        x_out = x[rows, cols]
        y_out = y - (T_START + (self.i0 + off) * DT).astype(np.float32)
        return x_out, y_out.astype(np.float32)

    def _augment_amplitude(self, x: np.ndarray, y: np.ndarray):
        """Augmentações que não mexem no eixo do tempo (usadas no modo recorte)."""
        cfg = self.cfg
        if cfg.aug_polarity_flip:
            flip = self._rng.random(x.shape[0]) < 0.5
            x[flip] *= -1.0
        if cfg.aug_noise_std > 0:
            peak = np.max(np.abs(x), axis=1, keepdims=True)
            x = x + self._rng.normal(
                0.0, cfg.aug_noise_std, size=x.shape
            ).astype(np.float32) * peak
        return x, y

    def _augment(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        b, n = x.shape

        if cfg.aug_shift_samples > 0:
            m = cfg.aug_shift_samples
            shifts = self._rng.integers(-m, m + 1, size=b)
            # janela pré-trigger (t < -20 us) usada como reservatório de ruído
            noise_pool = x[:, :300]
            for k in range(b):
                s = int(shifts[k])
                if s == 0:
                    continue
                new_pick = y[k] + s * DT
                # descarta o deslocamento se empurrar o pick para fora do eixo
                if not (T_START + 5 * DT <= new_pick <= T_END - 5 * DT):
                    continue
                fill = self._rng.choice(noise_pool[k], size=abs(s), replace=True)
                if s > 0:
                    x[k] = np.concatenate([fill, x[k, :-s]])
                else:
                    x[k] = np.concatenate([x[k, -s:], fill])
                y[k] = new_pick

        if cfg.aug_polarity_flip:
            flip = self._rng.random(b) < 0.5
            x[flip] *= -1.0

        if cfg.aug_noise_std > 0:
            peak = np.max(np.abs(x), axis=1, keepdims=True)
            x += self._rng.normal(
                0.0, cfg.aug_noise_std, size=x.shape
            ).astype(np.float32) * peak

        return x, y


# --------------------------------------------------------------------------- #
# Fábrica
# --------------------------------------------------------------------------- #
def get_datasets(
    cfg: DatasetConfig | None = None,
    verbose: bool = True,
) -> tuple[WaveformDataset, WaveformDataset, WaveformDataset]:
    """Retorna (train, val, test). Requer build_cache() executado previamente."""
    cfg = cfg or DatasetConfig()
    waves, picks = load_cache()
    tr, va, te = make_splits(len(picks), cfg.fractions, cfg.seed)

    train = WaveformDataset(waves, picks, tr, cfg, training=True)
    # validação/teste: sem shuffle e sem augmentation — métricas reprodutíveis
    val = WaveformDataset(waves, picks, va, cfg, training=False)
    test = WaveformDataset(waves, picks, te, cfg, training=False)

    if verbose:
        print(f"treino={len(tr)}  validação={len(va)}  teste={len(te)}  "
              f"(batches: {len(train)}/{len(val)}/{len(test)})")
        if train.cropped:
            a = train.window_start_us
            b = T_START + train.i1 * DT
            mg = cfg.crop_margin_us
            inside = (picks >= a + mg) & (picks <= b - mg)
            n_out = int((~inside).sum())
            print(f"janela [{a:g}, {b:g}] us -> {train.width} amostras "
                  f"({train.width / N_SAMPLES:.0%} do traço)")
            print(f"picks dentro da janela (folga {mg:g} us): "
                  f"{inside.mean():.3%}  |  fora: {n_out} traços "
                  f"-> teto de erro irrecuperável")
            print(f"alvo = tempo RELATIVO ao início da janela "
                  f"(some {train.target_offset_us:+g} us para o eixo absoluto)")
        else:
            print(f"janela: traço inteiro ({train.width} amostras), "
                  f"alvo em tempo absoluto")
    return train, val, test


def time_axis() -> np.ndarray:
    """Eixo de tempo em us, para plotagem."""
    return T_START + np.arange(N_SAMPLES, dtype=np.float32) * DT


def get_raw_split(split: str = "test", cfg: DatasetConfig | None = None):
    """Acesso direto aos índices de um split (útil para inspeção/plots)."""
    cfg = cfg or DatasetConfig()
    waves, picks = load_cache()
    tr, va, te = make_splits(len(picks), cfg.fractions, cfg.seed)
    idx = {"train": tr, "val": va, "test": te}[split]
    return waves, picks, idx


if __name__ == "__main__":
    build_cache()
    c = DatasetConfig(batch_size=8)
    tr, va, te = get_datasets(c)
    xb, yb = tr[0]
    print("batch X:", xb.shape, xb.dtype, "| min/max:", xb.min(), xb.max())
    print("batch y:", yb.shape, yb.ravel()[:8])
