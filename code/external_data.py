"""
external_data.py
================
Leitura e alinhamento de conjuntos de dados EXTERNOS (não usados no treino),
para avaliar a generalização do modelo.

Motivação
---------
O `dataset_2/` foi adquirido em outra configuração experimental e em material
diferente (alumínio de calibração e rocha R01). Testar o modelo nele mede
**generalização**, não desempenho no conjunto de origem — é evidência mais forte
para a defesa, justamente por ser mais difícil.

Diferenças de formato em relação ao dataset de treino
-----------------------------------------------------
| | treino | dataset_2 |
|---|---|---|
| cabeçalho | 1 linha | 3 linhas (nomes + unidades + branco) |
| colunas | `Time (Microsecond)`, `Voltage (V)` | `Time`, `Channel A`, `Channel B` |
| amostras | 2.500 | 2.006 |
| eixo de tempo | −50,0 a 199,9 µs | ~0 a 200,45 µs |
| dt | 0,1 µs | 0,1 µs (igual) |

`Channel A` é o traço acústico e `Channel B` é o pulso de gatilho — verificado
empiricamente: o RMS do canal A salta ~19× depois da chegada, enquanto o canal B
permanece constante em ~4,99 V.

O PROBLEMA CENTRAL: ALINHAMENTO TEMPORAL
----------------------------------------
A arquitetura usa `Flatten` (e não Global Average Pooling) porque picking é
LOCALIZAÇÃO — ver a docstring de `model.py`. A consequência prática é que a rede
é **sensível à posição**: ela associa índice na entrada a instante de saída.
Alimentar um traço com eixo de tempo diferente produz resultado sistematicamente
errado, e não é um defeito do modelo, é uso incorreto.

Por isso cada traço externo é **reamostrado para a grade exata do treino**
(t = −50,0 + 0,1·k, k = 0…2499) por interpolação linear. O rótulo permanece
válido sem conversão: tanto a saída da rede quanto o `pick_P_us` se referem ao
eixo de tempo do próprio arquivo.

A REGIÃO PRÉ-GATILHO NÃO EXISTE NOS DADOS EXTERNOS
--------------------------------------------------
O treino cobre 50 µs antes de t=0; o `dataset_2` começa em ~0. Ao colocar na
grade, os índices 0–499 (t de −50 a 0 µs) ficam sem dado e precisam ser
preenchidos — 20% da entrada do modelo de traço inteiro, 33% do modelo com
janela [−30, 60].

`preenchimento="ruido"` (padrão) reamostra ruído da própria região pré-chegada do
traço. É a escolha defensável: preencher com **zeros** criaria um degrau DC em
t=0, ou seja, um onset falso exatamente na região onde o modelo aprendeu a
procurar a chegada — o pior artefato possível para esta tarefa. A opção
`"zeros"` existe apenas para medir a sensibilidade a essa decisão.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_loader import DT, N_SAMPLES, T_START

COL_TEMPO = "Time"
COL_SINAL = "Channel A"        # traço acústico (o canal B é o gatilho)
COL_GATILHO = "Channel B"
LABELS_CSV = "labels.csv"
COL_ARQUIVO = "file_path"
COL_PICK = "pick_P_us"


@dataclass
class DadosExternos:
    """Conjunto externo já alinhado à grade temporal do treino."""

    nomes: list[str]
    grade: np.ndarray          # (N, 2500) reamostrado para a grade do treino
    picks: np.ndarray          # (N,) tempo de chegada em µs, eixo do arquivo
    brutos: list[np.ndarray]   # traços originais, sem reamostragem
    tempos: list[np.ndarray]   # eixo de tempo original de cada traço
    frac_preenchida: float     # fração da grade que foi fabricada
    deslocamento_us: float = 0.0   # Δ aplicado (t_grade = t_arquivo − Δ)

    def __len__(self) -> int:
        return len(self.nomes)


def ler_traco(caminho: str) -> tuple[np.ndarray, np.ndarray]:
    """Lê um CSV do dataset_2. Retorna (tempo_us, sinal).

    `skiprows=[1]` descarta a linha de unidades `(us),(V),(V)`; a linha em branco
    que a segue vira uma linha toda-NaN e é removida em seguida.
    """
    df = pd.read_csv(caminho, skiprows=[1]).dropna(how="all")
    t = df[COL_TEMPO].astype(np.float64).to_numpy()
    a = df[COL_SINAL].astype(np.float64).to_numpy()
    ok = np.isfinite(t) & np.isfinite(a)
    return t[ok], a[ok]


def para_grade_treino(
    t: np.ndarray,
    a: np.ndarray,
    pick_us: float,
    preenchimento: str = "ruido",
    rng: np.random.Generator | None = None,
    deslocamento_us: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Reamostra o traço para a grade do treino. Retorna (grade, fração fabricada).

    A grade é t = T_START + k·DT, k = 0…N_SAMPLES−1, exatamente como no treino.
    Onde o traço externo não tem dado (tipicamente t < 0), o valor é fabricado
    conforme `preenchimento` — ver a docstring do módulo.

    `deslocamento_us` (Δ) reposiciona o traço na grade: t_grade = t_arquivo − Δ.
    Serve para corrigir o atraso de sistema, levando a chegada para a faixa onde
    o modelo foi efetivamente treinado. A predição da rede sai no eixo da grade;
    somar Δ de volta a devolve ao eixo do arquivo (ver `prever`).
    """
    rng = rng or np.random.default_rng(42)
    grade_t = T_START + np.arange(N_SAMPLES, dtype=np.float64) * DT
    t = t - deslocamento_us
    pick_us = pick_us - deslocamento_us

    dentro = (grade_t >= t[0]) & (grade_t <= t[-1])
    saida = np.empty(N_SAMPLES, dtype=np.float64)
    saida[dentro] = np.interp(grade_t[dentro], t, a)

    n_fora = int((~dentro).sum())
    if n_fora:
        if preenchimento == "zeros":
            saida[~dentro] = 0.0
        elif preenchimento == "ruido":
            # reservatório: região do próprio traço anterior à chegada, com 2 µs
            # de folga para não capturar o início do wavelet
            quieto = a[t < (pick_us - 2.0)]
            if quieto.size < 20:                 # traço sem região quieta útil
                quieto = a[: max(20, a.size // 20)]
            saida[~dentro] = rng.choice(quieto, size=n_fora, replace=True)
        else:
            raise ValueError(f"preenchimento inválido: {preenchimento!r}")

    return saida.astype(np.float32), n_fora / N_SAMPLES


def carregar(
    diretorio: str = "dataset_2",
    preenchimento: str = "ruido",
    seed: int = 42,
    verbose: bool = True,
    deslocamento_us: float = 0.0,
) -> DadosExternos:
    """Carrega o conjunto externo inteiro, já alinhado à grade do treino."""
    lab = pd.read_csv(os.path.join(diretorio, LABELS_CSV))
    rng = np.random.default_rng(seed)

    nomes, grades, picks, brutos, tempos, fracs = [], [], [], [], [], []
    for _, linha in lab.iterrows():
        nome = str(linha[COL_ARQUIVO])
        pick = float(linha[COL_PICK])
        t, a = ler_traco(os.path.join(diretorio, nome))
        g, frac = para_grade_treino(t, a, pick, preenchimento, rng, deslocamento_us)
        nomes.append(nome)
        grades.append(g)
        picks.append(pick)
        brutos.append(a)
        tempos.append(t)
        fracs.append(frac)

    dados = DadosExternos(
        nomes=nomes,
        grade=np.stack(grades),
        picks=np.asarray(picks, dtype=np.float64),
        brutos=brutos,
        tempos=tempos,
        frac_preenchida=float(np.mean(fracs)),
        deslocamento_us=float(deslocamento_us),
    )

    if verbose:
        print(f"{len(dados)} traços externos carregados de {diretorio}/")
        print(f"  picks: {dados.picks.min():.2f} a {dados.picks.max():.2f} µs "
              f"(mediana {np.median(dados.picks):.2f})")
        if deslocamento_us:
            print(f"  deslocamento Δ = {deslocamento_us:+.2f} µs -> na grade, a "
                  f"chegada fica em {np.median(dados.picks) - deslocamento_us:.2f} µs")
        print(f"  preenchimento='{preenchimento}' -> "
              f"{dados.frac_preenchida:.1%} da grade fabricada")
    return dados


# --------------------------------------------------------------------------- #
# Predição com um modelo treinado
# --------------------------------------------------------------------------- #
def _normalizar(x: np.ndarray, modo: str) -> np.ndarray:
    """Mesma normalização de `WaveformDataset._normalize`, aplicada após o corte."""
    if modo == "peak":
        return x / np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1e-8)
    if modo == "std":
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        return (x - mu) / np.maximum(sd, 1e-8)
    if modo == "none":
        return x
    raise ValueError(f"normalização inválida: {modo!r}")


def prever(
    modelo,
    dados: DadosExternos,
    crop_start_us: float | None,
    crop_end_us: float | None,
    normalization: str = "peak",
) -> np.ndarray:
    """Aplica o modelo aos traços externos. Retorna picks em µs no eixo do arquivo.

    Os parâmetros de janela e normalização devem ser **os mesmos do treino** —
    leia-os do `resumo.json` da execução, nunca do nome da pasta. Uma
    normalização diferente da usada no treino produz previsões sem sentido.
    """
    x = dados.grade.astype(np.float32)

    if crop_start_us is not None and crop_end_us is not None:
        i0 = int(round((crop_start_us - T_START) / DT))
        i1 = int(round((crop_end_us - T_START) / DT))
        i0 = int(np.clip(i0, 0, N_SAMPLES - 2))
        i1 = int(np.clip(i1, i0 + 2, N_SAMPLES))
        x = x[:, i0:i1]
        deslocamento = T_START + i0 * DT       # alvo é relativo ao início da janela
    else:
        deslocamento = 0.0

    x = _normalizar(x, normalization)
    pred = modelo.predict(x[..., np.newaxis], verbose=0).ravel()
    # + deslocamento: da janela para o eixo da grade
    # + dados.deslocamento_us: da grade de volta para o eixo do arquivo
    return pred.astype(np.float64) + deslocamento + dados.deslocamento_us
