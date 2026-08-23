"""
eval_externo.py
===============
Avalia os modelos já treinados em um conjunto EXTERNO (`dataset_2/`), medindo
generalização para material e aquisição diferentes dos do treino.

Rode com:
    & "C:\\Users\\Pinguim\\anaconda3\\python.exe" eval_externo.py

Duas configurações são reportadas, e a distinção entre elas é o resultado:

A) DIRETA — o traço externo é colocado na grade de tempo do treino pelo seu
   tempo físico, sem nenhuma intervenção. Responde: *o modelo funciona como
   está, em dados novos?*

B) COM CORREÇÃO DE ATRASO — todos os traços são deslocados por um Δ constante,
   levando a chegada para a faixa em que o modelo foi efetivamente treinado.
   Responde: *o modelo localiza o onset no material novo, dado o alinhamento
   correto?* Δ é único para os 16 traços (não é ajustado traço a traço), o que
   equivale a calibrar o atraso de sistema uma vez — o papel do padrão de
   alumínio no ensaio.

Também é reportada a **dispersão** (erro após remover o viés médio). Sob um
deslocamento constante desconhecido, é ela — e não o MAE — que mede a precisão
real do método.

Os parâmetros de cada modelo são lidos do `resumo.json` da execução, **nunca do
nome da pasta**. A etiqueta é digitada à mão (campo `EXTRA` do notebook) e pode
divergir da configuração real — já aconteceu uma vez, com uma execução rotulada
`norm_std` que na verdade rodou com `peak`. O `resumo.json` é gerado a partir do
próprio `dataclass` de configuração e por isso não tem como divergir.
"""

from __future__ import annotations

import json
import os

import keras
import numpy as np
import pandas as pd

import external_data as ext
import model as model_mod           # registra HuberUs / PickAccuracy
from baselines import aic_pick, hybrid_pick, pick_metrics, sta_lta_pick

RUNS = "runs"
SAIDA = os.path.join("avaliacao_externa", "dataset_2")
GUARDA_US = 5.0        # ignora o transiente elétrico em t≈0 nos métodos clássicos


# --------------------------------------------------------------------------- #
def carregar_execucoes(base: str = RUNS) -> list[dict]:
    """Lê os resumo.json e devolve a configuração real de cada modelo treinado."""
    execucoes = []
    for nome in sorted(os.listdir(base)):
        rj = os.path.join(base, nome, "resumo.json")
        mk = os.path.join(base, nome, "modelo.keras")
        if not (os.path.isfile(rj) and os.path.isfile(mk)):
            continue
        with open(rj, encoding="utf-8") as f:
            d = json.load(f)
        dados = d["secoes"]["DADOS"]
        teste = d["secoes"].get("TESTE", {})
        execucoes.append({
            "id": d["id"],
            "caminho": mk,
            "crop_start_us": dados.get("crop_start_us"),
            "crop_end_us": dados.get("crop_end_us"),
            "normalization": dados.get("normalization"),
            "input_length": dados.get("input_length"),
            "mae_origem": teste.get("mae_us"),
        })
    return execucoes


def metricas_com_dispersao(pred: np.ndarray, real: np.ndarray) -> dict:
    """pick_metrics + dispersão (erro após remover o viés) e IC bootstrap do MAE."""
    m = pick_metrics(pred, real)
    err = np.asarray(pred, float) - np.asarray(real, float)
    centrado = err - err.mean()
    m["desvio_us"] = float(err.std(ddof=1)) if len(err) > 1 else 0.0
    m["mae_sem_vies_us"] = float(np.abs(centrado).mean())

    rng = np.random.default_rng(42)          # IC: n=16 é pequeno, seja explícito
    amostras = [np.abs(err[rng.integers(0, len(err), len(err))]).mean()
                for _ in range(4000)]
    m["mae_ic95_low"], m["mae_ic95_high"] = np.percentile(amostras, [2.5, 97.5])
    return m


def avaliar_modelos(execucoes, delta: float, preench: str = "ruido") -> dict:
    """Prediz com cada modelo treinado, num dado deslocamento Δ."""
    dados = ext.carregar("dataset_2", preenchimento=preench,
                         verbose=False, deslocamento_us=delta)
    saida = {}
    for ex in execucoes:
        mdl = keras.models.load_model(ex["caminho"])
        pred = ext.prever(mdl, dados, ex["crop_start_us"], ex["crop_end_us"],
                          ex["normalization"])
        saida[ex["id"]] = pred
    return saida, dados


# --------------------------------------------------------------------------- #
def main():
    os.makedirs(SAIDA, exist_ok=True)
    execucoes = carregar_execucoes()

    print("=" * 80)
    print("MODELOS TREINADOS DISPONÍVEIS  (config lida do resumo.json)")
    print("=" * 80)
    for ex in execucoes:
        janela = ("traço inteiro" if ex["crop_start_us"] is None
                  else f"[{ex['crop_start_us']:g}, {ex['crop_end_us']:g}] µs")
        print(f"  {ex['id']}")
        print(f"     janela={janela}  norm={ex['normalization']}  "
              f"entrada={ex['input_length']}  MAE no teste de origem="
              f"{ex['mae_origem']:.3f} µs")

    base = ext.carregar("dataset_2", verbose=True)
    real = base.picks

    # ---------------- métodos clássicos (traço bruto, sem fabricação) --------
    print("\n" + "=" * 80)
    print("MÉTODOS CLÁSSICOS no traço bruto")
    print("=" * 80)
    with open(os.path.join(RUNS, execucoes[0]["id"], "resumo.json"),
              encoding="utf-8") as f:
        par = json.load(f)["secoes"]["BASELINES"]
    print(f"  parâmetros calibrados no treino: sta={par['par_sta_us']} "
          f"lta={par['par_lta_us']} thr={par['par_threshold']} "
          f"refine={par['par_refine_us']}")
    print(f"  guarda de {GUARDA_US:g} µs para ignorar o transiente elétrico em t≈0")

    cls = {}
    for nome, fn in [("STA/LTA", "sl"), ("AIC", "aic"), ("Híbrido", "hib")]:
        picks = []
        for i in range(len(base)):
            x = base.brutos[i][None, :]
            t0 = float(base.tempos[i][0])
            if fn == "sl":
                p = sta_lta_pick(x, par["par_sta_us"], par["par_lta_us"],
                                 par["par_threshold"], t0=t0, guard_us=GUARDA_US)
            elif fn == "aic":
                p = aic_pick(x, t0=t0)
            else:
                p = hybrid_pick(x, par["par_sta_us"], par["par_lta_us"],
                                par["par_threshold"], par["par_refine_us"],
                                t0=t0, guard_us=GUARDA_US)
            picks.append(float(np.ravel(p)[0]))
        cls[nome] = np.asarray(picks)

    # ---------------- CNN nas duas configurações ----------------------------
    # Δ que leva a chegada mediana (19,22 µs) para a mediana do treino (1,4 µs).
    # É um único valor para os 16 traços — calibração de atraso, não ajuste
    # individual.
    DELTA = float(np.median(real) - 1.4)

    print("\n" + "=" * 80)
    print(f"CONFIGURAÇÃO A — DIRETA (Δ = 0)")
    print("=" * 80)
    predA, _ = avaliar_modelos(execucoes, 0.0)

    print(f"CONFIGURAÇÃO B — COM CORREÇÃO DE ATRASO (Δ = {DELTA:.2f} µs)")
    predB, _ = avaliar_modelos(execucoes, DELTA)

    # ---------------- tabela consolidada ------------------------------------
    linhas = []
    for nome, p in cls.items():
        linhas.append({"método": f"{nome} (clássico)", **metricas_com_dispersao(p, real)})
    for ex in execucoes:
        curto = "janela" if ex["crop_start_us"] is not None else "traço inteiro"
        linhas.append({"método": f"CNN {curto} — A direta",
                       **metricas_com_dispersao(predA[ex["id"]], real)})
    for ex in execucoes:
        curto = "janela" if ex["crop_start_us"] is not None else "traço inteiro"
        linhas.append({"método": f"CNN {curto} — B corrigida",
                       **metricas_com_dispersao(predB[ex["id"]], real)})

    tab = pd.DataFrame(linhas).set_index("método")
    cols = ["mae_us", "rmse_us", "medae_us", "bias_us", "desvio_us",
            "mae_sem_vies_us", "acc_1us", "acc_2us", "acc_5us"]
    print("\n" + "=" * 80)
    print("RESULTADOS — 16 traços externos")
    print("=" * 80)
    print(tab[cols].to_string(float_format=lambda v: f"{v:.3f}"))

    print("\nIC 95% do MAE (bootstrap; n=16 é pequeno, a incerteza é grande):")
    for k, r in tab.iterrows():
        print(f"  {k:<34} MAE {r['mae_us']:7.3f} "
              f"[{r['mae_ic95_low']:.3f}, {r['mae_ic95_high']:.3f}] µs")

    tab.to_csv(os.path.join(SAIDA, "comparacao_metodos.csv"))

    # ---------------- tabela por traço --------------------------------------
    det = {"arquivo": base.nomes, "pick_manual_us": real}
    for nome, p in cls.items():
        det[f"{nome}_us"] = p
        det[f"erro_{nome}_us"] = p - real
    for rot, pr in (("A", predA), ("B", predB)):
        for ex in execucoes:
            curto = "janela" if ex["crop_start_us"] is not None else "inteiro"
            det[f"CNN_{curto}_{rot}_us"] = pr[ex["id"]]
            det[f"erro_CNN_{curto}_{rot}_us"] = pr[ex["id"]] - real
    pd.DataFrame(det).to_csv(os.path.join(SAIDA, "predicoes_por_traco.csv"),
                             index=False)

    # ---------------- sensibilidade a Δ -------------------------------------
    print("\n" + "=" * 80)
    print("SENSIBILIDADE A Δ  (transparência: o resultado B depende desta escolha)")
    print("=" * 80)
    sens = []
    for d in [0, 5, 10, 14, 17.8, 20, 25, 30, 35]:
        pr, _ = avaliar_modelos(execucoes, float(d))
        linha = {"delta_us": d}
        for ex in execucoes:
            curto = "janela" if ex["crop_start_us"] is not None else "inteiro"
            m = pick_metrics(pr[ex["id"]], real)
            linha[f"MAE_{curto}"] = m["mae_us"]
        sens.append(linha)
    sdf = pd.DataFrame(sens).set_index("delta_us")
    print(sdf.to_string(float_format=lambda v: f"{v:.3f}"))
    sdf.to_csv(os.path.join(SAIDA, "sensibilidade_delta.csv"))

    # ---------------- sensibilidade ao preenchimento ------------------------
    print("\n" + "=" * 80)
    print("SENSIBILIDADE AO PREENCHIMENTO da região t<0 (fabricada)")
    print("=" * 80)
    for preench in ("ruido", "zeros"):
        pr, _ = avaliar_modelos(execucoes, DELTA, preench)
        for ex in execucoes:
            curto = "janela" if ex["crop_start_us"] is not None else "inteiro"
            m = pick_metrics(pr[ex["id"]], real)
            print(f"  preenchimento={preench:<6} CNN {curto:<8} "
                  f"MAE={m['mae_us']:7.3f} µs")

    print(f"\nresultados salvos em {os.path.abspath(SAIDA)}")
    return tab, base, cls, predA, predB, DELTA


if __name__ == "__main__":
    main()
