"""
run_logger.py
=============
Registro autodescritivo de execuções (treino + avaliação), para que ablações
sejam comparáveis meses depois sem depender de memória.

O problema que isto resolve
---------------------------
Rodar o notebook duas vezes com configurações diferentes sobrescreve
checkpoint, histórico, CSVs e figuras — e a comparação entre as duas
configurações, que era o objetivo, se perde silenciosamente. Aqui cada execução
ganha uma pasta própria, carimbada com data/hora e uma etiqueta descritiva:

    runs/
      2026-07-21_1945__janela_m30_60/
          resumo.txt              (legível por humano)
          resumo.json             (mesmo conteúdo, legível por script)
          modelo.keras
          history.csv
          training_log.csv
          test_predictions.csv
          comparacao_metodos.csv
          figuras/*.png|.pdf

Princípio de projeto: NADA É DIGITADO À MÃO
-------------------------------------------
O relatório é gerado a partir dos próprios objetos de configuração
(`dataclasses.asdict(cfg)`). Quando um hiperparâmetro novo for adicionado ao
`DatasetConfig`, ele passa a aparecer no relatório automaticamente. Uma lista
mantida à mão desatualiza sem avisar, e o resultado é uma execução cuja
configuração não se consegue mais reconstruir — precisamente a falha que este
módulo existe para evitar.

Por que UM json e não dois
--------------------------
`resumo.txt` e `resumo.json` saem da mesma chamada e da mesma estrutura de
dados. Separar "config" e "métricas" em arquivos escritos em momentos distintos
abriria espaço para eles divergirem, que é o mesmo tipo de inconsistência que
este módulo combate.
"""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, is_dataclass
from datetime import datetime

import pandas as pd

RUNS_DIR = "runs"


# --------------------------------------------------------------------------- #
# Etiqueta descritiva
# --------------------------------------------------------------------------- #
def _fmt_us(v: float) -> str:
    """-30.0 -> 'm30' ; 60.0 -> '60' (nomes de pasta não gostam de sinal)."""
    s = f"{v:g}".replace("-", "m").replace(".", "p")
    return s


def tag_from_config(cfg, extra: str = "") -> str:
    """Etiqueta curta e legível derivada da configuração.

    A janela de entrada entra no nome porque é a ablação em curso. Para
    distinguir outras variações (normalização, largura da rede...), passe
    `extra` — por exemplo `tag_from_config(cfg, extra="std")`.
    """
    if getattr(cfg, "crop_start_us", None) is None or \
       getattr(cfg, "crop_end_us", None) is None:
        base = "janela_completa"
    else:
        base = f"janela_{_fmt_us(cfg.crop_start_us)}_{_fmt_us(cfg.crop_end_us)}"
    return f"{base}__{extra}" if extra else base


# --------------------------------------------------------------------------- #
# Execução
# --------------------------------------------------------------------------- #
class Run:
    """Uma execução: pasta própria, seções de metadados e relatório final.

    Uso típico:

        run = Run(tag_from_config(cfg))
        run.section("DADOS", cfg)             # dataclass entra direto
        run.save(status="em andamento")       # antes do treino
        ...
        run.section("TESTE", metricas)
        run.save(status="concluído")          # depois

    `save()` pode ser chamado quantas vezes quiser; sempre reescreve o relatório
    inteiro a partir do estado atual.
    """

    def __init__(self, tag: str, base: str = RUNS_DIR, verbose: bool = True):
        self.started = datetime.now()
        self.tag = tag
        self.id = f"{self.started:%Y-%m-%d_%H%M}__{tag}"
        self.dir = os.path.join(base, self.id)
        self.figdir = os.path.join(self.dir, "figuras")
        os.makedirs(self.figdir, exist_ok=True)
        self._sections: dict[str, dict] = {}

        self.section("AMBIENTE", {
            "python": platform.python_version(),
            "sistema": f"{platform.system()} {platform.release()}",
        })
        if verbose:
            print(f"Execução: {self.id}")
            print(f"  pasta   : {os.path.abspath(self.dir)}")
            print(f"  figuras : {self.figdir}")

    # -- caminhos ------------------------------------------------------------ #
    def path(self, nome: str) -> str:
        """Caminho de um arquivo dentro da pasta desta execução."""
        return os.path.join(self.dir, nome)

    # -- metadados ----------------------------------------------------------- #
    def section(self, nome: str, dados) -> "Run":
        """Adiciona (ou completa) uma seção. Aceita dataclass ou dict.

        As chaves devem ser únicas entre seções — `collect_runs()` achata tudo
        pelo nome da chave para montar a tabela comparativa. Ao registrar
        métricas de métodos diferentes, prefixe-as ('hibrido_mae_us').
        """
        if is_dataclass(dados) and not isinstance(dados, type):
            dados = asdict(dados)
        self._sections.setdefault(nome, {}).update(dict(dados))
        return self

    # -- relatório ----------------------------------------------------------- #
    def _render_txt(self, status: str) -> str:
        fim = datetime.now()
        dur = fim - self.started
        seg = int(dur.total_seconds())
        dur_txt = f"{seg // 3600}h{(seg % 3600) // 60:02d}m{seg % 60:02d}s" \
            if seg >= 3600 else f"{seg // 60}m{seg % 60:02d}s"

        larg = 78
        linhas = [
            f"EXECUÇÃO  {self.id}",
            "=" * larg,
            f"{'início':<30} {self.started:%Y-%m-%d %H:%M:%S}",
            f"{'fim':<30} {fim:%Y-%m-%d %H:%M:%S}",
            f"{'duração':<30} {dur_txt}",
            f"{'status':<30} {status}",
            "",
        ]
        for nome, dados in self._sections.items():
            linhas.append(f"--- {nome} " + "-" * max(0, larg - len(nome) - 5))
            for k, v in dados.items():
                linhas.append(f"{k:<30} {_fmt_valor(v)}")
            linhas.append("")
        return "\n".join(linhas)

    def save(self, status: str = "concluído", verbose: bool = False) -> str:
        """Grava resumo.txt e resumo.json. Idempotente."""
        fim = datetime.now()
        payload = {
            "id": self.id,
            "tag": self.tag,
            "inicio": self.started.isoformat(timespec="seconds"),
            "fim": fim.isoformat(timespec="seconds"),
            "duracao_s": int((fim - self.started).total_seconds()),
            "status": status,
            "secoes": self._sections,
        }
        with open(self.path("resumo.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=str)
        txt = self._render_txt(status)
        with open(self.path("resumo.txt"), "w", encoding="utf-8") as f:
            f.write(txt)
        if verbose:
            print(txt)
        return self.dir


def _fmt_valor(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "sim" if v else "não"
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt_valor(x) for x in v)
    return str(v)


# --------------------------------------------------------------------------- #
# Comparação entre execuções
# --------------------------------------------------------------------------- #
# Colunas mais úteis para a tabela de ablação, na ordem em que fazem sentido
# ser lidas. Chaves ausentes em uma execução viram NaN (execução antiga ou
# interrompida), em vez de quebrar a tabela.
COLUNAS_ABLACAO = [
    "status", "janela", "input_length", "normalization",
    "aug_shift_samples", "huber_delta", "parametros", "epochs_solicitadas",
    "epochs_rodadas", "melhor_epoch", "val_mae_us",
    "mae_us", "rmse_us", "medae_us", "acc_0p5us", "acc_1us", "acc_2us",
    "duracao_s",
]


def _descreve_janela(linha: dict) -> str:
    """Coluna legível para a janela de entrada.

    `crop_start_us=None` vira `null` no JSON e NaN no DataFrame, o que se
    confunde visualmente com "chave ausente". Uma coluna textual remove a
    ambiguidade na tabela de ablação.
    """
    a, b = linha.get("crop_start_us"), linha.get("crop_end_us")
    if a is None or b is None:
        return "traço inteiro"
    return f"[{a:g}, {b:g}] µs"


def collect_runs(base: str = RUNS_DIR, full: bool = False) -> pd.DataFrame:
    """Varre `runs/` e monta a tabela comparativa de todas as execuções.

    É esta tabela que vira a tabela de ablação do TCC — ela se preenche sozinha
    conforme as execuções se acumulam.

    `full=True` devolve todas as chaves registradas, não só `COLUNAS_ABLACAO`.
    """
    if not os.path.isdir(base):
        return pd.DataFrame()

    linhas = []
    for nome in sorted(os.listdir(base)):
        p = os.path.join(base, nome, "resumo.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue                       # execução interrompida na escrita
        plano = {"id": d.get("id", nome), "status": d.get("status"),
                 "duracao_s": d.get("duracao_s")}
        for sec in d.get("secoes", {}).values():
            plano.update(sec)
        linhas.append(plano)

    if not linhas:
        return pd.DataFrame()

    for linha in linhas:
        linha["janela"] = _descreve_janela(linha)

    df = pd.DataFrame(linhas).set_index("id")
    if full:
        return df
    cols = [c for c in COLUNAS_ABLACAO if c in df.columns]
    return df[cols]


if __name__ == "__main__":
    df = collect_runs()
    if df.empty:
        print("Nenhuma execução registrada ainda em runs/.")
    else:
        print(df.to_string())
