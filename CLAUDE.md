# TCC — Auto-picking de ondas P com Deep Learning

Trabalho de Conclusão de Curso em **Engenharia de Petróleo**. Objetivo: treinar uma
CNN 1-D que marque automaticamente o tempo de chegada da onda compressional (onda P)
em traços acústicos de laboratório, substituindo o picking manual.

---

## Ambiente — leia antes de rodar qualquer coisa

**O interpretador é `C:\Users\Pinguim\anaconda3\python.exe`.** Chamar `python` direto
**falha**: o PATH resolve para o stub da Microsoft Store, que sai com erro pedindo
instalação. O `conda` também não está no PATH (fica em
`C:\Users\Pinguim\anaconda3\Scripts\conda.exe`).

```powershell
& "C:\Users\Pinguim\anaconda3\python.exe" script.py
```

Python 3.12.3 · TensorFlow 2.18.1 · Keras 3.10.0 · treino em CPU (sem GPU).
Scripts fora de `code/` precisam de `sys.path.insert(0, r"C:\TCC\code")`.

---

## Estrutura

```
C:\TCC\
  CLAUDE.md              este arquivo
  code/                  todo o código e os dados
    data_loader.py       pipeline (cache .npy + memmap + gerador em batches)
    model.py             arquitetura CNN 1-D + loss + métricas
    baselines.py         pickers clássicos (STA/LTA, AIC, híbrido)
    run_logger.py        registro autodescritivo de cada execução
    TCC_Training.ipynb   painel principal
    Manual_pickings.csv  rótulos (49.213 linhas)
    dataset/             49.213 CSVs de forma de onda  [não versionado]
    cache/               waveforms_f32.npy, 469 MB      [não versionado]
    runs/                uma pasta por execução
    figures/             figuras de nível de dataset
  referencias/
    artigos/             PDFs
    FICHAMENTO.md        resumo estruturado de cada artigo
  texto/                 rascunhos das seções do TCC
```

---

## Dados

| | |
|---|---|
| Traços | 49.213 (IDs 1–49213, nenhum faltando, nenhum rótulo nulo) |
| Amostras por traço | 2.500 |
| Taxa de amostragem | 10 MHz (dt = 0,1 µs) |
| Eixo de tempo | −50,0 µs a +199,9 µs |
| Rótulo | tempo de chegada da P em µs, relativo ao *trigger* |

Distribuição dos picks: mediana 1,4 µs; 98% em [−14, +14]; **cauda pesada** até
+135,2 µs. É essa cauda que justifica a Huber no lugar da MSE.

⚠️ **O cabeçalho do CSV de rótulos tem um typo**: `"P-wave arrrival relative to
trigger time (microsecond)"` — com três `r`. `data_loader._find_pick_column()`
procura por substring justamente para tolerar isso (e continuar funcionando se o
typo for corrigido).

---

## Decisões de projeto e por quê

As justificativas completas estão nas *docstrings* dos módulos — são material
direto para a metodologia. Resumo do que já está decidido, para não relitigar:

- **Sem Global Average Pooling.** Picking é *localização*; o GAP é invariante à
  translação e apagaria justamente a informação de posição temporal que é a
  resposta. O encoder preserva o eixo do tempo e o head usa `Flatten`.
- **Kernels decrescentes 9→7→5→3**, casados com o período do wavelet a 10 MHz.
- **MaxPooling** como detector de energia — análogo ao que o STA/LTA computa.
- **Dropout só no head denso**, nunca nos blocos convolucionais (apagar posições
  temporais degrada localização).
- **Loss `HuberUs(delta=2.0 µs)`** — quadrática abaixo de 2 µs, linear acima,
  limitando o peso de rótulos manuais grosseiramente errados.
- **Cache `.npy` + memmap.** Ler 49 mil CSVs a cada epoch tornaria o parsing o
  gargalo. A conversão roda uma vez (`build_cache()`, idempotente).
- **Split determinístico** (seed 42, 70/15/15) embaralhado por ID — corte
  sequencial vazaria a ordem de aquisição.

---

## Armadilhas conhecidas (todas já custaram tempo uma vez)

1. **Bug do Keras 3.10:** `keras.losses.Huber.get_config()` **não serializa o
   `delta`** — ao recarregar um checkpoint ele volta silenciosamente para 1.0.
   Por isso existe `HuberUs` em `model.py`. Não troque por `keras.losses.Huber`.

2. **Alvo relativo com recorte de janela.** Com `crop_*` ativo, o gerador entrega
   o alvo **relativo ao início da janela**. Use `test_ds.true_targets()` e
   `to_absolute_us()`. Escrever `picks_all[test_idx]` dá um erro constante de
   30 µs, silencioso, com as curvas ainda parecendo boas.

3. **CWD do notebook.** No VS Code, `jupyter.notebookFileRoot` aponta para o
   workspace, então o kernel pode iniciar em `C:\TCC` e não em `C:\TCC\code`.
   A primeira célula do notebook (bootstrap) corrige isso — ela precisa rodar
   antes de tudo.

4. **Sobrescrita entre execuções.** Resolvido por `run_logger.py`: cada execução
   grava em `runs/<data>__<etiqueta>/`. Não volte a escrever em caminhos fixos.

---

## Convenções

- **Tudo em português**, inclusive comentários, docstrings e rótulos de figura.
- **Unidades sempre em µs**, nunca em amostras ou valores normalizados. As
  métricas reportadas (`mae_us`, `rmse_us`) são físicas de propósito.
- Figuras salvas em **PNG 300 dpi + PDF vetorial** via `save_fig()`.
- Ablações: mude **uma** variável por vez e mantenha `seed=42`.

---

## Estado atual (21/07/2026)

Pipeline completo e validado ponta a ponta. Resultados até aqui são **provisórios
(2 epochs apenas)** — o treino de 60 epochs ainda não foi rodado.

| | MAE | MedAE | ≤1 µs |
|---|---|---|---|
| CNN, traço inteiro (2 ep) | 1,074 µs | 0,493 | 73,2% |
| CNN, janela [−30,60] (2 ep) | 1,419 µs | 0,784 | 60,4% |
| Híbrido STA/LTA→AIC | 3,323 µs | 0,500 | 72,2% |
| STA/LTA | 4,514 µs | 1,300 | 36,8% |
| AIC (traço inteiro) | 57,89 µs | 61,40 | 8,9% |

Leituras importantes:

- O **viés do STA/LTA é +3,575 µs** — o atraso estrutural previsto na teoria,
  medido.
- O **AIC de traço inteiro falha por limitação do método**, não por bug: a
  implementação acerta um degrau puro de variância na amostra exata; é o
  decaimento do wavelet que desloca o mínimo global.
- Os clássicos são **precisos quando funcionam e falham catastroficamente numa
  minoria** (MedAE 0,5 µs vs RMSE 16,6 µs). O ganho da CNN está em não errar
  feio, não em acertar melhor o caso fácil. Esse é o argumento da defesa.
- A janela recortada é **3× mais rápida (15 s/epoch vs 45 s) e tem 46% menos
  parâmetros**, mas ficou **atrás** em precisão com 2 epochs. Pendente decidir
  com o treino completo — e vale comparar também a *custo igual*.

### Próximo passo
Rodar 60 epochs nas duas configurações (janela e traço inteiro). A tabela de
ablação da seção 12 do notebook se preenche sozinha a partir de `runs/`.
