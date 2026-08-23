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

O **GitHub CLI** está em `C:\Program Files\GitHub CLI\gh.exe` e **não está no PATH**
das shells de ferramenta — chame pelo caminho completo.

---

## Estrutura

```
C:\TCC\
  CLAUDE.md              este arquivo
  README.md              porta de entrada para quem chega de fora (coordenador)
  requirements.txt       versões exatas dos pacotes
  code/
    data_loader.py       pipeline (cache .npy + memmap + gerador + recorte)
    model.py             arquitetura CNN 1-D + HuberUs + métricas
    baselines.py         pickers clássicos (STA/LTA, AIC, híbrido)
    run_logger.py        registro autodescritivo de cada execução
    external_data.py     leitura/alinhamento de conjuntos externos
    eval_externo.py      avaliação de generalização em dataset_2
    TCC_Training.ipynb   painel principal
    Manual_pickings.csv  rótulos do treino (49.213 linhas)
    dataset/             49.213 CSVs                    [não versionado]
    dataset_2/           16 CSVs externos + labels.csv  [versionado, 1,1 MB]
    cache/               waveforms_f32.npy, 469 MB      [não versionado]
    runs/                uma pasta por execução de treino
    avaliacao_externa/   resultados do teste em dataset_2
    figures/             figuras de nível de dataset
    artifacts/           legado das execuções de 2 epochs (antes do run_logger)
  referencias/
    artigos/             PDFs
    FICHAMENTO.md        resumo estruturado de cada artigo
  texto/
    ESQUELETO.md         mapa seção do TCC ↔ resultado já produzido
```

---

## Dados

### Treino — `dataset/`

| | |
|---|---|
| Traços | 49.213 (IDs 1–49213, nenhum faltando, nenhum rótulo nulo) |
| Amostras por traço | 2.500 |
| Taxa de amostragem | 10 MHz (dt = 0,1 µs) |
| Eixo de tempo | −50,0 a +199,9 µs |
| Rótulo | tempo de chegada da P em µs, relativo ao *trigger* |

Distribuição dos picks: mediana 1,4 µs; 98% em [−14, +14]; **cauda pesada** até
+135,2 µs. É essa cauda que justifica a Huber no lugar da MSE.

⚠️ **O cabeçalho do CSV de rótulos tem um typo**: `"P-wave arrrival relative to
trigger time (microsecond)"` — com três `r`. `data_loader._find_pick_column()`
procura por substring justamente para tolerar isso.

### Externo — `dataset_2/`

16 traços de **material diferente** (alumínio 75 mm de calibração + rocha
R01 sob tensão axial de 6 a 40 MPa). Formato **incompatível** com o treino,
tratado por `external_data.py`:

| | treino | dataset_2 |
|---|---|---|
| cabeçalho | 1 linha | 3 (nomes + unidades + branco) |
| colunas | `Time (Microsecond)`, `Voltage (V)` | `Time`, `Channel A`, `Channel B` |
| amostras | 2.500 | 2.006 |
| eixo de tempo | −50,0 a 199,9 µs | ~0 a 200,45 µs |
| dt | 0,1 µs | 0,1 µs (igual) |

`Channel A` é o sinal, `Channel B` é o gatilho (~4,99 V constante) — verificado
pelo salto de 19× no RMS após a chegada. O `pick_P_us` do `labels.csv` **inclui o
atraso de sistema** (o t=0 é o pulso elétrico), então os picks ficam todos em
~19 µs — percentil 99,4 da distribuição de treino.

---

## Decisões de projeto e por quê

As justificativas completas estão nas *docstrings* dos módulos — são material
direto para a metodologia. Resumo do que já está decidido, para não relitigar:

- **Sem Global Average Pooling.** Picking é *localização*; o GAP é invariante à
  translação e apagaria justamente a informação de posição temporal que é a
  resposta. O encoder preserva o eixo do tempo e o head usa `Flatten`.
  **Consequência prática:** a rede é sensível à posição, então qualquer dado novo
  precisa ser alinhado à grade temporal do treino antes da inferência.
- **Kernels decrescentes 9→7→5→3**, casados com o período do wavelet a 10 MHz.
- **MaxPooling** como detector de energia — análogo ao que o STA/LTA computa.
- **Dropout só no head denso**, nunca nos blocos convolucionais.
- **Loss `HuberUs(delta=2.0 µs)`** — quadrática abaixo de 2 µs, linear acima.
- **Cache `.npy` + memmap.** A conversão roda uma vez (`build_cache()`, idempotente).
- **Split determinístico** (seed 42, 70/15/15) embaralhado por ID.
- **Baselines calibrados na validação**, nunca no teste — mesmo tratamento dado à
  rede.

---

## Armadilhas conhecidas (todas já custaram tempo uma vez)

1. **Bug do Keras 3.10:** `keras.losses.Huber.get_config()` **não serializa o
   `delta`** — ao recarregar um checkpoint ele volta silenciosamente para 1.0.
   Por isso existe `HuberUs` em `model.py`. Não troque por `keras.losses.Huber`.

2. **Alvo relativo com recorte de janela.** Com `crop_*` ativo, o gerador entrega
   o alvo **relativo ao início da janela**. Use `test_ds.true_targets()` e
   `to_absolute_us()`. Escrever `picks_all[test_idx]` dá erro constante de 30 µs,
   silencioso, com as curvas ainda parecendo boas.

3. **CWD do notebook.** No VS Code o kernel pode iniciar em `C:\TCC` e não em
   `C:\TCC\code`. A primeira célula (bootstrap) corrige — precisa rodar antes de tudo.

4. **Sobrescrita entre execuções.** Resolvido por `run_logger.py`: cada execução
   grava em `runs/<data>__<etiqueta>/`. Não volte a escrever em caminhos fixos.

5. **A etiqueta da pasta não é a configuração.** O campo `EXTRA` do notebook é
   digitado à mão e já divergiu: um run rotulado `norm_std` rodou com `peak`
   (corrigido em 23/08/2026). **Leia sempre o `resumo.json`**, que é gerado do
   próprio `dataclass` e não tem como divergir. A ablação de normalização
   **nunca foi rodada de fato**.

6. **Comparar contra um preditor trivial antes de comemorar.** No teste externo,
   uma constante bate a CNN (ver abaixo). Sempre que a amplitude dos rótulos for
   pequena, calcule o MAE de "prever sempre a mediana" antes de reportar.

7. **Preenchimento de região ausente com zeros cria onset falso.** Em dados sem
   região pré-gatilho, preencher com zeros produz um degrau DC que a rede lê como
   chegada: MAE 5,03 µs contra 0,38 µs preenchendo com ruído do próprio traço.

---

## Convenções

- **Tudo em português**, inclusive comentários, docstrings e rótulos de figura.
- **Unidades sempre em µs**, nunca em amostras ou valores normalizados.
- Figuras salvas em **PNG 300 dpi + PDF vetorial** via `save_fig()`.
- Ablações: mude **uma** variável por vez e mantenha `seed=42`.

---

## Estado atual (23/08/2026)

Pipeline completo e validado. **Os dois treinos de 60 epochs já foram rodados**
(ambos com `normalization="peak"`; a diferença entre eles é só a janela).

### Resultados no conjunto de teste (7.383 traços, idêntico para todos)

| método | MAE | MedAE | RMSE | viés | ≤1 µs | ≤2 µs |
|---|---|---|---|---|---|---|
| **CNN traço inteiro** | **0,862** | **0,315** | 3,040 | +0,043 | **82,1%** | 91,3% |
| CNN janela [−30,60] | 0,917 | 0,371 | 3,246 | +0,090 | 79,5% | 90,8% |
| Híbrido STA/LTA→AIC | 3,323 | 0,500 | 16,61 | +1,822 | 72,2% | 84,3% |
| STA/LTA | 4,514 | 1,300 | 17,46 | +3,575 | 36,8% | 66,2% |
| AIC (traço inteiro) | 57,89 | 61,40 | 65,21 | +57,50 | 8,9% | 10,5% |

### Custo de treino

| | epochs | s/epoch | duração | parâmetros |
|---|---|---|---|---|
| traço inteiro | 54 de 60 (melhor: 42) | 51,4 | 1h19m | 447.761 |
| janela [−30,60] | 46 de 60 (melhor: 34) | 16,3 | 23m | 242.961 |

O `EarlyStopping` (paciência 12) encerrou os dois antes das 60 — é o
comportamento projetado, não falha.

### Leituras importantes

- **O traço inteiro vence, mas por pouco.** Comparando no **mesmo subconjunto**
  (os 7.371 traços dentro da janela, excluindo os 12 fora): 0,794 vs 0,833 µs —
  vantagem de 0,04 µs, ~5%. Em 44,5% dos traços a janela é melhor. O preço dessa
  vantagem é **3,15× mais tempo de treino e 84% mais parâmetros**. Para a defesa,
  o argumento custo-benefício favorece a janela.
- **O ganho da CNN é robustez, não precisão média.** O híbrido tem MedAE de
  0,500 µs (competitivo) mas RMSE de 16,6 µs: preciso quando funciona,
  catastrófico numa minoria. A CNN de traço inteiro vence o híbrido em **69,2%**
  dos traços, **ganhando 3,92 µs onde vence e perdendo 0,83 µs onde perde**. Essa
  assimetria é o argumento central da defesa.
- **O viés do STA/LTA é +3,575 µs** — o atraso estrutural previsto na teoria,
  medido.
- **O AIC de traço inteiro falha por limitação do método**, não por bug: a
  implementação acerta um degrau puro de variância na amostra exata; é o
  decaimento do wavelet que desloca o mínimo global.

---

## Teste externo em `dataset_2` (23/08/2026)

Rodado com `eval_externo.py`. **Resultado com ressalva importante.**

- **O que funcionou:** sem nenhuma correção de alinhamento, a rede teve viés de
  **−0,006 µs** e **não disparou no transiente elétrico em nenhum dos 16 traços**
  (predição mínima 14,26 µs; o transiente está em t≈0 e é 11× o ruído, sendo o
  pico global em 9 dos 16). Ela localiza a chegada em material novo, com um
  artefato que nunca viu — evidência real de generalização.
- **O que não funcionou:** um **preditor constante (19,22 µs) atinge MAE
  0,189 µs contra 0,382 µs da melhor configuração da CNN**. E a rede não
  reproduz a tendência física: os rótulos correlacionam com a tensão axial em
  r = −0,960, a CNN em r = −0,389.
- **Por quê:** a amplitude dos rótulos (0,71 µs, de 18,81 a 19,52) é **menor que
  a precisão do modelo** (MAE 0,86 µs). O conjunto não tem poder estatístico para
  avaliar precisão — qualquer método com resolução ~0,9 µs falha em resolver
  diferenças de 0,05 µs.

**Como reportar no TCC:** o modelo localiza a chegada em material novo (viés ≈ 0,
sem correção), mas estes 16 traços não permitem avaliar precisão. Para medir
precisão seria preciso um conjunto externo com chegadas espalhadas por dezenas de
µs, não concentradas em 0,7 µs.

---

## GitHub

Repositório **privado**: `NicolauPrates/TCC-auto-picking-ondas-P` (branch `main`).

- `dataset/` (2,84 GB) vai por **Release** (tag `dataset-v1`, `dataset.zip` 550 MB),
  fora do histórico git. `dataset_2/` (1,1 MB) é versionado direto.
- Figuras **são** versionadas de propósito, para o coordenador ver resultados sem
  rodar nada. `*.keras` e `*.zip` não.
- **Faça commit e push quando o usuário pedir**, não por iniciativa própria.
- Pendente: convidar o coordenador como colaborador (repo privado é invisível sem
  convite; não existe "solicitar acesso" em repo de conta pessoal).

---

## Próximos passos

1. **Ablação de normalização** — nunca foi rodada de fato (ver armadilha 5).
   `normalization="std"` vs `"peak"`, traço inteiro, `EXTRA="norm_std"`.
2. **Ablação de augmentação** — `aug_shift_samples=0` para quantificar o ganho da
   janela deslizante.
3. **Ablação de perda** — `huber_delta=2.0` vs MSE (`huber_delta=1e6`).
4. **Bibliografia** — 5 lacunas listadas em `referencias/FICHAMENTO.md`. A mais
   importante: qual a incerteza do picking manual? Ela define o piso realista de
   desempenho; se for ±0,5 µs, um MAE abaixo disso não é interpretável.
5. **Redação** — `texto/ESQUELETO.md` mapeia o que já está sustentado por
   resultado. A metodologia está completa; falta redigir, não descobrir.
