# TCC — Auto-picking de ondas P com Deep Learning

Trabalho de Conclusão de Curso em **Engenharia de Petróleo**.

Uma rede neural convolucional (CNN 1-D) que marca automaticamente o tempo de
chegada da onda compressional (onda P) em traços acústicos de laboratório,
substituindo a marcação manual. O conjunto tem **49.213 traços** rotulados à mão,
amostrados a 10 MHz.

O trabalho também compara a rede com três métodos clássicos de picking (STA/LTA,
AIC e um híbrido), para medir o ganho real trazido pelo aprendizado profundo.

---

## Estrutura das pastas

```
TCC/
  README.md              este arquivo
  requirements.txt       versões exatas dos pacotes necessários
  CLAUDE.md              documentação técnica completa (decisões e justificativas)

  code/                  todo o código e os dados
    TCC_Training.ipynb   >>> PAINEL PRINCIPAL — roda tudo a partir daqui <<<
    data_loader.py       prepara e carrega os dados em lotes (batches)
    model.py             arquitetura da rede neural + função de perda + métricas
    baselines.py         métodos clássicos de comparação (STA/LTA, AIC, híbrido)
    run_logger.py        salva cada treino numa pasta própria, sem sobrescrever
    Manual_pickings.csv  os rótulos (tempo de chegada marcado à mão)
    dataset/             49.213 CSVs — baixe da aba "Releases" (ver abaixo)
    cache/               gerado automaticamente na 1ª execução (não vem junto)
    runs/                resultados de cada treino já realizado

  referencias/           artigos (PDFs) e fichamentos
  texto/                 rascunhos das seções do TCC
```

---

## Para apenas LER os resultados (sem instalar nada)

Cada treino realizado tem uma pasta em `code/runs/`. Dentro dela:

- **`resumo.txt`** — em texto simples, toda a configuração e todos os resultados
  daquele treino (número de epochs, com/sem janela, MAE, RMSE, comparação com os
  métodos clássicos). **Comece por aqui.**
- **`figuras/`** — todos os gráficos daquele treino, em PNG e PDF.
- `comparacao_metodos.csv`, `test_predictions.csv` — tabelas de resultado.

O arquivo **`code/runs/_tabela_ablacao.csv`** reúne todos os treinos lado a lado —
é a tabela comparativa geral.

---

## Para RODAR o projeto

> **Antes de começar — baixe o dataset.** Os 49.213 arquivos de forma de onda
> (2,84 GB) não ficam no repositório git. Baixe `dataset.zip` na aba
> **Releases** deste projeto no GitHub e extraia dentro de `code/`, de modo a
> obter a pasta `code/dataset/` com os CSVs. Sem isso o notebook não tem os
> dados para ler. (As **figuras** já estão no repositório, então dá para ver as
> formas de onda e os resultados sem baixar o dataset.)

### 1. Instalar o Python e as dependências

Requer **Python 3.12** com os pacotes listados em `requirements.txt`. A forma mais
simples é instalar o **Anaconda** (https://www.anaconda.com/download), que já traz
numpy, pandas e matplotlib. Depois, num terminal:

```
pip install -r requirements.txt
```

### 2. Abrir o painel principal

Abra `code/TCC_Training.ipynb` no **Jupyter** ou no **VS Code**.

### 3. Executar as células de cima para baixo

- A **primeira célula** (bootstrap) localiza a pasta do projeto automaticamente —
  não é preciso ajustar caminho nenhum.
- A **primeira execução** converte os 49 mil CSVs num arquivo de cache. Isso leva
  alguns minutos e **roda uma única vez**; os treinos seguintes reaproveitam o
  cache.
- Um treino completo (60 epochs) leva de **~15 min** (com janela de entrada) a
  **~45 min** (traço inteiro) em um computador **sem placa de vídeo dedicada**.

### 4. Onde os resultados aparecem

Cada execução cria automaticamente uma nova pasta em `code/runs/`, identificada por
data/hora e configuração. Nada é sobrescrito — dá para comparar quantos treinos
quiser.

---

## Problema comum no Windows

Se ao rodar aparecer um erro dizendo que o **Python não foi encontrado** (ou uma
janela da Microsoft Store abrir), é porque o comando `python` está apontando para
um atalho quebrado do Windows. Use o caminho completo do interpretador do Anaconda.
Exemplo (ajuste o nome de usuário):

```
& "C:\Users\SEU_USUARIO\anaconda3\python.exe" script.py
```

No Jupyter/VS Code isso não costuma acontecer, desde que o kernel selecionado seja
o do Anaconda. O arquivo `CLAUDE.md` detalha esse e outros pontos técnicos.

---

## Entendendo os números (leitura rápida)

Todas as métricas estão em **microssegundos (µs)** — o erro físico de marcação.

- **MAE** — erro médio absoluto. Quanto menor, melhor.
- **RMSE** — parecido, mas penaliza mais os erros grandes; a diferença entre RMSE e
  MAE indica quão pesada é a "cauda" de erros graves.
- **MedAE** — a mediana do erro. Comparar com o MAE mostra o peso dos casos ruins.
- **≤1 µs** — fração dos traços marcados com erro menor que 1 µs (na prática, o
  quanto o método dispensa revisão manual).

O argumento central do trabalho: os métodos clássicos são precisos *quando
funcionam*, mas falham gravemente numa minoria de traços; o ganho da rede neural
está em **não errar feio**, não em acertar melhor o caso fácil.
