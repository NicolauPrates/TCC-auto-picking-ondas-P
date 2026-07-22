# Esqueleto do texto — o que já está sustentado por resultado

Mapa entre as seções do TCC e o material já produzido. A ideia é que escrever
vire *transcrever e justificar*, não *reconstruir de memória*.

Legenda: ✅ pronto · 🔶 parcial · ⬜ pendente

---

## 1. Introdução ⬜
Contexto de picking de ondas P em ensaios de laboratório, motivação para
automatizar (49.213 traços marcados à mão), objetivo e estrutura do trabalho.

## 2. Fundamentação teórica 🔶

### 2.1 Ondas elásticas e primeira chegada ⬜

### 2.2 Pickers clássicos 🔶
- STA/LTA e AIC (Maeda) — formulação em `code/baselines.py` (docstring do módulo).
- **Figura pronta:** `08_funcoes_caracteristicas` — traço, razão STA/LTA e curva
  AIC no mesmo eixo, com os quatro picks sobrepostos.
- ⬜ Falta a citação primária dos dois métodos (ver lacunas no FICHAMENTO).

### 2.3 Redes convolucionais 1-D ⬜
Convolução, campo receptivo, pooling, BatchNorm, regularização.
Justificativas específicas do nosso modelo estão nas docstrings de `model.py`.

## 3. Metodologia ✅ (material completo, falta redigir)

### 3.1 Conjunto de dados ✅
49.213 traços, 2.500 amostras, 10 MHz, janela −50 a +199,9 µs.
Distribuição dos rótulos: mediana 1,4 µs, 98% em [−14,+14], cauda até +135,2 µs.
- **Figura:** `01_distribuicao_picks`
- **Figura:** `02_tracos_com_pick_manual`

### 3.2 Pré-processamento ✅
Normalização por pico (remove ganho/acoplamento, preserva a forma de onda);
cache `.npy` + memmap; split determinístico 70/15/15 com seed 42.
→ docstrings de `data_loader.py`

### 3.3 Arquitetura ✅
CNN 1-D, 4 blocos, decimação 64×, head denso de localização.
**O argumento central:** ausência de Global Average Pooling, porque picking é
localização e não classificação.
→ docstring de `model.py` (contém a justificativa de cada hiperparâmetro)

### 3.4 Função de perda e treinamento ✅
Huber com delta = 2,0 µs (interpretação física direta), Adam, callbacks.
Justificativa ancorada na cauda pesada da distribuição de rótulos.

### 3.5 Métricas ✅
MAE e RMSE em µs; taxas de acerto a 0,5 / 1 / 2 µs. A escolha de reportar MAE
**e** mediana é deliberada: a distância entre as duas mede o peso da cauda.

### 3.6 Protocolo experimental ✅
Baselines calibrados **na validação**, nunca no teste — mesmo tratamento dado à
rede. Uma variável por ablação, seed fixa.

## 4. Resultados 🔶 (aguardando o treino de 60 epochs)

### 4.1 Curvas de aprendizado 🔶
- **Figura:** `03_curvas_aprendizado`

### 4.2 Desempenho no teste 🔶
- **Figura:** `04_diagnostico_erro` (predito×manual, histograma, erro×posição)
- **Figura:** `05_predicoes_amostra`, `06_melhores_predicoes`, `07_piores_predicoes`

### 4.3 Comparação com pickers clássicos ✅ (dados prontos)
- **Figura:** `09_comparacao_metodos`
- **Tabela:** `runs/*/comparacao_metodos.csv`

### 4.4 Ablação: janela de entrada 🔶
- **Tabela:** `runs/_tabela_ablacao.csv`, preenchida automaticamente

## 5. Discussão 🔶

Argumentos já sustentados por número:

- **O ganho da CNN é robustez, não precisão média.** Os clássicos têm MedAE
  competitiva (0,5 µs no híbrido) mas RMSE de 16,6 µs — precisos quando funcionam,
  catastróficos numa minoria. A CNN vence em ~44% dos traços, mas ganha ~5,9 µs
  onde vence e perde ~1,3 µs onde perde. É a assimetria que justifica o método.
- **O viés do STA/LTA (+3,575 µs) é o atraso previsto pela teoria**, medido.
- **A falha do AIC de traço inteiro é do método, não da implementação** —
  verificado contra degrau puro de variância (erro zero).
- **Custo × precisão da janela recortada:** 3× mais rápido, 46% menos parâmetros.
- ⬜ **Honestidade sobre o custo:** os clássicos rodam em segundos e sem
  treinamento; a CNN exigiu 49 mil rótulos manuais. Reconhecer isso fortalece o
  trabalho.
- ⬜ **Piso de desempenho:** qual a incerteza do picking manual? Se for ±0,5 µs,
  um MAE abaixo disso não é fisicamente interpretável. Precisa de referência.

## 6. Conclusão ⬜

---

## Pendências antes de escrever Resultados

1. Rodar 60 epochs com janela e sem janela.
2. Preencher as lacunas de bibliografia (ver `referencias/FICHAMENTO.md`).
3. Decidir a configuração final e justificar — inclusive se a escolha for pelo
   traço inteiro.
