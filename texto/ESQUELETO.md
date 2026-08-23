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

## 4. Resultados ✅ (dois treinos de 60 epochs concluídos em 22 e 30/07/2026)

### 4.1 Curvas de aprendizado ✅
- **Figura:** `03_curvas_aprendizado` (em cada pasta de `runs/`)
- O `EarlyStopping` encerrou os dois antes das 60 epochs — traço inteiro na 54
  (melhor: 42), janela na 46 (melhor: 34). É o comportamento projetado, e vale
  dizer isso no texto: reportar "60 epochs" seria incorreto.

### 4.2 Desempenho no teste ✅ — 7.383 traços, idêntico para todos os métodos

| método | MAE | MedAE | RMSE | viés | ≤1 µs |
|---|---|---|---|---|---|
| **CNN traço inteiro** | **0,862** | **0,315** | 3,040 | +0,043 | **82,1%** |
| CNN janela [−30,60] | 0,917 | 0,371 | 3,246 | +0,090 | 79,5% |
| Híbrido STA/LTA→AIC | 3,323 | 0,500 | 16,61 | +1,822 | 72,2% |
| STA/LTA | 4,514 | 1,300 | 17,46 | +3,575 | 36,8% |
| AIC (traço inteiro) | 57,89 | 61,40 | 65,21 | +57,50 | 8,9% |

- **Figura:** `04_diagnostico_erro` (predito×manual, histograma, erro×posição)
- **Figura:** `05_predicoes_amostra`, `06_melhores_predicoes`, `07_piores_predicoes`
- **Fonte dos números:** `runs/*/resumo.txt` (gerado do próprio `dataclass`)

### 4.3 Comparação com pickers clássicos ✅
- **Figura:** `09_comparacao_metodos`
- **Tabela:** `runs/*/comparacao_metodos.csv`

### 4.4 Ablação: janela de entrada ✅
- **Tabela:** `runs/_tabela_ablacao.csv`, preenchida automaticamente
- **Resultado:** o traço inteiro vence, mas por pouco. No **mesmo subconjunto**
  (7.371 traços dentro da janela, excluindo os 12 fora): **0,794 vs 0,833 µs** —
  0,04 µs de vantagem, ~5%. Em **44,5%** dos traços a janela é melhor.
- **O preço:** 3,15× mais tempo de treino (51,4 vs 16,3 s/epoch) e 84% mais
  parâmetros (447.761 vs 242.961). O argumento custo-benefício favorece a janela.

### 4.5 Teste externo em `dataset_2` ✅ — 16 traços de material novo
- **Figuras:** `avaliacao_externa/dataset_2/figuras/E1_tracos_externos`,
  `E2_tendencia_fisica`
- **Resultado com ressalva** — ver a discussão em 5.

## 5. Discussão 🔶

Argumentos já sustentados por número:

- **O ganho da CNN é robustez, não precisão média.** ⭐ *o argumento central.*
  Os clássicos têm MedAE competitiva (0,500 µs no híbrido) mas RMSE de 16,6 µs —
  precisos quando funcionam, catastróficos numa minoria. Com os 60 epochs a CNN
  de traço inteiro vence o híbrido em **69,2%** dos traços, **ganhando 3,92 µs
  onde vence e perdendo 0,83 µs onde perde**. É essa assimetria que justifica o
  método, e ela ficou muito mais forte com o treino completo (nos 2 epochs de
  teste era 44% / 5,9 / 1,3).
- **O viés do STA/LTA (+3,575 µs) é o atraso previsto pela teoria**, medido.
- **A falha do AIC de traço inteiro é do método, não da implementação** —
  verificado contra degrau puro de variância (erro zero na amostra exata).
- **Custo × precisão da janela recortada:** 3,15× mais rápido, 46% menos
  parâmetros, por 5% de MAE. Ver 4.4.
- **Generalização para material novo (`dataset_2`) — resultado honesto e com
  ressalva.** Sem nenhuma correção de alinhamento a rede teve viés de
  **−0,006 µs** e **não disparou no transiente elétrico em nenhum dos 16 traços**
  (o transiente está em t≈0, vale 11× o ruído e é o pico global em 9 deles).
  Ela localiza a chegada em material que nunca viu. **Porém**: um preditor
  constante (19,22 µs) atinge MAE 0,189 µs contra 0,382 µs da CNN, e a rede não
  reproduz a tendência tensão–velocidade (r = −0,39 contra −0,96 do rótulo
  manual). A causa é o conjunto, não o modelo: a amplitude dos rótulos (0,71 µs)
  é menor que a precisão do método (0,86 µs). **Reportar como "localiza, mas
  este conjunto não permite avaliar precisão".**
- ⬜ **Honestidade sobre o custo:** os clássicos rodam em segundos e sem
  treinamento; a CNN exigiu 49 mil rótulos manuais. Reconhecer isso fortalece o
  trabalho.
- ⬜ **Piso de desempenho:** qual a incerteza do picking manual? Se for ±0,5 µs,
  um MAE abaixo disso não é fisicamente interpretável. Precisa de referência.

## 6. Conclusão ⬜

---

## Pendências

1. ✅ ~~Rodar 60 epochs com janela e sem janela.~~ Feito (22 e 30/07/2026).
2. ⬜ **Decidir a configuração final e justificar.** O traço inteiro tem MAE
   melhor (0,862 vs 0,917); a janela custa 3,15× menos. Qualquer das duas é
   defensável — o que não pode faltar é a justificativa explícita.
3. ⬜ **Ablação de normalização** — `peak` vs `std`. Nunca foi rodada de fato:
   a execução rotulada `norm_std` usou `peak` (etiqueta digitada à mão que
   divergiu da configuração; corrigido em 23/08/2026).
4. ⬜ Preencher as lacunas de bibliografia (ver `referencias/FICHAMENTO.md`).
   A mais importante para a discussão: a incerteza do picking manual.
5. ⬜ Se quiser medir **precisão** em dados externos, seria preciso um conjunto
   com chegadas espalhadas por dezenas de µs — os 16 traços de `dataset_2` estão
   concentrados em 0,7 µs e não têm poder estatístico para isso.
