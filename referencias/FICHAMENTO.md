# Fichamento de referências

Resumo estruturado de cada artigo lido. **Este arquivo é o que eu leio nas
sessões** — os PDFs em `artigos/` só são abertos quando precisamos de um detalhe
específico. Ler 15 PDFs inteiros a cada conversa gastaria contexto sem retorno.

Como efeito colateral, este fichamento já é o esqueleto da sua revisão
bibliográfica: cada entrada tem a referência formatada e a ligação explícita com
o seu trabalho.

## Como adicionar um artigo

1. Coloque o PDF em `referencias/artigos/` (nome sugerido: `AutorAno_tema.pdf`,
   ex.: `Maeda1985_aic_picker.pdf`).
2. Me peça: *"fiche o artigo X"* — eu leio o PDF e preencho a entrada abaixo.
3. Revise o que escrevi. O fichamento é seu; eu erro de leitura como qualquer um,
   e um resumo errado se propaga silenciosamente para o texto final.

---

## Modelo de entrada

### [Chave] Autor(es), Ano — Título curto

- **Referência completa:** (formato ABNT ou o exigido pela sua instituição)
- **Arquivo:** `artigos/NomeDoArquivo.pdf`
- **Tipo:** artigo de periódico / conferência / tese / norma / capítulo
- **Problema que ataca:**
- **Método:** (dados usados, arquitetura ou algoritmo, métricas)
- **Resultados principais:** (números concretos — servem de comparação)
- **Limitações declaradas pelos autores:**
- **Relação com este TCC:** *o campo mais importante.* Serve de baseline? Justifica
  uma escolha de arquitetura? Contradiz algum resultado nosso? É de um contexto
  diferente (sísmica de campo vs. ultrassom de laboratório) e por isso não
  comparável diretamente?
- **Citação prevista em:** metodologia / revisão / discussão
- **Trechos citáveis:** (com número de página)

---

# Referências fichadas

<!-- As entradas entram abaixo, em ordem alfabética por chave. -->

## A fichar (fila)

<!-- Anote aqui artigos que você encontrou mas ainda não leu, para não perder. -->

---

# Lacunas de bibliografia a cobrir

Temas que o texto vai precisar sustentar com citação, e que ainda não têm
referência fichada:

- [ ] **Pickers clássicos:** formulação original do STA/LTA; Maeda (1985) para o
      AIC. Necessário para a fundamentação teórica da seção de baselines.
- [ ] **Deep learning para picking sísmico:** trabalhos de referência (PhaseNet,
      GPD e similares) — situam o método e mostram que a abordagem é estabelecida.
- [ ] **Diferença ultrassom de laboratório × sísmica de campo:** justifica por que
      resultados da literatura de campo não são diretamente comparáveis aos nossos
      (frequência, SNR, escala de tempo).
- [ ] **Erro do picking manual:** qual a incerteza típica de um analista humano?
      Define o piso realista de desempenho — se o rótulo tem ±0,5 µs de incerteza,
      um MAE abaixo disso não é fisicamente interpretável.
- [ ] **Huber loss / regressão robusta:** sustenta a escolha da função de perda.
