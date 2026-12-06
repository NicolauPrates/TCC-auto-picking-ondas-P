# Modelo de Monografia/Dissertação/Tese (LENEP/CCT/UENF) em LaTeX

Esta é a versão em LaTeX do modelo LyX `Monografia-Dissertacao-Tese-master.lyx`.
Ela gera o mesmo documento (mesmas 67 páginas, com as mesmas quebras de página).
A conversão foi feita com o exportador do próprio LyX e depois o código foi limpo.

## Como usar no Overleaf (ou TeXPage etc.)

1. Overleaf → **New Project → Upload Project** → envie o arquivo `Template-LaTeX.zip`.
2. Em **Menu**, confira:
   - **Compiler:** `pdfLaTeX`
   - **Main document:** `main.tex`
3. Clique em **Recompile**. O Overleaf roda pdfLaTeX, BibTeX e makeindex sozinho.

Para compilar no seu computador (MiKTeX/TeX Live):

```bash
latexmk -pdf main.tex
```

## Estrutura

| Arquivo/pasta | O que é |
|---|---|
| `main.tex` | Arquivo mestre: preâmbulo, metadados do PDF e ordem dos capítulos |
| `capitulos/Cap0-Capa.tex` | Capa, folha de rosto, folha de aprovação, dedicatória, agradecimentos, epígrafe |
| `capitulos/Cap-Nomenclatura.tex` | Nomenclatura (lista de símbolos) |
| `capitulos/Cap-ResumoAbstract.tex` | Resumo e Abstract |
| `capitulos/Cap1-Introducao.tex` … `Cap7-Conclusoes.tex` | Capítulos do texto |
| `capitulos/Cap-Apendice_A.tex`, `Cap-Apendice_B.tex` | Apêndices (o B ensina citações, figuras, tabelas, listagens) |
| `bibliografia.bib` | Suas referências (BibTeX) |
| `imagens/` | Figuras usadas no modelo |
| `listagens/` | Códigos-fonte incluídos no Apêndice B |
| `abnt.cls`, `abntcite.sty`, `abntex-abrev.sty`, `abntex-abrev-pt_BR.def`, `nbr10520-2002.def`, `nbr10522-1988.def`, `cvs-id.def`, `abnt-options.bib` | Classe e pacotes do **abntex1** usados pelo modelo. **Não apague nem mova esses arquivos:** eles precisam ficar na raiz do projeto. |

## Equivalências LyX → LaTeX

- **Notas amarelas do LyX:** viraram comentários que começam com `%% NOTA:`. Elas não aparecem no PDF, como no LyX.
- **Título, autor, assunto e palavras-chave do PDF:** ficam no `\hypersetup{...}` do `main.tex` (no LyX: Documento → Configurações → Propriedades do PDF).
- **Cabeçalho das páginas pré-textuais:** é definido com `\lhead{...}`, como no original.
- **Adicionar figuras:** coloque o arquivo em `imagens/` e use `\includegraphics{imagens/arquivo.png}`.
- **Adicionar um capítulo:** crie `capitulos/MeuCapitulo.tex` e acrescente `\include{capitulos/MeuCapitulo}` no `main.tex`.

## Diferenças em relação ao PDF original

- **Hifenização:** o PDF original foi gerado com os padrões de hifenização do inglês, por exemplo "sug-estões" e "baix-ado". Esta versão usa os do português ("suges-tões", "bai-xado"), que é o correto. Por isso algumas linhas quebram em outro ponto, mas as páginas continuam as mesmas.
- **Arquivos que faltavam:** as imagens e as listagens de código ficavam em pastas fora do diretório do modelo (`../imagens`, `../listagens`). Elas foram recuperadas do PDF original e agora ficam dentro do projeto.
- **Logomarcas ANP/FINEP/MCT:** a tabela de logos na capa estava desativada (dentro de uma nota) no modelo original e continua comentada. Para usá-la, coloque os arquivos em `imagens/logomarcas/` e descomente o bloco em `Cap0-Capa.tex`.
- **Citação indefinida:** a chave `metcient-LaudemiraSilvaRabelo`, usada em `Cap-ResumoAbstract.tex`, não existe no `bibliografia.bib`. Ela já aparecia como "(??)" no PDF original. Ao escrever o seu resumo, troque ou remova essa citação.
