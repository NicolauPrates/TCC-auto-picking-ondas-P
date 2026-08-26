# Literature notes

Structured summary of each paper read. **This file is what gets read during
sessions** — the PDFs in `papers/` are only opened when a specific detail is
needed. Reading 15 whole PDFs in every conversation would burn context for no
return.

As a side effect, these notes are already the skeleton of the literature review:
each entry carries the formatted reference and its explicit link to this work.

## How to add a paper

1. Put the PDF in `references/papers/` (suggested name: `AuthorYear_topic.pdf`,
   e.g. `Maeda1985_aic_picker.pdf`).
2. Ask: *"take notes on paper X"* — the PDF is read and the entry below filled
   in.
3. Review what was written. These notes are yours; misreadings happen to anyone,
   and a wrong summary propagates silently into the final text.

---

## Entry template

### [Key] Author(s), Year — Short title

- **Full reference:** (ABNT format, or whatever your institution requires)
- **File:** `papers/FileName.pdf`
- **Type:** journal article / conference / thesis / standard / book chapter
- **Problem addressed:**
- **Method:** (data used, architecture or algorithm, metrics)
- **Main results:** (concrete numbers — they serve as comparison points)
- **Limitations stated by the authors:**
- **Relation to this thesis:** *the most important field.* Does it serve as a
  baseline? Does it justify an architectural choice? Does it contradict any of
  our results? Is it from a different context (field seismic vs. laboratory
  ultrasound) and therefore not directly comparable?
- **Expected citation in:** methodology / review / discussion
- **Quotable passages:** (with page numbers)

---

# Papers on file

<!-- Entries go below, alphabetically by key. -->

## Queue (to read)

<!-- Note papers you have found but not yet read, so they are not lost. -->

---

# Bibliography gaps to cover

Topics the text will need to support with a citation, and which have no entry
on file yet:

- [ ] **Classical pickers:** the original STA/LTA formulation; Maeda (1985) for
      AIC. Required for the theoretical background of the baselines section.
- [ ] **Deep learning for seismic picking:** landmark works (PhaseNet, GPD and
      similar) — they situate the method and show the approach is established.
- [ ] **Laboratory ultrasound vs. field seismic:** justifies why results from the
      field literature are not directly comparable to ours (frequency, SNR, time
      scale).
- [ ] **Manual picking error:** what is the typical uncertainty of a human
      analyst? It defines the realistic performance floor — if the label carries
      ±0.5 µs of uncertainty, a MAE below that is not physically interpretable.
- [ ] **Huber loss / robust regression:** supports the choice of loss function.
