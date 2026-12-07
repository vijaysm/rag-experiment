# Manuscript: retrieval-augmented fine-tuning of a grounded assistant for E3SM/MOAB

- `main.tex`: the manuscript; `refs.bib`: bibliography.
- `data/`: training/eval loss curves, per-question verdicts and answer lengths used
  by the figures and tables (regenerate with `python make_data.py`, which also prints
  every statistic quoted in the text).

Build (needs a TeX distribution with pgfplots, algorithmicx, cleveref):

```bash
cd paper
latexmk -pdf main.tex      # or: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Sophia has no TeX installation; build on a workstation or Overleaf (upload the
whole `paper/` folder, including `data/`).
