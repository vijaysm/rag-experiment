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

Numbers for the source-code questions (`tab:code`, section "Transfer to
source-code questions") come from the bundle's
`work/answers-local-{base,ft}@moab_seed.jsonl` and `work/eval-local-*@moab_seed.txt`
(job 212448); their judged correctness is not in the text yet (a `TODO(judge)`
comment marks the place).

Sophia has no TeX installation; build on a workstation or Overleaf (upload the
whole `paper/` folder, including `data/`).
