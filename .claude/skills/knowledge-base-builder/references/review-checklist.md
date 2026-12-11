# Review checklist (per page, after kb_check passes)

Reread the page with its cited sources open.

- [ ] Each claim about behaviour matches the cited lines (not just the function name).
      Check argument order, units, defaults, error paths, which rank/process does what.
- [ ] Nothing is asserted that is only in your memory of the project; such statements
      are cited to a document or marked "Inferred:".
- [ ] Every quoted snippet is explained, and the explanation matches what the quoted
      lines do (the script only checks that the quote is exact).
- [ ] Illustrative blocks are labelled as such in the prose and are consistent with the
      real code they sketch.
- [ ] Terms are defined on first use or linked to the glossary; acronyms expanded once.
- [ ] The page answers its `summary`; the title and summary use the words a newcomer
      would search for.
- [ ] Tags reflect what the page explains; `related` points to the natural next pages.
- [ ] Version-specific statements say which version (the pinned rev or release).
- [ ] Length: readable in 5 to 15 minutes; split it if it covers two topics.
- [ ] No internal or non-redistributable content if the KB is meant for training data.

Record what you could not verify (e.g. behaviour that depends on run-time configuration)
in the page's Pitfalls or as "Inferred:", and list those pages for expert review.
