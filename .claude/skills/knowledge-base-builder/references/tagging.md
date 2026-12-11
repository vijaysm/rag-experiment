# Semantic tagging

Tags exist so a reader can find "everything about X" and a retriever or trainer can
filter and balance. They only work if the vocabulary is small, fixed and applied
consistently, so:

1. **Derive facets from the topic map, before writing.** Three to five facets usually
   suffice. Common ones:
   - `component`: the software units (repos, libraries, modules) a page is about;
   - `topic`: the ideas and tasks (an algorithm, a workflow step, a data flow);
   - `kind` and `level` are frontmatter fields already; do not duplicate them as tags;
   - `language`: languages of quoted code;
   - optional: `audience` (user, developer, maintainer), `scale` (serial, parallel,
     GPU), `stage` (setup, run-time, post-processing), `math` (discretization,
     conservation, ...).
2. **Values are nouns in kebab-case**, one concept each, about 5 to 20 per facet.
   Prefer the field's own terms (`coverage`, `comm-graph`), not invented ones.
3. **Tag what the page substantially explains**, not every word it mentions. Two to
   four `topic` values per page is typical; more means the page should be split.
4. **Change the vocabulary deliberately**: add a value in kb.yaml first, then use it;
   kb_check rejects anything else. When renaming, update every page in the same change.
5. A page's `summary` is the other half of semantic retrieval: write it as the answer
   to "what will I learn here?", with the key terms spelled out.
