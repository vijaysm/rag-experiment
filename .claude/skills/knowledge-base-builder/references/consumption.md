# Using the knowledge base

## Reading

Open INDEX.md and follow the reading path. Pages render in any Markdown viewer (GitHub,
VS Code preview, mkdocs/Material with `docs_dir` pointing at the folder). Mermaid
diagrams render on GitHub and in mkdocs with the mermaid plugin. Permalinks open the
exact code lines at the pinned revision.

## Retrieval (RAG)

Index the folder as a Markdown source. Split pages at `##` headings, keep the page
title and summary with each chunk, and put the frontmatter tags in the chunk metadata
(filters) and into the indexed text (so keyword search sees them). In the E3SM-RAG
`kb` tool, a `local_docs` source with frontmatter support does this; mark it
`acl_group: public` only if every source of every page is public.

Measure before and after: rerun the retrieval eval on the same questions with and
without the KB, and look per category; pages should lift the topics they cover without
displacing correct code chunks elsewhere.

## Fine-tuning data

Pages are good raw material because each claim is grounded and tagged. Typical uses:

- question-answer pairs per page, each answer citing the page section and the code
  permalink it rests on; check that each answer's key facts appear in the cited text;
- retrieval-augmented examples: the question, the passages the serving retriever
  actually returns for it (plus the gold page chunk), and the cited answer, in the
  serving prompt format;
- code-reading tasks from verified snippets ("what does this block do", "which call
  computes X");
- multi-step questions that follow a walkthrough page across files;
- the pages themselves as continued-pretraining text.

Hold out whole pages (by topic, not by question) for evaluation, and generate eval
questions only from held-out pages, so test questions never paraphrase training text.

**Before training on generated pages, settle two things with the user:**

1. *Source licences.* Derived text inherits obligations from what it summarizes or
   quotes. Exclude internal documents and papers whose licence forbids reuse; code
   quotes carry the code's licence.
2. *Model terms.* The provider terms of the model that wrote the pages may restrict
   using its outputs to train other models (Anthropic's commercial terms do, unless the
   user's agreement says otherwise). If in doubt, use the pages for reading and
   retrieval, and generate training text with an open-weights model whose licence
   allows it, using the checked pages as its grounding.
