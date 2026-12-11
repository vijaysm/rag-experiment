# Page template

Copy this, keep the section order where it fits, drop sections that would be empty.

````markdown
---
id: imoab-coverage-mesh             # == file name without .md; lowercase, hyphens
title: Coverage meshes for parallel remapping
summary: >-                         # one or two sentences; shown in INDEX.md and used for retrieval
  Why each coupler task gathers extra source cells before intersecting, and how
  iMOAB_CoverageGraph and the intersection routines build and use that coverage set.
kind: concept                       # overview | concept | methodology | algorithm | walkthrough |
                                    # api | howto | data-format | comparison | pitfalls | glossary
level: intermediate                 # intro | intermediate | advanced
tags:                               # facets and values only from kb.yaml vocabulary
  component: [moab, imoab]
  topic: [online-remapping, intersection, parallel-communication]
  language: [cpp]
sources:                            # repo:path at the pinned rev (or URLs / doi:...)
  - moab:src/iMOAB.cpp
  - moab:src/moab/IntxMesh/IntxUtils.hpp
related: [imoab-intersection, imoab-comm-graph]
status: draft                       # draft -> checked (passes kb_check) -> reviewed (by a person)
# reviewed_by: Jane Expert          # required with status: reviewed
# reviewed_on: 2026-12-11
generated_by: claude (model, date)  # provenance of the text
---

# Coverage meshes for parallel remapping

**In one paragraph.** What problem this solves and the main idea, for someone who has
never seen the code.

## Where it lives

The files and entry points, as permalinks, with one line each on their role.

## How it works

The idea first (math or a diagram if it helps), then the code path. Quote the key
lines:

<!-- src: moab:src/iMOAB.cpp#L2400-L2412 -->
```cpp
ErrCode iMOAB_CoverageGraph( MPI_Comm* join, iMOAB_AppID pid_src, ...
...
```

Explain what the quoted lines do and why they matter. Mark anything not stated in
code or docs as "Inferred:".

## Key data structures and parameters

Tags, structs, options, units, ownership, who allocates and frees.

## Pitfalls

What goes wrong in practice and how it shows up (errors, wrong answers, slowness).

## Related

Links to the pages a reader should open next, with a phrase on why.

## Sources

- [src/iMOAB.cpp L2400-2470](https://github.com/org/repo/blob/<rev>/src/iMOAB.cpp#L2400-L2470): definition
- Author et al. (year), Title, Venue, doi:...: the algorithm
````

Notes

- Code blocks: `<!-- src: repo:path#La-Lb -->` (verified verbatim, elision lines allowed)
  or `<!-- illustrative -->` (your own sketch; say so in the text). `mermaid`, `math`,
  `text` and `output` blocks need no marker.
- Permalinks must use the pinned rev from kb.yaml (full or 7+ character prefix).
- Backticked identifiers matching kb.yaml `symbols.patterns` must exist in the repos;
  write an identifier exactly as in the code.
