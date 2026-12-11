# kb.yaml

```yaml
title: Online remapping in the E3SM MOAB coupler
intro: >-
  How E3SM's MOAB-based coupler moves meshes and fields between components and computes
  and applies remapping weights at run time. Start with the overview.
use: [reading, retrieval]          # add fine-tuning only after settling licences and terms
repos:                             # paths relative to this file, or absolute
  e3sm:
    path: ../../data/repos/E3SM
    url: https://github.com/E3SM-Project/E3SM
    rev: 5ac3d058fd9eb9f937ca707f3438dd6be7aaa77a
    license: BSD-3-Clause
  moab:
    path: ../../data/sources/moab
    url: https://github.com/sigma-toolkit/moab
    rev: 007ad16654c524f237ea1ab405414c875168ac1e
    license: LGPL-3.0
documents:                         # optional: papers and docs pages used, with licence
  - cite: Mahadevan et al. (2020), GMD 13, 2355-2377, doi:10.5194/gmd-13-2355-2020
    license: CC-BY-4.0
vocabulary:                        # facets -> allowed values; every page tag must be here
  component: [e3sm-driver, moab, imoab, tempestremap, mct]
  topic: [online-remapping, offline-maps, mesh-migration, comm-graph, intersection,
          projection-weights, apply-weights, coverage, partitioning, field-transfer]
  language: [fortran, cpp, c]
required_facets: [component, topic]
symbols:                           # backticked names matching these must exist in the repos
  patterns: ['iMOAB_\w+', 'seq_\w+', 'prep_\w+_\w+', 'cplcomp_\w+']
  repos: [e3sm, moab]              # where to look (default: all repos)
reading_order: [overview, glossary]  # optional: pin the first pages; the rest sort by level/kind
```

Pick the rev with `git rev-parse HEAD` in the checkout you read; for a branch-following
source, pin whatever you read and record the date.
