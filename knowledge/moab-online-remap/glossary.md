---
id: glossary
title: Glossary of MOAB coupler remapping terms
summary: >-
  Short definitions of the terms used across this knowledge base on E3SM's MOAB coupler:
  iMOAB application, pid, compid and cplcompid, context, ATM_PHYS_ID_OFFSET, coupler PEs,
  first and second hop, communication graph, mesh types 1/2/3, GLOBAL_ID and GLOBAL_DOFS,
  pg2, GLL, coverage mesh, ghost layers, intersection or overlap mesh, weight identifier,
  mapper, norm8wt, CAAS, ho_ map, seq_maps.rc, CPL_COMPUTE_MAPS_ONLINE.
kind: glossary
level: intro
tags:
  component: [e3sm-driver, imoab, tempestremap]
  topic: [online-remapping, app-registration, comm-graph, coverage, normalization]
sources:
  - e3sm:driver-moab/main/cplcomp_exchange_mod.F90
  - e3sm:driver-moab/main/prep_ocn_mod.F90
  - e3sm:driver-moab/main/seq_map_mod.F90
  - moab:src/moab/iMOAB.h
related: [overview]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Glossary of MOAB coupler remapping terms

**In one paragraph.** Definitions for quick lookup, grouped by area. Each points to
the page that explains the term in context.

## Applications and ids

- **iMOAB application.** A MOAB mesh set plus an MPI communicator, created by
  `iMOAB_RegisterApplication` and addressed through a handle. See
  [apps and ids](imoab-apps-and-ids.md).
- **pid / app handle.** The integer handle returned on registration (`mbaxid`,
  `mboxid`, `mbintxao`, ...). Negative on processes outside the application's
  communicator.
- **compid / cplcompid.** A component's id on its own processes, and the id of its copy
  on the coupler.
- **ATM_PHYS_ID_OFFSET.** 200, added to the atmosphere's component id for its physics
  application. See [field exchange](field-exchange.md).
- **Intersection id (`idintx`).** For a2o, `100*atm%cplcompid + ocn%cplcompid`.
- **Context.** The other side's id passed to send and receive calls; it selects a
  communication graph.

## Moving meshes and data

- **Coupler PEs.** The MPI processes of the coupler (`CPLID`); component PEs may or may not
  overlap them.
- **Mesh migration.** Sending a component mesh to the coupler with `iMOAB_SendMesh` /
  `iMOAB_ReceiveMesh`, repartitioned with Zoltan RCB. See [mesh migration](mesh-migration.md).
- **Communication graph (`ParCommGraph`).** Which process sends which cells or DoFs to
  which, found by matching global ids. See [comm graphs](comm-graphs.md).
- **First hop.** Component copy to coupler copy (and back).
- **Second hop.** Coupler copy of the source to the intersection application's coverage.
- **Mesh type 1 / 2 / 3.** Spectral elements with `GLOBAL_DOFS` / point cloud (vertices)
  with `GLOBAL_ID` / FV cells with `GLOBAL_ID`.
- **GLOBAL_ID, GLOBAL_DOFS.** MOAB tags carrying a global number per entity, or per GLL
  node of a spectral element (16 for np=4).
- **Tag.** A named array attached to mesh entities; fields travel as tags, several
  names joined with `:`.

## Grids

- **GLL.** Gauss-Lobatto-Legendre nodes of the spectral-element atmosphere dynamics;
  "cgll" is the continuous GLL discretization.
- **pg2.** The atmosphere's physics grid, 2x2 finite-volume cells per spectral element.
  When active (`atm_pg_active`), coupling is FV to FV.
- **Point cloud.** A mesh made of vertices only, used for the GLL physics columns and
  single-column runs.

## Remapping

- **Coverage mesh.** The source cells a coupler process needs to cover its own target
  cells. See [coverage and intersection](coverage-and-intersection.md).
- **Ghost layers.** Extra rings of source cells added to the coverage, needed by stencil
  methods such as `bilin`.
- **Intersection (overlap) mesh.** The polygons formed by cutting target cells by source
  cells.
- **Weight identifier.** The string under which a map is stored on an intersection
  application: `flux_a2o`, `bilinear_a2o`, `vector_a2o` for a2o.
- **Mapper (`seq_map`).** The driver's record of source, target, intersection apps,
  contexts and weight identifier. See [a2o map setup](a2o-map-setup.md).
- **Bilinear (`bilin`) map.** A non-conservative map for state fields.
- **Conservative map.** The default TempestRemap FV map, used for fluxes.
- **norm8wt.** A constant-one field mapped with the data so the result can be divided by
  the mapped row sum. See [applying weights](apply-weights-seq-map-map.md).
- **CAAS.** Clip-And-Assured-Sum, a nonlinear filter that keeps a high-order result
  within low-order bounds; `filter_type` 0 none, 1 global, 2 local, 3 patch.
- **`ho_` map.** The high-order map loaded from a `_nonlinear` key in `seq_maps.rc`.
  Dropping `ho_` names its low-order partner.
- **Offline map.** A precomputed SCRIP-format weight file named in `seq_maps.rc`. See
  [offline maps](offline-maps.md).
- **CPL_COMPUTE_MAPS_ONLINE.** The case setting (default FALSE) that makes the coupler
  compute a2o maps at initialization.
