---
id: overview
title: Online remapping in the E3SM MOAB coupler, the big picture
summary: >-
  What the MOAB-based E3SM coupler (driver-moab) does to move a field from the atmosphere
  grid to the ocean grid: mesh migration to coupler processes, communication graphs,
  coverage and intersection meshes, projection weights computed online or read from map
  files, and weight application, with the files and iMOAB calls for each step.
kind: overview
level: intro
tags:
  component: [e3sm-driver, imoab, tempestremap]
  topic: [online-remapping, offline-maps, mesh-migration, comm-graph, intersection, apply-weights]
  language: [fortran]
sources:
  - e3sm:driver-moab/main/cplcomp_exchange_mod.F90
  - e3sm:driver-moab/main/prep_ocn_mod.F90
  - e3sm:driver-moab/main/seq_map_mod.F90
  - moab:src/moab/iMOAB.h
related: [glossary, imoab-apps-and-ids, mesh-migration, a2o-map-setup, apply-weights-seq-map-map]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Online remapping in the E3SM MOAB coupler, the big picture

**In one paragraph.** E3SM components (atmosphere, ocean, land, sea ice, river, land ice)
run on their own grids and often on their own MPI processes. The coupler must turn, for
example, the atmosphere's surface fields into fields on the ocean grid every coupling step.
In `driver-moab`, the coupler does this with MOAB through its C interface **iMOAB**: each
component's mesh is copied (*migrated*) to the coupler processes once at start-up, a
*communication graph* records which process owns which cells, an *intersection mesh*
between source and target grids is built, *projection weights* (a sparse matrix) are either
computed on the fly with TempestRemap or read from an offline map file, and at run time
each field is sent to the intersection application, multiplied by the weights, and
normalized. This page names each step and where it lives; the linked pages open each one.

## The steps, for the atmosphere-to-ocean path

```mermaid
flowchart LR
  A[ATM component PEs<br/>physics point cloud or pg2 mesh] -- iMOAB_SendMesh / ReceiveMesh --> B[COUPLE_ATM app<br/>on coupler PEs]
  O[OCN component PEs] -- iMOAB_SendMesh / ReceiveMesh --> C[COUPLE_OCN app]
  B -- coverage + intersection --> X[ATM_OCN_COU app<br/>intersection + weights]
  C --> X
  X -- ApplyScalarProjectionWeights --> C
```

1. **Register an iMOAB application per mesh** with a unique integer id
   ([iMOAB apps and ids](imoab-apps-and-ids.md)).
2. **Migrate component meshes to the coupler** with `iMOAB_SendMesh` on the component
   processes and `iMOAB_ReceiveMesh` on the coupler processes, repartitioned with Zoltan
   RCB ([mesh migration](mesh-migration.md)).
3. **Build communication graphs** between the component's copy and the coupler's copy, so
   fields can move later without moving the mesh again
   ([communication graphs](comm-graphs.md), [field exchange](field-exchange.md)).
4. **Compute the coverage and intersection mesh** of source and target on the coupler
   ([coverage and intersection](coverage-and-intersection.md)).
5. **Get the weights**: computed online by `iMOAB_ComputeScalarProjectionWeights`
   ([projection weights](projection-weights.md)) when `CPL_COMPUTE_MAPS_ONLINE` is true,
   otherwise read from the map files named in `seq_maps.rc`
   ([offline maps](offline-maps.md)). [The a2o setup walkthrough](a2o-map-setup.md) shows
   both branches in `prep_ocn_init`.
6. **Apply the weights every coupling step** in `seq_map_map`
   ([applying weights](apply-weights-seq-map-map.md)).

## Where it lives

- [cplcomp_exchange_mod.F90](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L1236-L1323):
  `cplcomp_moab_Init` dispatches per component (atmosphere, ocean, land, ice, river,
  land ice) to the mesh migration routines.
- [prep_ocn_mod.F90](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L200-L1017):
  `prep_ocn_init` sets up the maps into the ocean (from atmosphere, ice, river).
  The other `prep_*_mod.F90` files do the same for their target component.
- [seq_map_mod.F90](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L332-L875):
  `seq_map_map` applies a mapper at run time; `moab_map_init_rcfile` loads offline maps.
- [iMOAB.h](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1039-L1049)
  and `iMOAB.cpp` in MOAB: the functions the driver calls.

## Online or offline is one switch

The coupler computes atmosphere-to-ocean maps online only when the case sets
`CPL_COMPUTE_MAPS_ONLINE=TRUE` (default `FALSE`), read into `compute_maps_online_a2o`;
river-to-ocean maps are always read from disk:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L294-L295 -->
```fortran
    compute_maps_online_a2o = cpl_compute_maps_online  ! read from disk or compute online
    compute_maps_online_r2o = .false.  ! *always* read from disk
```

Either way, the run-time path (step 6) is the same: weights stored on the intersection
application under an identifier such as `bilinear_a2o` or `flux_a2o`.

## Related

- [Glossary](glossary.md): app ids, contexts, coverage, DoF tags, pg2, CAAS.
- [Pitfalls](pitfalls.md): what goes wrong, where the code and documentation disagree, and
  the expert resolutions (2 ghost layers for bilinear, `fNoBubble = 0`, flux maps for vectors).
