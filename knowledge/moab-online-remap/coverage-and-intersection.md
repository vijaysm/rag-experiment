---
id: coverage-and-intersection
title: Coverage mesh and mesh intersection on the sphere
summary: >-
  How iMOAB computes the source-target intersection (overlap) mesh in parallel on the
  coupler: each process first gathers a coverage mesh, the source cells that cover its
  share of the target, optionally with ghost layers; then the overlap polygons are
  computed locally with a kd-tree search and checked by comparing global areas. Includes
  iMOAB_SetMapGhostLayers, iMOAB_SetCoverageMethod and the radius rescaling.
kind: algorithm
level: advanced
tags:
  component: [imoab, tempestremap, e3sm-driver]
  topic: [coverage, intersection, online-remapping]
  language: [cpp, fortran]
sources:
  - moab:src/moab/iMOAB.h
  - moab:src/iMOAB.cpp
  - e3sm:driver-moab/main/prep_ocn_mod.F90
related: [comm-graphs, projection-weights, a2o-map-setup, pitfalls]
status: reviewed
reviewed_by: Vijay Mahadevan
reviewed_on: 2026-12-11
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Coverage mesh and mesh intersection on the sphere

**In one paragraph.** Conservative and many other remapping schemes need the
*intersection* (overlap) of the source and target meshes: the set of polygons formed by
cutting every target cell with every source cell it overlaps. On the coupler both meshes
are distributed, and a process's target cells generally overlap source cells held
elsewhere. iMOAB therefore works in two stages: first each process gathers a
**coverage mesh**, the source cells that cover its own target cells (plus optional ghost
layers), using MOAB's parallel communication; then it computes the overlap of its target
cells with that coverage mesh *locally*, with no further communication. The result lives
in the intersection application's mesh set and feeds the weight computation.

## Where it lives

- [iMOAB_ComputeMeshIntersectionOnSphere](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L6103-L6170)
  (header: "Not collective. Embarassingly parallel."
  [iMOAB.h L1176-L1193](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1176-L1193)).
- [iMOAB_ComputeCoverageMesh](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L5897-L6069),
  which builds a `moab::TempestRemapper` and its covering set.
- Driver call: [prep_ocn_mod.F90 L460-L475](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L460-L475).

## How it works

### 1. Optional settings, before the intersection

The driver asks for one ghost layer of source cells and none on the target:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L460-L471 -->
```fortran
               if (compute_maps_online_a2o) then
                  ! for bilinear maps, we need to have a layer of ghosts on source
                  nghlay = 1  ! number of ghost layers
                  nghlay_tgt = 0
                  ierr   = iMOAB_SetMapGhostLayers( mbintxao, nghlay, nghlay_tgt )
                  if (ierr .ne. 0) then
                     write(logunit,*) subname,' error in setting the number of ghost layers'
                     call shr_sys_abort(subname//' error in setting the number of ghost layers')
                  endif

                  ! first compute the overlap mesh between mbaxid (ATM) and mboxid (OCN) on coupler PEs
                  ierr =  iMOAB_ComputeMeshIntersectionOnSphere( mbaxid, mboxid, mbintxao )
```

The MOAB header explains what ghost layers are for and how many each method wants:

<!-- src: moab:src/moab/iMOAB.h#L1113-L1119 -->
```cpp
 * Call before iMOAB_ComputeMeshIntersectionOnSphere(), which builds the coverage mesh with this
 * many layers of source cells around each rank's share (none unless called). The conservative
 * FV and SE maps need none. The FV methods whose stencils read the coverage mesh (bilin,
 * intbilin, delaunay, invdist) may need a halo on more than one rank: when the coverage is cut
 * inside a stencil, iMOAB_ComputeScalarProjectionWeights() fails and names this call with the
 * halo mbtempest selects (2 layers for bilin and intbilin, 3 for delaunay and invdist). A value
 * of -2 gives every rank the whole source mesh.
```

`iMOAB_SetMapGhostLayers` only stores the two numbers on the application
([iMOAB.cpp L5877-L5886](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L5877-L5886)).
A second option, `iMOAB_SetCoverageMethod`, chooses how coverage membership is decided:
per-cube-panel 2D (gnomonic) boxes, the iMOAB default, or one 3D box per process
([iMOAB.h L1128-L1144](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1128-L1144)).

### 2. Coverage, if not already computed

`ComputeMeshIntersectionOnSphere` computes the coverage itself when no remapper exists yet:

<!-- src: moab:src/iMOAB.cpp#L6119-L6126 -->
```cpp
    TempestMapAppData& tdata = data_intx.tempestData;

    if( tdata.remapper == nullptr )
    {
        // user has not called the coverage mesh computation routine -- so explicitly call it now
        // this check supports the traditional workflow of directly computing mesh intersection
        // and letting this routine compute coverage mesh as needed
        MB_CHK_ERR( iMOAB_ComputeCoverageMesh( pid_src, pid_tgt, pid_intx ) );
```

Inside `ComputeCoverageMesh`:

- If the source and target spheres have different radii they are both rescaled to a
  common radius first
  ([L5949-L5955](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L5949-L5955)).
- A `TempestRemapper` is created over the intersection application's parallel context,
  with source, target and overlap mesh sets assigned
  ([L6030-L6041](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L6030-L6041)).
- The covering set is built; ghost layers force the 3D box method:

<!-- src: moab:src/iMOAB.cpp#L6043-L6060 -->
```cpp
    // First, compute the covering source set.
    // Caller's choice (iMOAB_SetCoverageMethod), except that ghost layers need the 3D path.
    bool gnomonic = tdata.use_gnomonic_coverage;
    if( tdata.num_src_ghost_layers >= 1 ) gnomonic = false;  // do not use gnomonic when we need ghost layers;
    {
        // Do not leave a half-built remapper behind on failure.  Callers such as
        // iMOAB_ComputeMeshIntersectionOnSphere() test `remapper == nullptr` to decide
        // whether coverage still needs computing; a non-null pointer whose coverage set
        // was never built makes them skip that step and carry on with empty meshes,
        // turning a clean error return into a downstream hang.
        ErrorCode rval = tdata.remapper->ConstructCoveringSet( epsrel, 1.0, 1.0, boxeps, false, gnomonic,
                                                               tdata.num_src_ghost_layers );
        if( MB_SUCCESS != rval )
        {
            delete tdata.remapper;
            tdata.remapper = nullptr;
            MB_CHK_SET_ERR( rval, "failed to compute covering set" );
        }
```

So the E3SM driver, which asks for one ghost layer, always uses the 3D-box coverage.

### 3. Local overlap computation

<!-- src: moab:src/iMOAB.cpp#L6136-L6138 -->
```cpp
    // Next, compute intersections with MOAB.
    // for bilinear, this is an overkill
    MB_CHK_ERR( tdata.remapper->ComputeOverlapMesh( use_kdtree_search, false ) );
```

Each process intersects its target cells with its coverage cells, using a kd-tree to find
candidate pairs. The comment notes that for bilinear maps a full overlap is more than is
needed; Inferred: the same intersection application also serves the conservative flux map,
so it is computed once for both.

### 4. Area check

With validation on (a constant `true` at the top of `ComputeMeshIntersectionOnSphere`), the global areas of source, target and overlap meshes are reduced to rank 0
and printed with relative errors
([L6140-L6167](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L6140-L6167)).
For two meshes covering the whole sphere, all three should agree closely; a large
relative error for the target against the overlap points to an ocean mesh area that the
atmosphere does not cover, or a radius mismatch. Inferred: for an ocean target that is
only part of the sphere, the overlap area should match the target's, not the source's.

## Key parameters

| Setting | Where | Value in the a2o path |
| --- | --- | --- |
| source ghost layers | `iMOAB_SetMapGhostLayers` | 1 (2 recommended for bilinear) |
| target ghost layers | same | 0 |
| coverage method | `iMOAB_SetCoverageMethod` | not called; 3D forced by ghosts |
| kd-tree search | `use_kdtree_search`, a constant in `ComputeMeshIntersectionOnSphere` | `true` ([L6105-L6108](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L6105-L6108)) |

## Pitfalls

- The header recommends **2** ghost layers for `bilin` (and `intbilin`), while the driver
  asks for **1** before computing a bilinear map. Per the header, a too-thin halo makes
  `iMOAB_ComputeScalarProjectionWeights` fail and say so rather than silently produce
  wrong weights. Expert review (Vijay Mahadevan): use **2** layers for bilinear maps for
  robustness; for non-degenerate partitions one layer should suffice in general. See
  [pitfalls](pitfalls.md).
- After an intersection exists, the second-hop communication graph must be built against
  the *coverage* mesh; [communication graphs](comm-graphs.md) explains how iMOAB does this
  automatically.

## Related

- [Projection weights](projection-weights.md): what is computed on this intersection.
- [a2o map setup](a2o-map-setup.md): the calls in order.
