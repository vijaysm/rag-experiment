---
id: comm-graphs
title: Communication graphs between iMOAB applications
summary: >-
  What iMOAB_ComputeCommGraph builds and how: a pair of ParCommGraph objects (one per
  direction) keyed by the other component's id, found by matching GLOBAL_ID or
  GLOBAL_DOFS values through a hashed rendezvous over the joint communicator; the mesh
  type codes 1 (spectral, GLOBAL_DOFS), 2 (point cloud, vertex GLOBAL_ID) and 3 (FV cells,
  element GLOBAL_ID); and the first and second hops used in the E3SM MOAB driver.
kind: concept
level: intermediate
tags:
  component: [imoab, e3sm-driver]
  topic: [comm-graph, field-transfer, coverage]
  language: [cpp, fortran]
sources:
  - moab:src/moab/iMOAB.h
  - moab:src/iMOAB.cpp
  - e3sm:driver-moab/main/cplcomp_exchange_mod.F90
  - e3sm:driver-moab/main/prep_ocn_mod.F90
related: [imoab-apps-and-ids, field-exchange, coverage-and-intersection, a2o-map-setup]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Communication graphs between iMOAB applications

**In one paragraph.** Moving a field between two copies of a mesh (say the atmosphere's
own copy and the coupler's copy) needs to know, for every cell, which process holds it on
each side. iMOAB stores this as a *communication graph*, a `ParCommGraph`. It is computed
once by matching global identifiers, not geometry: every cell or point carries a
`GLOBAL_ID` (or, for spectral elements, `GLOBAL_DOFS`), and two entities with the same
identifier are the same thing. After that, `iMOAB_SendElementTag` and
`iMOAB_ReceiveElementTag` can move any number of fields along the graph, which the driver
does every coupling step.

## The call and the type codes

<!-- src: moab:src/moab/iMOAB.h#L1039-L1047 -->
```cpp
ErrCode iMOAB_ComputeCommGraph( iMOAB_AppID pid1,
                                iMOAB_AppID pid2,
                                MPI_Comm* joint_communicator,
                                MPI_Group* group1,
                                MPI_Group* group2,
                                int* type1,
                                int* type2,
                                int* comp1,
                                int* comp2 );
```

`type1` and `type2` say what each side's identifiers are attached to. The implementation
reads them as follows:

<!-- src: moab:src/iMOAB.cpp#L3956-L3974 -->
```cpp
        if( *type1 == 1 )  // Spectral elements: get GLOBAL_DOFS from MBQUAD elements
        {
            assert( gdsTag );
            MB_CHK_ERR( context.MBI->get_entities_by_type( fset1, MBQUAD, ents_of_interest ) );
            valuesComp1.resize( ents_of_interest.size() * lenTagType1 );
            MB_CHK_ERR( context.MBI->tag_get_data( gdsTag, ents_of_interest, &valuesComp1[0] ) );
        }
        else if( *type1 == 2 )  // Vertex-based coupling: get GLOBAL_ID from MBVERTEX entities
        {
            MB_CHK_ERR( context.MBI->get_entities_by_type( fset1, MBVERTEX, ents_of_interest ) );
            valuesComp1.resize( ents_of_interest.size() );
            MB_CHK_ERR( context.MBI->tag_get_data( gidTag, ents_of_interest, &valuesComp1[0] ) );
        }
        else if( *type1 == 3 )  // Finite volume meshes: get GLOBAL_ID from 2D elements
        {
            MB_CHK_ERR( context.MBI->get_entities_by_dimension( fset1, 2, ents_of_interest ) );
            valuesComp1.resize( ents_of_interest.size() );
            MB_CHK_ERR( context.MBI->tag_get_data( gidTag, ents_of_interest, &valuesComp1[0] ) );
        }
```

| type | entities read | identifier |
| --- | --- | --- |
| 1 | quadrilaterals (spectral elements) | `GLOBAL_DOFS`, several per element |
| 2 | vertices (point cloud) | `GLOBAL_ID` |
| 3 | 2D cells (finite volume) | `GLOBAL_ID` |

Any other value fails. The same codes appear in `iMOAB_MigrateMapMesh` and
`iMOAB_LoadMapFile` ("(1) spectral with GLOBAL_DOFS, (2) Point Cloud (3) FV cell",
[iMOAB.h L1229-L1230](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1229-L1230)).

## How the match is found

1. **Two graphs, one per direction.** The call creates a `ParCommGraph` from side 1 to
   side 2, stored on application 1 under the key `comp2`, and the reverse one stored on
   application 2 under `comp1`
   ([iMOAB.cpp L3870-L3901](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L3870-L3901)).
   This is why the *other* side's id selects the graph later.
2. **Rendezvous by hashing.** Each process sends each identifier it owns to process
   `id % numProcs` of the joint communicator using MOAB's crystal router; identifiers
   from both sides meet there and are sorted, so matching pairs reveal which process on
   side 1 talks to which on side 2
   ([L3980-L4008](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L3980-L4008)).
3. **Coverage-aware.** If an application already holds a TempestRemap object (it is an
   intersection application), its *coverage* mesh is used instead of its own set
   ([L3946-L3953](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L3946-L3953)).
   That is how the "second hop" below lands on exactly the source cells the
   intersection needs.

## The graphs the driver builds

- **First hop, component to coupler.** After mesh migration, between the component's
  application and its coupler copy, over the joint communicator (component plus coupler
  processes). For the atmosphere, between the physics application (id + 200) and
  `COUPLE_ATM` ([mesh migration](mesh-migration.md)). The driver turns "does each side
  have cells?" into type codes with a small helper:

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L220-L237 -->
```fortran
  subroutine cplcomp_moab_resolve_comm_types(src_has_cells, tgt_has_cells, typeA, typeB)

      logical, intent(in) :: src_has_cells, tgt_has_cells
      integer, intent(out) :: typeA, typeB

      if (src_has_cells) then
         typeA = 3
      else
         typeA = 2
      endif

      if (tgt_has_cells) then
         typeB = 3
      else
         typeB = 2
      endif

  end subroutine cplcomp_moab_resolve_comm_types
```

- **Second hop, coupler copy to intersection application.** Entirely on coupler
  processes (both groups are `mpigrp_CPLID`), from `COUPLE_ATM` to the atmosphere-ocean
  intersection application, after the intersection exists:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L486-L488 -->
```fortran
                  type2 = 3;  ! FV mesh on coupler OCN
                  ierr = iMOAB_ComputeCommGraph( mbaxid, mbintxao, mpicom_CPLID, mpigrp_CPLID, mpigrp_CPLID, type1, type2, &
                                             atm(1)%cplcompid, idintx)
```

  Because `mbintxao` has a TempestRemap object by then, its side of the match is the
  coverage mesh, i.e. the atmosphere cells each coupler process needs for its share of
  the intersection.
- **Same-grid case.** When atmosphere and ocean share a grid, no intersection is made;
  the graph goes straight from `COUPLE_ATM` to `COUPLE_OCN` and mapping becomes a
  rearrangement ([L592-L594](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L592-L594)).

## Pitfalls

- Both sides must agree on identifiers: a GLL point cloud (type 2) matched against a pg2
  cell mesh (type 3) finds no pairs. The `atm_pg_active` reduction in
  [mesh migration](mesh-migration.md) exists to prevent exactly that mismatch.
- The iMOAB header for `iMOAB_ComputeScalarProjectionWeights` warns that a coverage
  graph built before a continuous-GLL weight computation can become stale and is rebuilt
  by that call when both sides live on the coupler
  ([iMOAB.h L1304-L1313](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1304-L1313)).

## Related

- [Field exchange](field-exchange.md): moving tags along these graphs.
- [Coverage and intersection](coverage-and-intersection.md): where the coverage mesh comes from.
