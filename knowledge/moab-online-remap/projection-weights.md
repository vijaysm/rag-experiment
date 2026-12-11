---
id: projection-weights
title: Computing projection weights online (iMOAB_ComputeScalarProjectionWeights)
summary: >-
  The arguments of iMOAB_ComputeScalarProjectionWeights and how iMOAB turns them into
  TempestRemap options: discretization types fv, cgll, dgll and orders, fv_method such as
  bilin, monotonicity, fNoBubble, volumetric, inverse distance, conservation and
  validation flags, DoF tag names, the weight identifier; the values the E3SM driver
  passes for the bilinear scalar map and the conservative flux map from atmosphere to
  ocean; and the ghost-layer error message.
kind: api
level: advanced
tags:
  component: [imoab, tempestremap, e3sm-driver]
  topic: [projection-weights, online-remapping]
  language: [cpp, fortran]
sources:
  - moab:src/moab/iMOAB.h
  - moab:src/iMOAB.cpp
  - e3sm:driver-moab/main/prep_ocn_mod.F90
related: [coverage-and-intersection, a2o-map-setup, apply-weights-seq-map-map, pitfalls]
status: reviewed
reviewed_by: Vijay Mahadevan
reviewed_on: 2026-12-11
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Computing projection weights online (iMOAB_ComputeScalarProjectionWeights)

**In one paragraph.** Once an intersection application holds the overlap mesh, one call
computes a remapping matrix with TempestRemap and stores it on that application under a
string identifier. The call is a thin translation layer: it fills TempestRemap's
`GenerateOfflineMapAlgorithmOptions` from its arguments, generates the weights on each
process's share of the overlap mesh, and records a metadata string. Several maps can live
on one intersection application; the a2o setup stores a bilinear one (`bilinear_a2o`) for
state fields and a conservative one (`flux_a2o`) for fluxes.

## Signature

<!-- src: moab:src/moab/iMOAB.h#L1344-L1359 -->
```cpp
ErrCode iMOAB_ComputeScalarProjectionWeights(
    iMOAB_AppID pid_intersection,
    const iMOAB_String solution_weights_identifier, /* "scalar", "flux", "custom" */
    const iMOAB_String disc_method_source,
    int* disc_order_source,
    const iMOAB_String disc_method_target,
    int* disc_order_target,
    const iMOAB_String fv_method,
    int* fNoBubble,
    int* fMonotoneTypeID,
    int* fVolumetric,
    int* fInverseDistanceMap,
    int* fNoConservation,
    int* fValidate,
    const iMOAB_String source_solution_tag_dof_name,
    const iMOAB_String target_solution_tag_dof_name );
```

## Arguments, and what iMOAB does with them

| Argument | Meaning (header) | Translation in iMOAB.cpp |
| --- | --- | --- |
| `solution_weights_identifier` | key the map is stored under | new `TempestOnlineMap` in `tdata.weightMaps[id]` |
| `disc_method_source/target` | `"fv"`, `"cgll"`, `"dgll"` | input/output types for TempestRemap |
| `disc_order_source/target` | polynomial order (1 for FV, 4 for np=4 GLL) | `nPin`, `nPout` |
| `fv_method` | alternate algorithm, e.g. `"bilin"`, `"intbilin"`, `"delaunay"`; null = default | appended to `strMethod` |
| `fMonotoneTypeID` | 0 none, 1 mono | 0 off; 2 and 3 add `mono2;`/`mono3;`; other values set `fMonotone` |
| `fNoBubble` | 0 = bubble on (required for BfB online maps); see below | copied to `mapOptions.fNoBubble` |
| `fVolumetric`, `fInverseDistanceMap` | volumetric or inverse-distance map | add `volumetric;`/`invdist;` |
| `fNoConservation` | ignore conservation | `fNoConservation` |
| `fValidate` | check consistency and conservation after generation | runs `CheckMap`; costs collectives |
| `*_tag_dof_name` | DoF tags, `GLOBAL_ID` or `GLOBAL_DOFS` | source and target DoF numbering |

The translation, verbatim:

<!-- src: moab:src/iMOAB.cpp#L6344-L6381 -->
```cpp
    GenerateOfflineMapAlgorithmOptions mapOptions;
    mapOptions.nPin           = *disc_order_source;
    mapOptions.nPout          = *disc_order_target;
    mapOptions.fSourceConcave = false;
    mapOptions.fTargetConcave = false;

    mapOptions.strMethod = "";
    if( fv_method ) mapOptions.strMethod += std::string( fv_method ) + ";";
    if( fMonotoneTypeID )
    {
        switch( *fMonotoneTypeID )
        {
            case 0:
                mapOptions.fMonotone = false;
                break;
            case 3:
                mapOptions.strMethod += "mono3;";
                break;
            case 2:
                mapOptions.strMethod += "mono2;";
                break;
            default:
                mapOptions.fMonotone = true;
        }
    }
    else
        mapOptions.fMonotone = false;

    mapOptions.fNoBubble       = ( fNoBubble ? *fNoBubble : false );
    mapOptions.fNoConservation = ( fNoConservation ? *fNoConservation > 0 : false );
...
    const bool validate = ( fValidate && *fValidate );
    mapOptions.fNoCheck = true;
    if( fVolumetric && *fVolumetric ) mapOptions.strMethod += "volumetric;";
    if( fInverseDistanceMap && *fInverseDistanceMap ) mapOptions.strMethod += "invdist;";
```

## What the a2o setup passes

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L509-L527 -->
```fortran
               if (compute_maps_online_a2o) then
                  volumetric = 0 ! can be 1 only for FV->DGLL or FV->CGLL;
                  if ((atm_pg_active .and. .not. mb_scm_atm) .or. mb_dead_comps) then
                     dm1 = "fv"//C_NULL_CHAR
                     dofnameS="GLOBAL_ID"//C_NULL_CHAR
                     orderS = 1 !  fv-fv
                  else
                     dm1 = "cgll"//C_NULL_CHAR
                     dofnameS="GLOBAL_DOFS"//C_NULL_CHAR
                     orderS = 4 ! np !  it should be 4
                  endif
                  dm2 = "fv"//C_NULL_CHAR
                  dofnameT="GLOBAL_ID"//C_NULL_CHAR
                  orderT = 1  !  not much arguing
                  fNoBubble = 1
                  monotonicity = 0 !
                  noConserve = 0
                  validate = 0 ! less verbose
                  fInverseDistanceMap = 0
```

Then two maps on the same intersection application, differing only in identifier and
`fv_method`:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L535-L557 -->
```fortran
                  ierr = iMOAB_ComputeScalarProjectionWeights ( mbintxao, trim(wgtIdSa2o)//C_NULL_CHAR, &
                                                   trim(dm1), orderS, trim(dm2), orderT, 'bilin'//C_NULL_CHAR, &
                                                   fNoBubble, monotonicity, volumetric, fInverseDistanceMap, &
                                                   noConserve, validate, &
                                                   trim(dofnameS), trim(dofnameT) )
...
                  ierr = iMOAB_ComputeScalarProjectionWeights ( mbintxao, trim(wgtIdFa2o)//C_NULL_CHAR, &
                                                   trim(dm1), orderS, trim(dm2), orderT, C_NULL_CHAR, &
                                                   fNoBubble, monotonicity, volumetric, fInverseDistanceMap, &
                                                   noConserve, validate, &
                                                   trim(dofnameS), trim(dofnameT) )
```

- **Scalar (state) map** `bilinear_a2o`: `fv_method = 'bilin'`, not conservative.
- **Flux map** `flux_a2o`: `fv_method` is an empty C string, so TempestRemap's default
  conservative FV method is used. Inferred: an empty Fortran `C_NULL_CHAR` arrives as a
  non-null pointer to `""`, so `strMethod` becomes `";"`, which TempestRemap treats as
  no method option.
- **Source discretization** follows `atm_pg_active`: FV order 1 with `GLOBAL_ID` on the
  pg2 grid, else continuous GLL order 4 with `GLOBAL_DOFS`. The target is always FV.

## Bubble: the driver should turn it on

The header documents `fNoBubble` like this:

<!-- src: moab:src/moab/iMOAB.h#L1329-L1333 -->
```cpp
 * \param[in] fNoBubble           (int *)                   Set to 0 (bubble on; the value every MOAB driver uses) so the GLL nodal areas of a
 *                                                          spectral-element mesh sum to its face areas and an FV->SE or SE->SE map can be
 *                                                          consistent and conservative at once; 1 drops the bubble and leaves the map
 *                                                          conservative only to the quadrature error of the element areas. A null pointer
 *                                                          also means bubble on.
```

but every `prep_*_mod.F90` file at the pinned E3SM commit sets `fNoBubble = 1`
(for example the a2o block above).

Expert review (Vijay Mahadevan, 2026-12-11): the header is right. Online maps in E3SM must
pass `fNoBubble = 0` (bubble on), which is what makes the online map computation
bit-for-bit reproducible; never use `fNoBubble = 1` when BfB is to be preserved. The driver
value is the one to change. See [pitfalls](pitfalls.md).

## When the coverage is too thin

For the stencil methods, a failure on more than one process is turned into an
actionable message naming the ghost-layer call:

<!-- src: moab:src/iMOAB.cpp#L6408-L6422 -->
```cpp
    if( rval != moab::MB_SUCCESS && data_intx.pcomm && data_intx.pcomm->size() > 1 &&
        tdata.num_src_ghost_layers != moab::Intx2MeshOnSphere::FULL_COVERAGE )
    {
        int suggested          = 0;
        const std::string meth = ( fv_method ? std::string( fv_method ) : std::string() );
        if( fInverseDistanceMap && *fInverseDistanceMap ) suggested = 3;
        else if( meth == "bilin" || meth == "intbilin" ) suggested = 2;
        else if( meth == "delaunay" ) suggested = 3;
        if( suggested > tdata.num_src_ghost_layers )
            MB_SET_ERR( rval, "the '" << ( suggested == 3 && meth != "delaunay" ? "invdist" : meth )
                                      << "' map failed on " << data_intx.pcomm->size()
                                      << " ranks with a coverage of " << tdata.num_src_ghost_layers
                                      << " source ghost layers (mbtempest uses " << suggested
                                      << "); if the error above names the coverage, call iMOAB_SetMapGhostLayers(pid, "
                                      << suggested << ", 0) before iMOAB_ComputeMeshIntersectionOnSphere" );
```

So if the driver's one ghost layer ever proves too thin for `bilin`, the run aborts at
initialization with this message rather than producing a wrong map. Expert review
recommends 2 layers for bilinear maps to avoid this on degenerate partitions (see
[coverage and intersection](coverage-and-intersection.md)). (The comment just
above this code lists intbilin with 3 layers, while the code and the header use 2.)

## Pitfalls

- `fValidate = 1` runs global checks with collectives; the header says production runs
  should leave it off, and the driver does.
- The identifier is a plain string key: computing a second map with the same identifier
  replaces the first. Inferred from `tdata.weightMaps[...] = new ...`
  ([L6315](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L6315-L6315)).

## Related

- [Coverage and intersection](coverage-and-intersection.md): the required input.
- [Applying weights](apply-weights-seq-map-map.md): using the stored map.
- [Offline maps](offline-maps.md): the same identifiers filled from files instead.
