---
id: a2o-map-setup
title: Setting up the atmosphere-to-ocean maps (prep_ocn_init walkthrough)
summary: >-
  The order of calls in prep_ocn_init that prepares the three atmosphere-to-ocean
  mappers (flux Fa2o, state Sa2o, vector Va2o) in the MOAB driver: the
  CPL_COMPUTE_MAPS_ONLINE switch, registering ATM_OCN_COU, ghost layers, intersection,
  second-hop graph, online bilinear and conservative weights or offline map files, the
  same-grid rearrange case, and how the mapper fields are filled.
kind: walkthrough
level: intermediate
tags:
  component: [e3sm-driver, imoab, cime-config]
  topic: [online-remapping, offline-maps, intersection, projection-weights, comm-graph, configuration]
  language: [fortran, xml]
sources:
  - e3sm:driver-moab/main/prep_ocn_mod.F90
  - e3sm:driver-moab/cime_config/config_component_e3sm.xml
  - e3sm:driver-moab/cime_config/namelist_definition_drv.xml
related: [overview, coverage-and-intersection, projection-weights, offline-maps, apply-weights-seq-map-map, pitfalls]
status: reviewed
reviewed_by: Vijay Mahadevan
reviewed_on: 2026-12-11
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Setting up the atmosphere-to-ocean maps (prep_ocn_init walkthrough)

**In one paragraph.** `prep_ocn_init` prepares everything the coupler needs to map into
the ocean. For the atmosphere it creates three *mappers*: `mapper_Fa2o` for fluxes
(conservative), `mapper_Sa2o` for states (bilinear), and `mapper_Va2o` for vectors such as
wind stress. All three share one intersection application, `ATM_OCN_COU`, and one
second-hop graph; they differ only in the weight identifier they name. Whether the weights
are computed now or read from files depends on a single case setting.

## The switch

<!-- src: e3sm:driver-moab/cime_config/config_component_e3sm.xml#L297-L305 -->
```xml
  <entry id="CPL_COMPUTE_MAPS_ONLINE">
    <type>logical</type>
    <valid_values>TRUE,FALSE</valid_values>
    <default_value>FALSE</default_value>
    <values match="last">
      <value/>
    </values>
    <group>run_coupling</group>
    <file>env_run.xml</file>
```

It feeds the namelist variable `cpl_compute_maps_online` in `seq_infodata_inparm`
([namelist_definition_drv.xml L1166-L1176](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/cime_config/namelist_definition_drv.xml#L1166-L1176)),
so a case turns it on with `./xmlchange CPL_COMPUTE_MAPS_ONLINE=TRUE`. In
`prep_ocn_init` it sets only the a2o choice; river-to-ocean is always read:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L294-L299 -->
```fortran
    compute_maps_online_a2o = cpl_compute_maps_online  ! read from disk or compute online
    compute_maps_online_r2o = .false.  ! *always* read from disk
    ! C_NULL_CHAR is added at each iMOAB C API call site; keep variables clean for diagnostics.
    wgtIdFa2o = 'flux_a2o'
    wgtIdSa2o = 'bilinear_a2o'
    wgtIdVa2o = 'vector_a2o'
```

## The sequence

All of this runs only where both coupler copies exist (`mbaxid >= 0` and `mboxid >= 0`),
i.e. on coupler processes.

| # | Step | Lines | Page |
| --- | --- | --- | --- |
| 1 | Register `ATM_OCN_COU` with id `100*atm+ocn` | [L426-L433](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L426-L433) | [apps and ids](imoab-apps-and-ids.md) |
| 2 | Fill `mapper_Fa2o`: src/tgt/intx apps, contexts, identifier | [L435-L442](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L435-L442) | |
| 3 | Online only: 1 source ghost layer, then intersection | [L460-L475](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L460-L475) | [coverage and intersection](coverage-and-intersection.md) |
| 4 | Online only: second-hop graph `COUPLE_ATM` to `ATM_OCN_COU` | [L480-L492](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L480-L492) | [comm graphs](comm-graphs.md) |
| 5a | Online: compute `bilinear_a2o` and `flux_a2o` | [L509-L561](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L509-L561) | [projection weights](projection-weights.md) |
| 5b | Offline: load the flux and state maps from `seq_maps.rc` | [L563-L576](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L563-L576) | [offline maps](offline-maps.md) |
| 6 | Same grid instead: graph `COUPLE_ATM` to `COUPLE_OCN`, rearrange only | [L578-L600](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L578-L600) | |
| 7 | Fill `mapper_Sa2o`, sharing Fa2o's intersection context | [L639-L645](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L639-L645) | |
| 8 | Offline only: load vector map, migrate map mesh, graph | [L653-L678](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L653-L678) | [offline maps](offline-maps.md) |
| 9 | Fill `mapper_Va2o`, then vector setup | [L682-L694](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L682-L694) | |

## What a mapper holds

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L435-L442 -->
```fortran
            mapper_Fa2o%src_mbid = mbaxid
            mapper_Fa2o%tgt_mbid = mboxid
            mapper_Fa2o%intx_mbid = mbintxao
            mapper_Fa2o%src_context = atm(1)%cplcompid
            mapper_Fa2o%weight_identifier = wgtIdFa2o
            mapper_Fa2o%mbname = 'mapper_Fa2o'
            ! now take care of the mapper
            mapper_Fa2o%intx_context = idintx
```

`seq_map_map` needs nothing else at run time: it sends from `src_mbid` along the graph
keyed by `intx_context`, receives into `intx_mbid` with `src_context`, and applies
`weight_identifier` ([applying weights](apply-weights-seq-map-map.md)).

## Which atmosphere grid the maps use

In both the online branch and the same-grid branch, the source type follows
`atm_pg_active`:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L480-L484 -->
```fortran
                  if ((atm_pg_active .and. .not. mb_scm_atm) .or. mb_dead_comps) then
                     type1 = 3; ! FV for ATM; CGLL does not work correctly in parallel at the moment
                  else
                     type1 = 1 ! This projection works (CGLL to FV), but reverse does not (FV - CGLL)
                  endif
```

With a pg2 atmosphere, everything is FV to FV. With a GLL atmosphere, the online map is
continuous GLL (order 4) to FV, and the comments note the reverse direction does not work.

## Vector map uses the flux map

With online maps, the vector mapper reuses the **flux** map:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L679-L681 -->
```fortran
            else ! if (.not. compute_maps_online_a2o)
               wgtIdVa2o = wgtIdFa2o ! use the same map as Sa2o
            end if
```

The trailing comment says "same map as Sa2o" and an earlier comment
([L630](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L630-L630))
says vectors use "the bilinear map option", but the assignment is to the flux (conservative)
identifier.

Expert review (Vijay Mahadevan, 2026-12-11): the assignment is right and the comments are
wrong. Vector maps should in general use flux maps, not scalar maps, because they have to be
conserved. See [pitfalls](pitfalls.md).

## Settings to change (expert review)

Two settings in this setup differ from what the review recommends; both appear in the
snippets above:

- `nghlay = 1` should be `2` for the bilinear map (robustness on degenerate partitions);
  see [coverage and intersection](coverage-and-intersection.md).
- `fNoBubble = 1` should be `0` for BfB online maps; see
  [projection weights](projection-weights.md).

## Related

- [Overview](overview.md), [pitfalls](pitfalls.md).
