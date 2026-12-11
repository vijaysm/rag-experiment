---
id: pitfalls
title: Pitfalls and open questions in MOAB online remapping
summary: >-
  Things that go wrong or look inconsistent in the E3SM MOAB coupler's remapping path at
  the pinned commits: one ghost layer where MOAB documents two for bilinear maps; the
  fNoBubble value the driver uses versus the iMOAB documentation; the online vector map
  using the flux map despite comments saying bilinear; atm_pg_active propagation; GLL
  versus pg2 types; idmap aborts; division by tiny norm8wt; ids and contexts.
kind: pitfalls
level: advanced
tags:
  component: [e3sm-driver, imoab]
  topic: [online-remapping, projection-weights, coverage, normalization, comm-graph]
  language: [fortran, cpp]
sources:
  - e3sm:driver-moab/main/prep_ocn_mod.F90
  - e3sm:driver-moab/main/prep_lnd_mod.F90
  - e3sm:driver-moab/main/prep_atm_mod.F90
  - e3sm:driver-moab/main/prep_rof_mod.F90
  - e3sm:driver-moab/main/seq_map_mod.F90
  - e3sm:driver-moab/main/cplcomp_exchange_mod.F90
  - moab:src/moab/iMOAB.h
related: [coverage-and-intersection, projection-weights, a2o-map-setup, apply-weights-seq-map-map]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Pitfalls and open questions in MOAB online remapping

**In one paragraph.** This page collects the places where the code and its documentation
disagree, or where a setting is easy to get wrong. Items marked **Needs expert review**
are discrepancies found by reading the code. They may be intended, but someone who knows
the history should confirm before anyone relies on either side.

## Needs expert review

### 1. One ghost layer for a bilinear map

The a2o setup asks for one source ghost layer "for bilinear maps"
([prep_ocn_mod.F90 L461-L464](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L461-L464)),
while the MOAB header says mbtempest uses **2** for `bilin`
([iMOAB.h L1113-L1119](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1113-L1119)).
MOAB's own error path suggests 2 when a `bilin` map fails on more than one process
([iMOAB.cpp L6408-L6422](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L6408-L6422)).
Consequence: a hard failure at initialization at some process counts and meshes, not wrong
answers. Open question: whether E3SM production grids ever hit this.

### 2. fNoBubble = 1 everywhere, documented as 0

Every online weight computation in the driver passes `fNoBubble = 1`. Occurrences:

| File | Lines |
| --- | --- |
| `prep_ocn_mod.F90` | 523 |
| `prep_lnd_mod.F90` | 350, 546 |
| `prep_atm_mod.F90` | 342, 643, 879 |
| `prep_rof_mod.F90` | 421, 633 |

The iMOAB header describes 0 as "the value every MOAB driver uses"
([iMOAB.h L1329-L1333](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1329-L1333)),
and says 1 leaves FV-to-SE and SE-to-SE maps conservative only to quadrature error. For FV
to FV (pg2) maps the setting should not matter; for GLL sources it may. Either the header
or the driver is stale.

### 3. Online vector map is the flux map

With `CPL_COMPUTE_MAPS_ONLINE=TRUE`, `wgtIdVa2o = wgtIdFa2o`, so vectors are mapped
with the conservative flux weights, while the comments say "same map as Sa2o" and
"using the bilinear map option"
([a2o map setup](a2o-map-setup.md#vector-map-comments-and-code-disagree)). Offline, the
vector map is its own file (`atm2ocn_vmapname`).

## Easy to get wrong

- **pg2 versus GLL types.** Graph and map types must agree with the atmosphere grid in use:
  3 for pg2, 1 (or 2 for the point-cloud copy) for GLL. Disjoint coupler processes learn
  `atm_pg_active` only through the reduction in `cplcomp_moab_init_atm`
  ([L386-L394](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L386-L394)).
  Without it, graphs mismatch on ne4pg2-style layouts.
- **The GLL point-cloud copy cannot be remapped.** The receive comment says so
  ([L445-L447](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L445-L447)).
- **The atmosphere +200 offset.** Use `component_exch_moab` or
  `cplcomp_moab_atm_phys_cid`, never a hand-written id. See
  [field exchange](field-exchange.md).
- **Free sender buffers** after every send. `component_exch_moab` and `seq_map_map` do;
  new code paths must too.
- **`idmap` in `seq_maps.rc`** for a non-identical grid pair aborts in
  `moab_map_init_rcfile` ([offline maps](offline-maps.md)).
- **Tiny `norm8wt`.** The post-divide checks only for exact zero; a TODO asks for a
  threshold ([applying weights](apply-weights-seq-map-map.md)).
- **Validation is off.** `validate = 0` in the driver skips `CheckMap`. Turn it on when
  testing a new grid pair, and expect more collective operations.
- **Reading and computing on one intersection app.** `iMOAB_LoadMapFile` carries a FIXME
  about mixing a read map and a computed map on the same application
  ([offline maps](offline-maps.md)).

## Related

- [Projection weights](projection-weights.md), [coverage and intersection](coverage-and-intersection.md).
