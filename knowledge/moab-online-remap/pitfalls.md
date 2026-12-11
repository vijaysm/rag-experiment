---
id: pitfalls
title: Pitfalls in MOAB online remapping, with expert resolutions
summary: >-
  Things that go wrong or look inconsistent in the E3SM MOAB coupler's remapping path at
  the pinned commits, with expert resolutions: use 2 ghost layers for bilinear maps (1
  usually suffices on non-degenerate partitions); online maps must use fNoBubble = 0 for
  bit-for-bit reproducibility, not the driver's 1; vector maps correctly use the
  conservative flux map, the comments saying bilinear are wrong. Also atm_pg_active
  propagation, GLL versus pg2 types, idmap aborts, division by tiny norm8wt, ids and
  contexts.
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
status: reviewed
reviewed_by: Vijay Mahadevan
reviewed_on: 2026-12-11
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Pitfalls in MOAB online remapping, with expert resolutions

**In one paragraph.** This page collects the places where the code and its documentation
disagree, or where a setting is easy to get wrong. The three discrepancies below were found
by reading the code and then settled by expert review (Vijay Mahadevan, 2026-12-11); each
ends with the resolution and the change it implies in `driver-moab`. They describe the code
at the pinned commit, not a fixed version.

## Resolved by expert review

### 1. One ghost layer for a bilinear map

The a2o setup asks for one source ghost layer "for bilinear maps"
([prep_ocn_mod.F90 L461-L464](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L461-L464)),
while the MOAB header says mbtempest uses **2** for `bilin`
([iMOAB.h L1113-L1119](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1113-L1119)).
MOAB's own error path suggests 2 when a `bilin` map fails on more than one process
([iMOAB.cpp L6408-L6422](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L6408-L6422)).
Consequence: a hard failure at initialization at some process counts and meshes, not wrong
answers.

**Resolution (expert review).** Use **2** source ghost layers for bilinear maps, for
robustness. For non-degenerate partitions one layer should suffice in general, which is why
the current setting usually works; two layers also cover degenerate partitions (for example
very small or thin per-process patches at high process counts). Implied change: `nghlay = 2`
before `iMOAB_SetMapGhostLayers` in the online a2o setup (and in any other online `bilin`
setup).

### 2. fNoBubble = 1 everywhere; it must be 0

Every online weight computation in the driver passes `fNoBubble = 1`. Occurrences:

| File | Lines |
| --- | --- |
| `prep_ocn_mod.F90` | 523 |
| `prep_lnd_mod.F90` | 350, 546 |
| `prep_atm_mod.F90` | 342, 643, 879 |
| `prep_rof_mod.F90` | 421, 633 |

The iMOAB header describes 0 as "the value every MOAB driver uses"
([iMOAB.h L1329-L1333](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1329-L1333)),
and says 1 leaves FV-to-SE and SE-to-SE maps conservative only to quadrature error.

**Resolution (expert review).** The driver is wrong, the header is right: online maps must
use `fNoBubble = 0` (bubble on). This is what enables bit-for-bit (BfB) reproducible online
map computation in E3SM. Never use `fNoBubble = 1` (bubble off) when BfB is to be
preserved. Implied change: `fNoBubble = 0` at all eight lines above.

### 3. Online vector map is the flux map, as it should be

With `CPL_COMPUTE_MAPS_ONLINE=TRUE`, `wgtIdVa2o = wgtIdFa2o`, so vectors are mapped
with the conservative flux weights, while the comments say "same map as Sa2o" and
"using the bilinear map option"
([a2o map setup](a2o-map-setup.md#vector-map-uses-the-flux-map)). Offline, the
vector map is its own file (`atm2ocn_vmapname`).

**Resolution (expert review).** The code is right and the comments are wrong: vector maps
should in general use the flux (conservative) map, not the scalar (bilinear) map, because
vector quantities such as wind stress are fluxes that have to be conserved. Implied change:
correct the two comments (`prep_ocn_mod.F90` L630 and L680); keep the assignment.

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
