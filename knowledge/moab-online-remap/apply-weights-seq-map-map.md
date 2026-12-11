---
id: apply-weights-seq-map-map
title: Applying weights at run time (seq_map_map with MOAB)
summary: >-
  What seq_map_map does every coupling step in the MOAB driver: the rearrange or copy
  path for same-grid pairs; for real maps, normalization with a norm8wt tag (and optional
  area or fraction weights), the second-hop send to the intersection application,
  iMOAB_ApplyScalarProjectionWeights with filter_type 0, or the dual-map CAAS path with a
  high-order ho_ map and a low-order map, and the post-divide by the mapped norm8wt.
kind: walkthrough
level: advanced
tags:
  component: [e3sm-driver, imoab]
  topic: [apply-weights, normalization, field-transfer, nonlinear-remap]
  language: [fortran, cpp]
sources:
  - e3sm:driver-moab/main/seq_map_mod.F90
  - moab:src/moab/iMOAB.h
related: [field-exchange, projection-weights, offline-maps, comm-graphs]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Applying weights at run time (seq_map_map with MOAB)

**In one paragraph.** `seq_map_map` is the routine every `prep_*` module calls to map a set
of fields with a given *mapper*. A mapper records the source, target and intersection
applications, the two contexts, and the weight identifier. If the grids are the same, the
fields are only redistributed. Otherwise the source fields, plus a constant-one field
called `norm8wt`, are sent along the second-hop graph to the intersection application,
multiplied by the weight matrix into the target application, and divided by the mapped
`norm8wt`. That last division turns a matrix whose rows do not sum to one (for example,
at coastlines where the ocean cell is only partly covered) into a proper weighted average.

## Where it lives

- [seq_map_map](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L297-L875)
  in `seq_map_mod.F90`; its header comment (L297-L330) lists the two strategies.
- MOAB: [iMOAB_ApplyScalarProjectionWeights](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1361-L1390).

## Options read at the top

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L389-L408 -->
```fortran
    use_nonlinear_map = .false.
    if (mapper%nl_available) then
       use_nonlinear_map = .true.
       if (present(omit_nonlinear)) then
          if (omit_nonlinear) use_nonlinear_map = .false.
       end if
    end if

    lnorm = .true.
    if (present(norm)) then
       lnorm = norm
    endif

    mbnorm = lnorm

    if (present(avwtsfld_s)) then
       mbpresent = .true.
    else
       mbpresent = .false.
    endif
```

- `mbnorm` (default true): normalize by the mapped `norm8wt`.
- `mbpresent`: a source weight field (`avwtsfld_s`, typically a fraction) multiplies the
  fields before mapping.
- `use_nonlinear_map`: a `_nonlinear` map was loaded for this mapper
  ([offline maps](offline-maps.md)) and the caller did not opt out.

When normalizing a real map, `norm8wt` is appended to the field list
([L485-L487](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L485-L487)).

## Path 1: same grid, rearrange or copy

For `copy_only` or `rearrange_only` mappers the fields go straight from the source
application to the target application with `iMOAB_SendElementTag`,
`iMOAB_ReceiveElementTag` and `iMOAB_FreeSenderBuffers` along the graph built in the
same-grid branch of setup
([L507-L569](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L507-L569)).
A single-column special case copies tag arrays locally when the cell counts match.

## Path 2: a real map

### a. Pre-normalization on the source

`norm8wt` is set to 1 on every owned source cell:

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L606-L610 -->
```fortran
             allocate(wghts(lsize_src))
             wghts = 1.0_r8
             tagname = "norm8wt"
             !*** MOAB: iMOAB_SetDoubleTagStorage - Set tag values on mesh elements
             ierr = iMOAB_SetDoubleTagStorage (mapper%src_mbid, trim(tagname)//C_NULL_CHAR, lsize_src , mapper%tag_entity_type, wghts)
```

If a weight field is given, every field in the list, `norm8wt` included, is multiplied by
it, after saving the originals in `targtags_ini`
([L625-L672](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L625-L672)).
So `norm8wt` then carries the weight itself.

### b. Second hop to the intersection application

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L676-L679 -->
```fortran
          !*** MOAB: Send source data to intersection/coverage mesh
          !*** For full mapping, data goes to the intersection app (intx_context)
          !*** where projection weights will be applied.
          ierr = iMOAB_SendElementTag( mapper%src_mbid, trim(fldlist_moab)//C_NULL_CHAR, mapper%mpicom, mapper%intx_context )
```

The receive is on the intersection application, naming the source context:

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L698-L698 -->
```fortran
          ierr = iMOAB_ReceiveElementTag( mapper%intx_mbid, trim(fldlist_moab)//C_NULL_CHAR, mapper%mpicom, mapper%src_context )
```

Because the graph was built against the coverage mesh, the values land on the source
cells each process needs ([communication graphs](comm-graphs.md)).

### c. Apply the weights

The ordinary case is one call, with no filter:

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L731-L734 -->
```fortran
          if(.not.use_nonlinear_map) then
             filter_type = 0 ! CAAS_NONE: plain low-order projection
             ierr = iMOAB_ApplyScalarProjectionWeights ( mapper%intx_mbid, filter_type, trim(mapper%weight_identifier)//C_NULL_CHAR, &
               trim(fldlist_moab)//C_NULL_CHAR, trim(fldlist_moab)//C_NULL_CHAR)
```

The result is written into the same tag names on the target application. The header
describes this as the matrix-vector product Y = P X
([iMOAB.h L1361-L1364](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1361-L1364)).

With a nonlinear map the fields are split into two lists
([L739-L787](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L739-L787)):

- fields not in `nlmaps_exclude_fields` are mapped with the high-order `ho_` map and
  `filter_type = 2` (CAAS local). The low-order map, found by dropping `ho_`, supplies
  per-row bounds (Clip-And-Assured-Sum).
- excluded fields and `norm8wt` use the low-order map with `filter_type = 0`.

The code comment explains why this matches the MCT driver's `seq_nlmap_avNormArr`, and
that skipping the filter produces out-of-bounds values that crash icepack.

### d. Post-normalization on the target

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L825-L838 -->
```fortran
             !*** MOAB: Divide mapped fields by mapped normalization weight
             !*** For each target cell:
             !***   factor = 1/norm8wt if norm8wt != 0, else factor = norm8wt
             !***   final_value = mapped_value * factor
             !*** This gives the properly normalized field values.
             ! TODO:  add some check for wghts < puny
             do j = 1, lsize_tgt
                factor = wghts(j)
                if (wghts(j) .ne. 0) factor = 1.0_r8/wghts(j) ! should we compare to a small value instead ?
                targtags(j,:)= targtags(j,:)*factor
             enddo

             !*** MOAB: Store normalized field values back to target mesh
             ierr = iMOAB_SetDoubleTagStorage (mapper%tgt_mbid, trim(fldlist_moab)//C_NULL_CHAR, arrsize_tgt , mapper%tag_entity_type, targtags)
```

Finally, if the source fields were pre-multiplied, their original values are restored on
the source application
([L845-L862](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L845-L862)).

## Worked example (illustrative)

<!-- illustrative -->
```text
Two atmosphere cells A1, A2 overlap ocean cell O. Weights: w1 = 0.3, w2 = 0.5 (row sum 0.8,
because 20% of O is not covered by the atmosphere's active area or fraction).
Field values: x1 = 10, x2 = 20.  norm8wt = 1 on both.
Mapped field:   0.3*10 + 0.5*20 = 13
Mapped norm8wt: 0.3*1  + 0.5*1  = 0.8
Normalized:     13 / 0.8 = 16.25   (a weighted average of 10 and 20, as wanted)
```

## Pitfalls

- A target cell with mapped `norm8wt` exactly 0 keeps its mapped value (multiplied by 0),
  while a tiny nonzero value is divided by; the code's own TODO asks for a `puny`
  threshold.
- Normalization applies only to real maps; for copy or rearrange the code avoids adding
  `norm8wt` because it is initialized only on the projection path (comment at
  [L483-L484](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L483-L484)).

## Related

- [Field exchange](field-exchange.md): the first hop that brings fields to the coupler.
- [Offline maps](offline-maps.md): where `ho_` maps come from.
