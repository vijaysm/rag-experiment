---
id: field-exchange
title: Moving fields between component and coupler (component_exch_moab)
summary: >-
  How the MOAB driver moves field values each coupling step between a component's mesh
  and its coupler copy (the first hop): component_exch_moab picks source and target ids
  from the direction c2x or x2c, adds the atmosphere physics offset, and calls
  iMOAB_SendElementTag, iMOAB_ReceiveElementTag and iMOAB_FreeSenderBuffers with
  colon-separated field lists.
kind: walkthrough
level: intermediate
tags:
  component: [e3sm-driver, imoab]
  topic: [field-transfer, comm-graph]
  language: [fortran]
sources:
  - e3sm:driver-moab/main/cplcomp_exchange_mod.F90
  - e3sm:driver-moab/main/cime_comp_mod.F90
  - moab:src/moab/iMOAB.h
related: [comm-graphs, imoab-apps-and-ids, apply-weights-seq-map-map]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Moving fields between component and coupler (component_exch_moab)

**In one paragraph.** Once the communication graph between a component's mesh and the
coupler's copy exists, fields travel as MOAB *tags* (named arrays attached to cells or
points). `component_exch_moab` is the one routine that does this for every component, in
both directions: `c2x` sends component output to the coupler, `x2c` sends the coupler's
merged inputs back. It is the first hop of a two-hop pattern; the second hop, from the
coupler copy to an intersection application, happens inside `seq_map_map`
([applying weights](apply-weights-seq-map-map.md)).

## A call site

The atmosphere's outputs move to the coupler during the run loop like this:

<!-- src: e3sm:driver-moab/main/cime_comp_mod.F90#L4225-L4229 -->
```fortran
    if (iamin_CPLALLATMID) then
       ! will migrate the tag from component pes to coupler pes, on atm mesh
       call component_exch_moab(atm(1), mphaid, mbaxid, 'c2x', seq_flds_a2x_fields, &
            infodata=infodata, infodata_string='atm2cpl_run', &
            mpicom_barrier=mpicom_CPLALLATMID, run_barriers=run_barriers, &
```

`seq_flds_a2x_fields` is the colon-separated list of atmosphere export fields; iMOAB
takes several tag names in one string "separated by ':'"
([iMOAB.h L991-L992](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L991-L992)).

## Which graph: ids by direction

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L1449-L1471 -->
```fortran
       if (direction .eq. 'c2x') then
          source_id = comp%compid
          target_id = comp%cplcompid
       else if (direction .eq. 'x2c') then
          source_id = comp%cplcompid
          target_id = comp%compid
       else
          call shr_sys_abort(subname//' invalid direction in component_exch_moab: '// &
     &                         trim(direction))
       endif

       !---------------------------------------------------------------------------
       ! Special handling for atmosphere: add 200 to component-side ID
       ! This offset accounts for the point cloud representation used in
       ! atmosphere physics (vs spectral dynamics). The +200 convention matches
       ! the ATM_PHYS_CID offset used elsewhere in the coupler code.
       !---------------------------------------------------------------------------
       if (comp%oneletterid == 'a' .and. direction .eq. 'c2x' ) then
          source_id = source_id + ATM_PHYS_ID_OFFSET
       endif
       if (comp%oneletterid == 'a' .and. direction .eq. 'x2c' ) then
          target_id = target_id + ATM_PHYS_ID_OFFSET
       endif
```

The atmosphere's component-side id gets the physics offset because its graph was built
from the physics application (see [mesh migration](mesh-migration.md)).

## Send, receive, free

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L1477-L1503 -->
```fortran
       if (mbAPPid1 .ge. 0) then !  we are on the sending pes
           ierr = iMOAB_SendElementTag(mbAPPid1, trim(tagName)//C_NULL_CHAR, mpicom_join, target_id)
          if (ierr .ne. 0) then
             call shr_sys_abort(subname//' cannot send element tag: '//trim(tagName))
          endif
       endif
...
       if ( mbAPPid2 .ge. 0 ) then !  we are on receiving end
           ierr = iMOAB_ReceiveElementTag(mbAPPid2, trim(tagName)//C_NULL_CHAR, mpicom_join, source_id)
          if (ierr .ne. 0) then
             call shr_sys_abort(subname//' cannot receive element tag: '//trim(tagName))
          endif
       endif
...
       if (mbAPPid1 .ge. 0) then
          ierr = iMOAB_FreeSenderBuffers(mbAPPid1, target_id)
          if (ierr .ne. 0) then
             call shr_sys_abort(subname//' cannot free sender buffers')
```

- The sender names the **receiver's** id and the receiver names the **sender's** id:
  each selects the graph stored under the other side's id
  ([communication graphs](comm-graphs.md)).
- A process takes part only where its application handle is valid (`>= 0`), so on
  overlapping component and coupler processes both branches run.
- The header calls the send "nonblocking sends" and the receive "blocking receives"
  ([iMOAB.h L988](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L988-L988),
  [L1007](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1007-L1007)),
  which is why the sender frees its buffers only after the receive.

## Pitfalls

- Tags must exist on the receiving application before the receive; the driver defines
  them at initialization (for `COUPLE_ATM`, the a2x, x2a and domain fields plus
  `norm8wt`, see [mesh migration](mesh-migration.md)).
- Inferred: forgetting the +200 offset for a new atmosphere call path would select no
  graph or the wrong one; keep using `component_exch_moab` rather than calling iMOAB
  directly.

## Related

- [Applying weights](apply-weights-seq-map-map.md): the second hop and the projection.
