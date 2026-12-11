---
id: imoab-apps-and-ids
title: iMOAB applications, component ids and contexts
summary: >-
  How the MOAB coupler names every mesh it holds: iMOAB_RegisterApplication creates an
  application (a mesh set plus communicator) with a unique external id; the ids used for
  component meshes, coupler copies, the atmosphere physics offset of 200 and intersection
  applications such as 100*atm+ocn, and why these ids later serve as communication
  contexts.
kind: concept
level: intro
tags:
  component: [imoab, e3sm-driver]
  topic: [app-registration, comm-graph]
  language: [cpp, fortran]
sources:
  - moab:src/moab/iMOAB.h
  - e3sm:driver-moab/main/cplcomp_moab_helpers_mod.F90
  - e3sm:driver-moab/main/cplcomp_exchange_mod.F90
  - e3sm:driver-moab/main/prep_ocn_mod.F90
related: [mesh-migration, comm-graphs, field-exchange]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# iMOAB applications, component ids and contexts

**In one paragraph.** iMOAB does not pass mesh objects around; it hands out
*applications*. Registering an application creates a MOAB mesh set tied to an MPI
communicator and an integer the caller chooses (the *external component id*). Every later
call names the application through the returned `pid`. The coupler registers one
application per mesh copy it needs: the component's own mesh, the coupler's copy of it,
and one per source-target pair for intersection and weights. The external ids matter
twice: they must be unique, and they become the *context* that identifies a communication
graph when fields are sent.

## The call

<!-- src: moab:src/moab/iMOAB.h#L188-L193 -->
```cpp
ErrCode iMOAB_RegisterApplication( const iMOAB_String app_name,
#ifdef MOAB_HAVE_MPI
                                   MPI_Comm* comm,
#endif
                                   int* compid,
                                   iMOAB_AppID pid );
```

The header describes `compid` as "the unique external component identifier" and `pid` as
the returned application handle; the call is collective over `comm`
([iMOAB.h L172-L187](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L172-L187)).
The driver wraps it in `moab_register_app`
([cplcomp_moab_helpers_mod.F90 L20-L35](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_moab_helpers_mod.F90#L20-L35)),
which aborts the run on a nonzero error code.

## Which ids the driver uses

- **Component side:** `comp%compid`, the component's id. **Coupler side:**
  `comp%cplcompid`, the id of the coupler copy of that component.
  `cplcomp_moab_Init` reads both and passes them on as `id_old` and `id_join`
  ([L1269-L1270](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L1269-L1270)).
- **Coupler copy of the atmosphere:** registered as `COUPLE_ATM` with `id_join`
  ([L432-L434](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L432-L434)),
  handle `mbaxid`.
- **Atmosphere physics offset:** the atmosphere sends from its physics grid, whose
  application id is the component id plus 200:

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L202-L208 -->
```fortran
  integer function cplcomp_moab_atm_phys_cid(id_old)

      integer, intent(in) :: id_old

      cplcomp_moab_atm_phys_cid = ATM_PHYS_ID_OFFSET + id_old

  end function cplcomp_moab_atm_phys_cid
```

  `ATM_PHYS_ID_OFFSET` is the parameter 200
  ([L85](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L85-L85)),
  and `component_exch_moab` adds it on the atmosphere side of every field exchange
  (see [field exchange](field-exchange.md)).
- **Intersection application for atmosphere-to-ocean:** registered on the coupler as
  `ATM_OCN_COU` with an id built from both coupler ids:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L426-L429 -->
```fortran
            appname = "ATM_OCN_COU"
            ! idintx is a unique number of MOAB app that takes care of intx between ocn and atm mesh
            idintx = 100*atm(1)%cplcompid + ocn(1)%cplcompid ! something different, to differentiate it
            ierr = iMOAB_RegisterApplication(trim(appname)//C_NULL_CHAR, mpicom_CPLID, idintx, mbintxao)
```

  Its communicator is the coupler's (`mpicom_CPLID`), so the intersection and the weights
  live only on coupler processes. Inferred: the `100*a+b` form keeps intersection ids
  distinct from component ids as long as component ids stay below 100.

## Ids as contexts

The same integers come back as the `context_id` of `iMOAB_SendElementTag` and
`iMOAB_ReceiveElementTag`. The header defines it as "the identifier for the other
participating component in the intersection context (typically target)"
([iMOAB.h L985-L998](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L985-L998)).
A sender names the receiver's id and a receiver names the sender's id; that pair selects
the communication graph built earlier. So a mapper stores `src_context` and
`intx_context` alongside the application handles
([prep_ocn_mod.F90 L435-L442](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L435-L442)).

## Pitfalls

- An application handle `pid` is valid only on the processes of its communicator; the
  driver tests `mbaxid >= 0` (or similar) before calls that need it.
- Reusing an id for two applications would make two graphs share a context. Inferred:
  this is why the intersection ids are composed rather than chosen freely.

## Related

- [Mesh migration](mesh-migration.md): where `COUPLE_ATM` is filled.
- [Communication graphs](comm-graphs.md): what the contexts select.
