---
id: mesh-migration
title: Migrating component meshes to the coupler (atmosphere walkthrough)
summary: >-
  How cplcomp_moab_init_atm copies the atmosphere mesh from atmosphere processes to
  coupler processes: which mesh is sent (pg2 physics grid or GLL point cloud),
  iMOAB_SendMesh with Zoltan RCB repartitioning, iMOAB_ReceiveMesh into COUPLE_ATM, the
  data-atmosphere and single-column alternatives, buffer release, and the component-to-coupler
  communication graph built afterwards.
kind: walkthrough
level: intermediate
tags:
  component: [e3sm-driver, imoab]
  topic: [mesh-migration, comm-graph, app-registration]
  language: [fortran, cpp]
sources:
  - e3sm:driver-moab/main/cplcomp_exchange_mod.F90
  - e3sm:driver-moab/main/cplcomp_moab_helpers_mod.F90
  - moab:src/moab/iMOAB.h
related: [imoab-apps-and-ids, comm-graphs, field-exchange]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Migrating component meshes to the coupler (atmosphere walkthrough)

**In one paragraph.** The coupler runs on its own set of MPI processes. Before it can
intersect grids or apply weights, it needs each component's mesh on those processes, in a
partition that suits the coupler rather than the component. At initialization,
`cplcomp_moab_Init` calls one routine per component; for the atmosphere,
`cplcomp_moab_init_atm` sends the mesh from the atmosphere processes with
`iMOAB_SendMesh`, receives it on the coupler processes into a new application with
`iMOAB_ReceiveMesh`, and then builds the communication graph that later carries fields
between the two copies. The other components follow the same pattern in their own
`cplcomp_moab_init_*` routines.

## Where it lives

- [cplcomp_moab_Init](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L1236-L1323):
  dispatcher, one branch per component letter (`a`, `o`, `l`, `i`, `r`, `g`).
- [cplcomp_moab_init_atm](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L359-L522):
  the atmosphere case walked through below.
- [moab_send_mesh / moab_receive_mesh](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_moab_helpers_mod.F90#L99-L132):
  thin wrappers that abort on error.

## Step 1: choose the partitioner

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L1272-L1272 -->
```fortran
      partMethod = 2 ! RCB partitioning (requires MOAB_HAVE_ZOLTAN)
```

The value is the `method` argument of `iMOAB_SendMesh`, which the header documents as
"0=trivial, 1=Zoltan Graph (PHG), 2=Zoltan Geometric (RCB)":

<!-- src: moab:src/moab/iMOAB.h#L944-L956 -->
```cpp
 * \param[in]  pid (iMOAB_AppID)                  The unique pointer to the application ID of the sender mesh.
 * \param[in]  joint_communicator (MPI_Comm)      The joint communicator that overlaps both the sender and receiver groups.
 * \param[in]  receivingGroup (MPI_Group *)       Receiving group information.
 * \param[in]  rcompid  (int*)                    External id of application that receives the mesh
 * \param[in]  method (int*)                      Partitioning ethod to use when sending the mesh;
 *                                                0=trivial, 1=Zoltan Graph (PHG), 2=Zoltan Geometric (RCB).
 * \return ErrCode                                The error code indicating success or failure.
 */
ErrCode iMOAB_SendMesh( iMOAB_AppID pid,
                        MPI_Comm* joint_communicator,
                        MPI_Group* receivingGroup,
                        int* rcompid,
                        int* method );
```

So the coupler's copy is repartitioned geometrically (recursive coordinate bisection)
over the coupler processes, independent of the atmosphere's own decomposition.

## Step 2: agree on which atmosphere grid is in use

The atmosphere can couple on its physics grid ("pg2", finite-volume cells) or on the
spectral-element GLL points. Only atmosphere processes know which, so the flag is reduced
over the joint communicator first; the comment explains the failure this prevents:

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L386-L394 -->
```fortran
      ! Propagate atm_pg_active from the atm component PEs to the coupler PEs across the joint
      ! communicator. atm_pg_active is set by semoab_mod (homme) on atm PEs when fv_nphys > 0;
      ! on disjoint coupler PEs it would otherwise stay at the seq_comm_mct default .false.,
      ! which makes the comm-graph / mesh-write branches below pick the wrong (point-cloud) path
      ! and produces a mismatched src/tgt graph for ne4pg2-style cases.
      local_pg = 0
      if (atm_pg_active) local_pg = 1
      call shr_mpi_max(local_pg, global_pg, mpicom_join, all=.true.)
      atm_pg_active = (global_pg == 1)
```

## Step 3: send from the atmosphere processes

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L417-L429 -->
```fortran
      if (MPI_COMM_NULL /= mpicom_old ) then ! it means we are on the component pes (atmosphere)
      !  send mesh to coupler
      !!!!  FULL ATM
         if (trim(atm_mesh) == 'none' .and. .not. mb_scm_atm) then ! full non-SCM model
            if (atm_pg_active) then !  change : send the point cloud phys grid mesh, not coarse mesh,
                                    !     when atm pg active
               call moab_send_mesh(mhpgid, mpicom_join, mpigrp_cplid, id_join, partMethod, subname)
            else
               ! still use the mhid, original coarse mesh
               call moab_send_mesh(mphaid, mpicom_join, mpigrp_cplid, id_join, partMethod, subname)
            endif
         endif
      endif ! atmosphere pes
```

`mpicom_old` is non-null only on atmosphere processes, so only they send. With pg2 active
the physics-grid mesh application (`mhpgid`) is sent; otherwise the physics point cloud
(`mphaid`). The receiver is named by `id_join`, the coupler-side id.

## Step 4: receive on the coupler processes

On coupler processes the driver registers `COUPLE_ATM` (handle `mbaxid`) and fills it in
one of three ways:

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L444-L458 -->
```fortran
         else if (trim(atm_mesh) == 'none') then ! full atm
            ! will receive either pg2 mesh, or point cloud mesh corresponding to GLL points
            ! (mphaid app) for spectral case
            ! this cannot be used for maps (either computed online or read)
            call moab_receive_mesh(mbaxid, mpicom_join, mpigrp_old, id_old, subname)
         !!!!  DATA ATM
         else
           ! we need to read the atm mesh on coupler, from domain file
            infile = trim(atm_mesh)
            ropts = 'PARALLEL=READ_PART;PARTITION_METHOD=SQIJ;VARIABLE=;REPARTITION;NO_CULLING'
            if (seq_comm_iamroot(CPLID)) then
               write(logunit,'(A)') subname//' loading atm domain mesh from file '//trim(atm_mesh) &
                , ' with options ' // trim(ropts)
            endif
            call moab_load_mesh(mbaxid, infile, ropts, 0, subname)
```

- **Prognostic atmosphere** (`atm_mesh == 'none'`): receive what the atmosphere sent.
- **Data atmosphere** (`atm_mesh` names a domain file): nothing is sent; the coupler
  reads the mesh itself in parallel.
- **Single-column runs** (`mb_scm_atm`, the branch just above): the coupler builds a
  point cloud from the column coordinates
  ([L436-L443](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L436-L443)).

## Step 5: release buffers and build the graph

The sender keeps its send buffers until told otherwise (the header of `iMOAB_FreeSenderBuffers` speaks of the nonblocking send buffers), so it frees them after the
receive with `moab_free_sender_buffers`
([L469-L477](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L469-L477)).
Then, on the joint processes, the graph between the atmosphere physics application and
`COUPLE_ATM` is computed with the physics id (component id + 200):

<!-- src: e3sm:driver-moab/main/cplcomp_exchange_mod.F90#L483-L490 -->
```fortran
      ATM_PHYS_CID = cplcomp_moab_atm_phys_cid(id_old) ! 200 + 5 for atm, see line  969   ATM_PHYS = 200 + ATMID ! in
                                 !  components/cam/src/cpl/atm_comp_mct.F90
                                 !  components/data_comps/datm/src/atm_comp_mct.F90 ! line 177 !!

      ! this is not needed for migrating point cloud to point cloud !
      ! it is needed only after migrating pg2 mesh to cpupler
      call cplcomp_moab_compute_comm_graph(mphaid, mbaxid, mpicom_join, mpigrp_old, mpigrp_cplid, &
          dead_comps, ((.not. mb_scm_atm) .and. (atm_pg_active .or. dead_comps)), &
```

The two logical arguments say whether each side has cells (FV) or only points; see
[communication graphs](comm-graphs.md) for how they become iMOAB mesh types. The routine
ends by defining the field tags on `COUPLE_ATM` and exchanging the domain fields
`lat:lon:area:frac:mask` ([L496-L503](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/cplcomp_exchange_mod.F90#L496-L503)).

## Pitfalls

- The comment on the receive says the GLL point-cloud copy "cannot be used for maps";
  online maps from a spectral atmosphere therefore need the pg2 grid (see
  [a2o map setup](a2o-map-setup.md) for the `type1` choice).
- Inferred: `partMethod = 2` requires MOAB built with Zoltan, as the comment says; a
  build without it would fail here rather than fall back.

## Related

- [iMOAB apps and ids](imoab-apps-and-ids.md), [communication graphs](comm-graphs.md),
  [field exchange](field-exchange.md).
