---
id: offline-maps
title: Reading offline map files in the MOAB driver
summary: >-
  How the MOAB coupler uses precomputed SCRIP-format map files when maps are not computed
  online: seq_maps.rc names the files (atm2ocn_fmapname, smapname, vmapname),
  moab_map_init_rcfile calls iMOAB_LoadMapFile, which reads the rows for the target cells
  each coupler process owns; iMOAB_MigrateMapMesh then brings in the source cells the
  map's columns need; an optional paired _nonlinear map is loaded under an ho_ identifier
  for the dual-map CAAS filter; idmap is an error.
kind: walkthrough
level: intermediate
tags:
  component: [e3sm-driver, imoab]
  topic: [offline-maps, coverage, comm-graph, nonlinear-remap, configuration]
  language: [fortran, cpp]
sources:
  - e3sm:driver-moab/main/seq_map_mod.F90
  - e3sm:driver-moab/main/prep_ocn_mod.F90
  - moab:src/moab/iMOAB.h
  - moab:src/iMOAB.cpp
related: [a2o-map-setup, projection-weights, apply-weights-seq-map-map, comm-graphs]
status: checked
generated_by: claude (claude-opus-5-5, 2026-12-11)
---

# Reading offline map files in the MOAB driver

**In one paragraph.** By default (`CPL_COMPUTE_MAPS_ONLINE=FALSE`), the MOAB coupler does
not compute atmosphere-to-ocean weights: it reads the same map files the MCT coupler
uses, named in `seq_maps.rc`. Reading is distributed by **rows**: each coupler process
reads the weights for the target cells it owns. The source cells those rows reference
(the map's *columns*) then have to be brought to that process, which is what
`iMOAB_MigrateMapMesh` does; it plays the role that the coverage mesh plays for online
maps. After that, the stored map is used exactly like an online one.

## Where it lives

- [moab_map_init_rcfile](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/seq_map_mod.F90#L178-L293)
  in `seq_map_mod.F90`.
- Callers in [prep_ocn_init](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L563-L576)
  (flux and state maps) and
  [L652-L681](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L652-L681)
  (vector map, then the mesh migration and graph).
- MOAB: [iMOAB_LoadMapFile](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1250-L1274)
  and [iMOAB_MigrateMapMesh](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1213-L1242).

## Step 1: which file

The caller names a key in `seq_maps.rc`, for example `atm2ocn_fmapname:`:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L563-L568 -->
```fortran
               else
                  type1 = 3 ! this is type of grid, maybe should be saved on imoab app ?
                  arearead = 0 ! no need to read areas
                  call moab_map_init_rcfile(mapper_Fa2o, type1, &
                        'seq_maps.rc', 'atm2ocn_fmapname:', 'atm2ocn_fmaptype:',samegrid_ao, &
                        arearead, wgtIdFa2o, 'mapper_Fa2o moab initialization', esmf_map_flag)
```

`type1 = 3` (FV cells) on both sides. Inside, the key is looked up and an identity map is
rejected, because a caller only reaches here when a real map is expected:

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L228-L240 -->
```fortran
    call shr_mct_queryConfigFile(mpicom,maprcfile,maprcname,mapfile,maprctype,maptype)

    ! if this routine is called, there should be a mapfile present
    if (mapfile == 'idmap' .or. mapfile == 'idmap_ignore') then
      if (present(fallback_map_identifier)) then
         map_identifier = fallback_map_identifier
         write(logunit,*) subname,' got idmap. do not want to load backup identifier - ' // maprcname
         call shr_sys_abort(subname//' ERROR in not wanting to load backup identifier - ' // maprcname)
      else
         write(logunit,*) subname,' got idmap. expecting map file name for - ' // maprcname
         call shr_sys_abort(subname//' ERROR in finding map file - ' // maprcname)
      end if
    endif
```

## Step 2: load the weights by rows

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L247-L252 -->
```fortran
    ierr = iMOAB_LoadMapFile( mapper%src_mbid, mapper%tgt_mbid, mapper%intx_mbid, discretization_type, &
                                 discretization_type, arearead, trim(map_identifier)//C_NULL_CHAR, mapfile_term)
    if (ierr .ne. 0) then
       write(logunit,*) subname,' error in loading map file - ' // mapfile
       call shr_sys_abort(subname//' ERROR in loading map file - ' // mapfile)
    endif
```

In MOAB, the target DoFs this process owns are collected, sorted and de-duplicated, and
only those rows are read:

<!-- src: moab:src/iMOAB.cpp#L5101-L5123 -->
```cpp
    // pass tgt ordered dofs, and unique
    // we need to read area_b and set aream tag on target cells, too
    std::vector< int > sortTgtDofs( tgtDofValues.begin(), tgtDofValues.end() );
    std::sort( sortTgtDofs.begin(), sortTgtDofs.end() );
    sortTgtDofs.erase( std::unique( sortTgtDofs.begin(), sortTgtDofs.end() ), sortTgtDofs.end() );  // remove duplicates
...
    MB_CHK_SET_ERR( weightMap->ReadParallelMap( remap_weights_filename, sortTgtDofs, *arearead, trvAreaA, nA, trvAreaB,
                                                nB ),
                    "reading map from disk failed" );
```

`arearead` (0 to 3) selects whether `area_a`, `area_b` or both are read from the file and
stored in an `aream` tag; the a2o calls pass 0.

## Step 3: an optional nonlinear partner map

<!-- src: e3sm:driver-moab/main/seq_map_mod.F90#L254-L280 -->
```fortran
    mapper%nl_available = .false.
    ! Look for an optional nonlinear (high-order) map paired with this one.
    nl_label = maprcname(1:len(maprcname)-1)//'_nonlinear:'
    call shr_mct_queryConfigFile(mpicom, maprcfile, trim(nl_label), nl_mapfile, &
          Label1Found=nl_found)
    if (nl_found) nl_found = nl_mapfile /= "idmap_ignore"

    if (nl_found) then
         mapper%nl_available = .true.
         ! Strip any embedded C_NULL_CHAR from map_identifier before concatenating
         ! so that diagnostic writes remain clean (null-free). The terminator is
         ! re-added at each iMOAB C API call site below.
         null_pos = index(map_identifier, C_NULL_CHAR)
         if (null_pos > 1) then
            nlmap_id = 'ho_'//map_identifier(1:null_pos-1)
         else
            nlmap_id = 'ho_'//trim(map_identifier)
         end if
         mapper%howeight_identifier = nlmap_id
         mapfile_term = trim(nl_mapfile)//CHAR(0)
         ierr = iMOAB_LoadMapFile( mapper%src_mbid, mapper%tgt_mbid, mapper%intx_mbid, discretization_type, &
                                 discretization_type, 0, trim(nlmap_id)//C_NULL_CHAR, mapfile_term)
         if (ierr .ne. 0) then
           write(logunit,*) subname,' error in loading nlmap file - ' // nl_mapfile
           call shr_sys_abort(subname//' ERROR in loading nlmap file - ' // nl_mapfile)
         endif
    endif
```

For a key `atm2ocn_smapname:` the partner key is `atm2ocn_smapname_nonlinear:`. The
high-order map is stored as `ho_<id>`; dropping the `ho_` prefix gives back the
low-order map, which is how `iMOAB_ApplyScalarProjectionWeights` finds the bounds for the
CAAS filter ([iMOAB.h L1366-L1370](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1366-L1370);
see [applying weights](apply-weights-seq-map-map.md)).

## Step 4: bring in the source cells the columns need

After the three a2o maps are loaded on `mbintxao`, one migration and one graph serve all
of them:

<!-- src: e3sm:driver-moab/main/prep_ocn_mod.F90#L663-L678 -->
```fortran
               context_id = idintx
               ! again, one coverage set and coverage graph for 2 different maps
               ierr = iMOAB_MigrateMapMesh (mbaxid, mbintxao, mpicom_CPLID, mpigrp_CPLID, &
                     mpigrp_CPLID, type1, atm(1)%cplcompid, context_id)
               if (ierr .ne. 0) then
                  write(logunit,*) subname,' error in migrating atm mesh for map atm c2 ocn '
                  call shr_sys_abort(subname//' ERROR in migrating atm mesh for map atm c2 ocn ')
               endif

               type2 = 3;  ! FV mesh on coupler OCN
               ierr = iMOAB_ComputeCommGraph( mbaxid, mbintxao, mpicom_CPLID, mpigrp_CPLID, mpigrp_CPLID, type1, type2, &
                                             atm(1)%cplcompid, idintx)
               if (ierr .ne. 0) then
                  write(logunit,*) subname,' error in computing comm graph atm c2 ocn '
                  call shr_sys_abort(subname//' ERROR in computing comm graph atm c2 ocn ')
               endif
```

The header explains the asymmetry: the map "is usually read with rows fully distributed
on tasks, so the target mesh will be a proper partition, while source mesh coverage is
dictated by the active columns on respective tasks"
([iMOAB.h L1217-L1220](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/moab/iMOAB.h#L1217-L1220)).

## Pitfalls

- The vector map (`atm2ocn_vmapname`) is loaded only in the offline branch; with online
  maps the vector mapper reuses the flux map identifier (`wgtIdVa2o = wgtIdFa2o`,
  [L679-L681](https://github.com/E3SM-Project/E3SM/blob/5ac3d058fd9e/driver-moab/main/prep_ocn_mod.F90#L679-L681)).
  That is intended: vector maps should use flux maps because they have to be conserved
  (expert review, see [pitfalls](pitfalls.md)).
- An `idmap` entry for a grid pair that is not the same grid aborts the run; check
  `seq_maps.rc` when the abort names a map key.
- `iMOAB_LoadMapFile` contains a `FIXME` comment about reading one map and computing
  another on the same intersection application
  ([iMOAB.cpp L5007-L5010](https://github.com/sigma-toolkit/moab/blob/007ad16654c5/src/iMOAB.cpp#L5007-L5010)).
  The E3SM a2o path does one or the other, not both.

## Related

- [a2o map setup](a2o-map-setup.md): both branches side by side.
- [Communication graphs](comm-graphs.md): the graph built in step 4.
