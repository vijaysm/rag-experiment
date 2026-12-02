"""Tiny fake source trees (MOAB, TempestRemap, MCT, E3SM) and a Doxygen search-index sample."""

import textwrap
from pathlib import Path

DOCS_BASE = "https://web.cels.anl.gov/projects/sigma/docs/moab/"

FILES = {
    # ------------------------------------------------------------------ MOAB
    "moab/src/moab/iMOAB.h": """\
        #ifndef IMOAB_H
        #define IMOAB_H

        /**
         * \\brief Initialize the iMOAB interface implementation.
         *
         * \\note Will create the MOAB instance, if not created already.
         *
         * <B>Operations:</B> Collective
         *
         * \\param[in] argc (int)           Number of command line arguments
         * \\param[in] argv (iMOAB_String*) Command line arguments
         * \\return ErrCode
         */
        ErrCode iMOAB_Initialize( int argc, iMOAB_String* argv );

        /**
         * \\brief Register application - Create a unique application ID.
         *
         * <B>Operations:</B> Collective
         *
         * \\param[in]  app_name (iMOAB_String) Application name (PROTEUS, NEK5000, etc)
         * \\param[in]  comm (MPI_Comm*)        MPI communicator of the application
         * \\param[in]  compid (int*)           External component id
         * \\param[out] pid (iMOAB_AppID)       The unique pointer to the application ID
         * \\return ErrCode                     The error code indicating success or failure.
         */
        ErrCode iMOAB_RegisterApplication( const iMOAB_String app_name,
        #ifdef MOAB_HAVE_MPI
                                           MPI_Comm* comm,
        #endif
                                           int* compid,
                                           iMOAB_AppID pid );

        /**
         * \\brief Retrieve all the important mesh information related to vertices and elements.
         *
         * <B>Operations:</B> Not Collective
         *
         * \\param[in]  pid (iMOAB_AppID) The unique pointer to the application ID
         * \\param[out] num_visible_vertices (int*) The number of vertices in the current partition
         * \\return ErrCode
         */
        ErrCode iMOAB_GetMeshInfo( iMOAB_AppID pid, int* num_visible_vertices );

        /**
         * \\brief Resolve shared entities using global markers on shared vertices.
         *
         * <B>Operations:</B> Collective
         *
         * \\param[in] pid (iMOAB_AppID) The unique pointer to the application ID
         * \\param[in] num_verts (int*)  Number of vertices
         * \\return ErrCode
         */
        ErrCode iMOAB_ResolveSharedEntities( iMOAB_AppID pid, int* num_verts );

        #endif
        """,
    "moab/src/iMOAB.cpp": """\
        #include "moab/iMOAB.h"

        ErrCode iMOAB_Initialize( int argc, iMOAB_String* argv )
        {
            return moab::MB_SUCCESS;
        }

        ErrCode iMOAB_RegisterApplication( const iMOAB_String app_name,
        #ifdef MOAB_HAVE_MPI
                                           MPI_Comm* comm,
        #endif
                                           int* compid,
                                           iMOAB_AppID pid )
        {
            // iMOAB_Initialize( argc, argv ) must have been called before this
            return moab::MB_SUCCESS;
        }

        ErrCode iMOAB_GetMeshInfo( iMOAB_AppID pid, int* num_visible_vertices )
        {
            return moab::MB_SUCCESS;
        }

        ErrCode iMOAB_ResolveSharedEntities( iMOAB_AppID pid, int* num_verts )
        {
            return moab::MB_SUCCESS;
        }
        """,
    "moab/tools/Makefile.am": """\
        bin_PROGRAMS = mbsize mbtempest

        if HAVE_HDF5
          bin_PROGRAMS += mbcmpfiles
        endif

        mbsize_SOURCES = measure.cpp measure.hpp size.cpp
        mbtempest_SOURCES = mbtempest.cpp
        mbcmpfiles_SOURCES = compareFiles.cpp
        """,
    "moab/tools/mbtempest.cpp": """\
        #include "moab/ProgOptions.hpp"

        int main( int argc, char* argv[] )
        {
            int imeshType = 0;
            bool computeDual = false;
            std::string inFile;
            ProgOptions opts( "mbtempest - A mesh generation and remapping tool" );

            // Mesh generation options
            opts.addOpt< int >( "type,t",
                                "Type of mesh (default=CS; "
                                "Choose from [CS=0, RLL=1])",
                                &imeshType );

            opts.addOpt< void >( "dual,d", "Output the dual of the mesh", &computeDual );

            opts.addRequiredArg< std::string >( "input", "Input file", &inFile );

            opts.parseCommandLine( argc, argv );
            return 0;
        }
        """,
    "moab/tools/size.cpp": """\
        #include <iostream>

        static void print_usage( const char* name, std::ostream& stream )
        {
            stream << "Usage: " << name << " <options> <input_file> [<input_file2> ...]" << std::endl;
        }

        int main( int argc, char* argv[] )
        {
            for( int i = 1; i < argc; ++i )
            {
                if( argv[i][0] == '-' ) print_usage( argv[0], std::cerr );
            }
            return 0;
        }
        """,
    "moab/tools/measure.cpp": """\
        #include "measure.hpp"

        double edge_length( const double* start_vtx_coords, const double* end_vtx_coords )
        {
            return 0.0;
        }
        """,
    "moab/tools/measure.hpp": """\
        double edge_length( const double* start_vtx_coords, const double* end_vtx_coords );
        """,
    "moab/tools/compareFiles.cpp": """\
        #include "moab/ProgOptions.hpp"

        int main( int argc, char* argv[] )
        {
            std::string sourceFile;
            ProgOptions opts;
            opts.addOpt< std::string >( "source,s", "source file", &sourceFile );
            opts.parseCommandLine( argc, argv );
            return 0;
        }
        """,
    "moab/tools/docs/mbsize.md": """\
        # mbsize {#tools_mbsize}

        List the entity types in a MOAB-readable mesh file, plus counts and size statistics.

        ## Synopsis

        mbsize [options] input_file
        """,
    "moab/tools/docs/mbtempest.md": """\
        # mbtempest {#tools_mbtempest}

        Generate meshes and compute remapping weights with TempestRemap.
        """,
    "moab/tools/docs/compareFiles.md": """\
        # compareFiles {#tools_compareFiles}

        Compare the tag data of two h5m files (installed as mbcmpfiles).
        """,
    "moab/doc/details/a_userguide.h": """\
        /*! \\page userguide User's Guide

          \\section introduction 1. Introduction

        MOAB is a component for representing and evaluating mesh data.

         \\subsection twoone 2.1. MOAB Interface

        The MOAB Interface data model consists of entities, entity sets, tags
        and the interface instance itself.
        */
        """,
    "moab/test/parallel/imoab_coupler.cpp": """\
        #include "moab/iMOAB.h"

        int main( int argc, char* argv[] )
        {
            int ierr, nverts;
            int appID = -1;
            iMOAB_AppID pid = &appID;
            ierr = iMOAB_Initialize( argc, argv );  // not really needed anything from argc, argv
            ierr = iMOAB_GetMeshInfo( pid, &nverts );
            return ierr;
        }
        """,
    "moab/test/unrelated.cpp": """\
        int main()
        {
            return 0;
        }
        """,
    # ---------------------------------------------------------- TempestRemap
    "tempestremap/src/GenerateOfflineMapExe.cpp": """\
        #include "CommandLine.h"

        int main(int argc, char** argv) {
            std::string strSourceMesh;
            std::string strSourceType;

            BeginCommandLine()
                CommandLineString(strSourceMesh, "in_mesh", "");
                CommandLineStringD(strSourceType, "in_type", "fv", "[fv|cgll|dgll]");
                CommandLineInt(optsAlg.nPin, "in_np", 4);
                CommandLineBool(optsAlg.fSourceConcave, "in_concave");

                ParseCommandLine(argc, argv);
            EndCommandLine(argv)

            return 0;
        }
        """,
    "tempestremap/src/Makefile.gmake": """\
        GenerateOfflineMap_FILES= GenerateOfflineMapExe.cpp
        """,
    "tempestremap/src/OfflineMap.cpp": """\
        void OfflineMap::Apply() {
        }
        """,
    # ------------------------------------------------------------------- MCT
    "mct/mct/m_Rearranger.F90": """\
        module m_Rearranger
        contains
          subroutine init_(SendRouter, RecvRouter)
          end subroutine init_
        end module m_Rearranger
        """,
    # ------------------------------------------------------------------ E3SM
    "e3sm/driver-moab/main/cplcomp_exchange_mod.F90": """\
        module cplcomp_exchange_mod
        contains
          subroutine cplcomp_moab_Init(comp)
            use iMOAB, only: iMOAB_GetMeshInfo
            ! iMOAB_Initialize is called elsewhere
            ierr  = iMOAB_GetMeshInfo ( mbappid, nvert )
            ierr = imoab_registerapplication(trim(name)//C_NULL_CHAR, mpicom, &
                                             id, appid)
          end subroutine cplcomp_moab_Init

          subroutine common_routine()
          end subroutine common_routine
        end module cplcomp_exchange_mod
        """,
    "e3sm/driver-mct/main/cplcomp_exchange_mod.F90": """\
        module cplcomp_exchange_mod
        contains
          subroutine common_routine()
          end subroutine common_routine

          subroutine seq_mctext_gsmapInit(comp)
          end subroutine seq_mctext_gsmapInit
        end module cplcomp_exchange_mod
        """,
    "e3sm/driver-moab/main/cplcomp_moab_helpers_mod.F90": """\
        module cplcomp_moab_helpers_mod
        contains
          subroutine moab_helper()
          end subroutine moab_helper
        end module cplcomp_moab_helpers_mod
        """,
    "e3sm/driver-mct/main/hdf5_init_workaround.c": """\
        void hdf5_init_workaround(void)
        {
        }
        """,
    "e3sm/components/eam/src/cpl/atm_comp_mct.F90": """\
        module atm_comp_mct
        contains
          subroutine atm_init_mct()
            ierr = iMOAB_RegisterApplication("ATM"//C_NULL_CHAR, mpicom, id, appid)
          end subroutine atm_init_mct
        end module atm_comp_mct
        """,
    "e3sm/components/eam/src/physics/zm_conv.F90": """\
        module zm_conv
        contains
          subroutine zm_convr()
          end subroutine zm_convr
        end module zm_conv
        """,
    # --------------------------------------------- Doxygen search-index cache
    "apidocs/index.html": """\
        <html><body>
        <div id="projectname">MOAB: Mesh Oriented datABase
           &#160;<span id="projectnumber">(version&nbsp;5.6.0)</span>
        </div>
        </body></html>
        """,
    "apidocs/searchdata.js": """\
        var indexSectionsWithContent =
        {
          0: "cilmsu",
          1: "c",
          2: "m",
          3: "is",
          4: "il",
          5: "cmu"
        };

        var indexSectionNames =
        {
          0: "all",
          1: "classes",
          2: "namespaces",
          3: "files",
          4: "functions",
          5: "pages"
        };

        var indexSectionLabels =
        {
          0: "All",
          1: "Classes",
          2: "Namespaces",
          3: "Files",
          4: "Functions",
          5: "Pages"
        };
        """,
    "apidocs/functions_0.js": """\
        var searchData=
        [
          ['imoab_5fgetmeshinfo_1',['iMOAB_GetMeshInfo',['../group__iMOABQuery.html#ga696c0',1,'iMOAB_GetMeshInfo(iMOAB_AppID pid, int *n):&#160;iMOAB.cpp'],['../group__iMOABQuery.html#ga696c0',1,'iMOAB_GetMeshInfo(iMOAB_AppID pid, int *n):&#160;iMOAB.cpp']]],
          ['imoab_5fgetmeshinfo_2',['imoab_getmeshinfo',['../interfaceimoab_1_1iMOAB__GetMeshInfo.html#a041f9',1,'imoab::iMOAB_GetMeshInfo']]],
          ['load_5ffile_3',['load_file',['../classmoab_1_1Core.html#a11',1,'moab::Core::load_file()'],['../classmoab_1_1Interface.html#a22',1,'moab::Interface::load_file()']]]
        ];
        """,
    "apidocs/classes_0.js": """\
        var searchData=
        [
          ['core_4',['Core',['../classmoab_1_1Core.html',1,'moab']]]
        ];
        """,
    "apidocs/files_0.js": """\
        var searchData=
        [
          ['imoab_2eh_5',['iMOAB.h',['../iMOAB_8h.html',1,'']]],
          ['size_2ecpp_6',['size.cpp',['../size_8cpp.html',1,'']]]
        ];
        """,
    "apidocs/pages_0.js": """\
        var searchData=
        [
          ['user_27s_20guide_7',['User&apos;s Guide',['../userguide.html',1,'']]],
          ['mbsize_8',['mbsize',['../tools_mbsize.html',1,'']]],
          ['comparefiles_9',['compareFiles',['../tools_compareFiles.html',1,'']]]
        ];
        """,
    "apidocs/manifest.json": """\
        {"base_url": "https://web.cels.anl.gov/projects/sigma/docs/moab/", "version": "5.6.0"}
        """,
}

ROOTS = ("moab", "tempestremap", "mct", "e3sm", "apidocs")


def build_fixture(root: Path) -> dict[str, Path]:
    """Write the fake trees under root; return {name: directory}."""
    for rel, content in FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content))
    return {name: root / name for name in ROOTS}


def fixture_sources(dirs: dict[str, Path]):
    """SourceConfig list over the fake trees, shaped like config/domains/moab.yaml."""
    from kb_assistant.config import ContainsRule, SourceConfig

    return [
        SourceConfig("moab", "git_repo", dirs["moab"], url="https://bitbucket.org/fathomteam/moab",
                     include=["doc/**", "tools/**", "src/**", "test/parallel/**"],
                     web_url="{url}/src/{sha}/{path}#lines-{start}:{end}"),
        SourceConfig("tempestremap", "git_repo", dirs["tempestremap"],
                     url="https://github.com/ClimateGlobalChange/tempestremap", include=["src/**"]),
        SourceConfig("mct", "git_repo", dirs["mct"], url="https://github.com/MCSclimate/MCT",
                     include=["mct/**"]),
        SourceConfig("e3sm", "git_repo", dirs["e3sm"], url="https://github.com/E3SM-Project/E3SM",
                     include=["driver-moab/**", "driver-mct/**"],
                     contains=[ContainsRule(["components/**"], "imoab")]),
    ]


def fixture_context(dirs: dict[str, Path], apidocs: bool = True):
    from kb_assistant.apidocs import ApiDocIndex
    from kb_assistant.facts import ExtractContext

    index = ApiDocIndex.load(dirs["apidocs"] if apidocs else None)
    return ExtractContext.from_sources("moab", fixture_sources(dirs), index)


def fixture_domain(dirs: dict[str, Path], apidocs: bool = True):
    """DomainConfig over the fake trees with every extractor enabled."""
    from kb_assistant.config import DomainConfig

    return DomainConfig(
        name="moab",
        description="test",
        sources=fixture_sources(dirs),
        structured=[
            {"extractor": "imoab_api", "source": "moab"},
            {"extractor": "imoab_calls", "sources": ["moab", "e3sm"]},
            {"extractor": "moab_tools", "source": "moab"},
            {"extractor": "tempest_cli", "source": "tempestremap"},
            {"extractor": "driver_pairs", "source": "e3sm"},
            {"extractor": "apidocs", "source": "moab"},
        ],
        apidocs={"base_url": DOCS_BASE, "cache_dir": dirs["apidocs"] if apidocs else dirs["apidocs"] / "absent",
                 "source": "moab"},
    )
