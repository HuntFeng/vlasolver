# Fetch sources before project() so CMake can identify nvcc_wrapper as the C++ compiler.
if(VLASOLVER_CUDA)
    get_cmake_property(options CACHE_VARIABLES)
    list(FILTER options INCLUDE REGEX "^Kokkos_ARCH_(KEPLER|MAXWELL|PASCAL|VOLTA|TURING|AMPERE|ADA|HOPPER|BLACKWELL)[0-9]+$")
    foreach(key IN LISTS options)
        if(${key})
            string(REPLACE "Kokkos_ARCH_" "" arch "${key}")
            list(APPEND gpu_archs "${arch}")
        endif()
    endforeach()
    list(LENGTH gpu_archs count)
    if(NOT count EQUAL 1)
        message(FATAL_ERROR "Set exactly one CUDA architecture, e.g. -DKokkos_ARCH_AMPERE80=ON")
    endif()
endif()

if(VLASOLVER_FETCH_KOKKOS)
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    set(kokkos_version 4.7.04)
    # Defer add_subdirectory until after compiler detection.
    FetchContent_Declare(kokkos
        URL https://github.com/kokkos/kokkos/releases/download/${kokkos_version}/kokkos-${kokkos_version}.tar.gz
        URL_HASH SHA256=4213b248c39e112299fa94ee08817e51126fc02996ed6e2ab56aec4cdb80ee1f
        SOURCE_SUBDIR populate_only)
    FetchContent_Declare(kokkoskernels
        URL https://github.com/kokkos/kokkos-kernels/releases/download/${kokkos_version}/kokkos-kernels-${kokkos_version}.tar.gz
        URL_HASH SHA256=dc357de6f57c42ad6dd45228d38da65dc835788f66309aaed6feeb65cae62210
        SOURCE_SUBDIR populate_only)
    FetchContent_MakeAvailable(kokkos kokkoskernels)
endif()

if(VLASOLVER_CUDA AND NOT CMAKE_CXX_COMPILER AND NOT CMAKE_TOOLCHAIN_FILE
   AND NOT DEFINED ENV{CMAKE_TOOLCHAIN_FILE} AND NOT DEFINED ENV{CXX})
    if(VLASOLVER_FETCH_KOKKOS)
        set(CMAKE_CXX_COMPILER "${kokkos_SOURCE_DIR}/bin/nvcc_wrapper" CACHE FILEPATH "CUDA C++ compiler")
    else()
        find_program(CMAKE_CXX_COMPILER nvcc_wrapper
            HINTS "${Kokkos_ROOT}" ENV Kokkos_ROOT PATH_SUFFIXES bin REQUIRED)
    endif()
endif()

# Solver builds pass EXCLUDE_FROM_ALL to omit dependency install rules from wheels.
function(vlasolver_find_kokkos)
    if(VLASOLVER_FETCH_KOKKOS)
        set(BUILD_SHARED_LIBS OFF)
        set(CMAKE_POSITION_INDEPENDENT_CODE ON)
        set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "Enable OpenMP" FORCE)
        set(Kokkos_ENABLE_CUDA ${VLASOLVER_CUDA} CACHE BOOL "Enable CUDA" FORCE)
        set(Kokkos_ENABLE_DEPRECATED_CODE_4 OFF CACHE BOOL "Disable deprecated Kokkos APIs")
        set(KokkosKernels_ENABLE_EXPERIMENTAL ON CACHE BOOL "Enable experimental sparse solvers")
        # Instantiate only the kernels used by the solver.
        set(KokkosKernels_ADD_DEFAULT_ETI OFF CACHE BOOL "Precompile standard kernel combinations")
        add_subdirectory("${kokkos_SOURCE_DIR}" "${kokkos_BINARY_DIR}" ${ARGN})
        add_subdirectory("${kokkoskernels_SOURCE_DIR}" "${kokkoskernels_BINARY_DIR}" ${ARGN})
    else()
        find_package(Kokkos CONFIG REQUIRED)
        find_package(KokkosKernels CONFIG REQUIRED)
        if(VLASOLVER_CUDA AND (NOT "CUDA" IN_LIST Kokkos_DEVICES OR NOT gpu_archs IN_LIST Kokkos_ARCH))
            message(FATAL_ERROR "External Kokkos must support CUDA with architecture ${gpu_archs}")
        elseif(VLASOLVER_PYTHON AND NOT VLASOLVER_CUDA AND
               ("CUDA" IN_LIST Kokkos_DEVICES OR NOT "OPENMP" IN_LIST Kokkos_DEVICES))
            message(FATAL_ERROR "Use an OpenMP Kokkos installation or request CUDA with -DVLASOLVER_CUDA=ON and a GPU architecture")
        endif()
    endif()
endfunction()
