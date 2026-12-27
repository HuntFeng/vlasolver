cmake_minimum_required(VERSION 3.22)
option(VLASOLVER_PYTHON "Build the Python extension" OFF)
option(VLASOLVER_FETCH_KOKKOS "Build pinned Kokkos and KokkosKernels" ${VLASOLVER_PYTHON})
option(VLASOLVER_CUDA "Build for a specified Kokkos CUDA architecture" OFF)
include(cmake/Kokkos.cmake)

project(Vlasolver CXX)

set(standalone ON)
if(VLASOLVER_PYTHON)
    set(standalone OFF)
    # Limit concurrent template-heavy compilations on many-core hosts with Ninja.
    if(NOT CMAKE_JOB_POOL_COMPILE)
        set_property(GLOBAL APPEND PROPERTY JOB_POOLS vlasolver_compile=4)
        set(CMAKE_JOB_POOL_COMPILE vlasolver_compile)
    endif()
endif()
option(VLASOLVER_BUILD_LEGACY_EXAMPLES "Build the C++ examples with INI input and HDF5 output" ${standalone})
option(BUILD_TESTING "Build C++ tests" ${standalone})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Setting build type to 'Debug' as none was specified.")
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Choose the type of build." FORCE)
endif()

vlasolver_find_kokkos(EXCLUDE_FROM_ALL)

add_library(vlasolver SHARED
    src/grid.cpp
    src/hook.cpp
    src/state.cpp
    src/simulation.cpp
    src/vlasov.cpp
    src/poisson_1st_order.cpp
    src/poisson_2nd_order.cpp
    src/bc/particle.cpp
    src/bc/potential.cpp
    src/physics/surface_charge.cpp
)
target_include_directories(vlasolver PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(vlasolver PUBLIC cxx_std_20)
target_link_libraries(vlasolver PUBLIC Kokkos::kokkos PRIVATE KokkosKernels::kokkoskernels)

if(VLASOLVER_PYTHON)
    find_package(Python 3.14 COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(nanobind CONFIG REQUIRED)
    # nvcc_wrapper cannot forward nanobind's default -Os to nvcc.
    nanobind_add_module(_core NOMINSIZE bindings/module.cpp)
    target_link_libraries(_core PRIVATE vlasolver)
    if(APPLE)
        set(loader_path "@loader_path")
    else()
        set(loader_path "$ORIGIN")
    endif()
    set_target_properties(_core vlasolver PROPERTIES
        INSTALL_RPATH "${loader_path}" INSTALL_RPATH_USE_LINK_PATH TRUE)
    install(TARGETS _core vlasolver LIBRARY DESTINATION vlasolver)
endif()

if(VLASOLVER_BUILD_LEGACY_EXAMPLES)
    # HighFive discovers and links native HDF5.
    find_package(HighFive REQUIRED)
    find_path(INIReader_INCLUDE_DIR NAMES INIReader.h REQUIRED)
    find_library(INIReader_LIBRARY NAMES INIReader REQUIRED)

    add_library(vlasolver_legacy STATIC src/legacy/legacy.cpp src/legacy/writer.cpp)
    target_link_libraries(vlasolver_legacy PUBLIC vlasolver PRIVATE HighFive)

    foreach(example IN ITEMS advection cylinder sheath sheath_rough_wall sheath_oml poisson star sheath_kinetic)
        add_executable(${example} examples/${example}/main.cpp)
        target_link_libraries(${example} PRIVATE vlasolver_legacy)
        if(NOT example STREQUAL "advection" AND NOT example STREQUAL "poisson")
            target_include_directories(${example} PRIVATE ${INIReader_INCLUDE_DIR})
            target_link_libraries(${example} PRIVATE ${INIReader_LIBRARY})
        endif()
    endforeach()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(test_hooks tests/cpp/test_hooks.cpp)
    target_link_libraries(test_hooks PRIVATE vlasolver)
    add_test(NAME hooks COMMAND test_hooks)

    add_executable(test_numerics tests/cpp/test_numerics.cpp)
    target_link_libraries(test_numerics PRIVATE vlasolver)
    add_test(NAME numerics COMMAND test_numerics)

    if(VLASOLVER_BUILD_LEGACY_EXAMPLES)
        add_executable(test_legacy_output tests/cpp/test_legacy_output.cpp)
        target_link_libraries(test_legacy_output PRIVATE vlasolver_legacy HighFive)
        add_test(NAME legacy_output COMMAND test_legacy_output)
    endif()
endif()
