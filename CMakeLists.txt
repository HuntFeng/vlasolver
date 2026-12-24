cmake_minimum_required(VERSION 3.22)
project(Vlasolver CXX)

option(VLASOLVER_BUILD_LEGACY_EXAMPLES "Build the C++ examples with INI input and HDF5 output" ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Setting build type to 'Debug' as none was specified.")
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Choose the type of build." FORCE)
endif()

find_package(Kokkos REQUIRED)
find_package(KokkosKernels REQUIRED)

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
