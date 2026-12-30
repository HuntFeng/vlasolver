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
option(BUILD_TESTING "Build C++ tests" ${standalone})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "Setting build type to 'Debug' as none was specified.")
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Choose the type of build." FORCE)
endif()

include(GNUInstallDirs)
if(VLASOLVER_PYTHON)
    vlasolver_find_kokkos(EXCLUDE_FROM_ALL)
else()
    # A standalone bundled install also provides the public Kokkos dependency.
    vlasolver_find_kokkos()
endif()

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
    src/physics/cylinder.cpp
)
target_include_directories(vlasolver PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/vlasolver>)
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
else()
    set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/vlasolver")
    install(TARGETS vlasolver EXPORT vlasolverTargets)
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/vlasolver)
    install(EXPORT vlasolverTargets NAMESPACE vlasolver:: DESTINATION ${config_dir})
    install(FILES cmake/vlasolverConfig.cmake DESTINATION ${config_dir})
endif()

include(CTest)
if(BUILD_TESTING)
    foreach(test IN ITEMS hooks numerics advection poisson)
        add_executable(test_${test} tests/cpp/test_${test}.cpp)
        target_link_libraries(test_${test} PRIVATE vlasolver)
        add_test(NAME ${test} COMMAND test_${test})
    endforeach()
endif()
