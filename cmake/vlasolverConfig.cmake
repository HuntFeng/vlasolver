include(CMakeFindDependencyMacro)
find_dependency(Kokkos CONFIG)
include("${CMAKE_CURRENT_LIST_DIR}/vlasolverTargets.cmake")
