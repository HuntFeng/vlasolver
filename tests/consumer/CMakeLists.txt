cmake_minimum_required(VERSION 3.22)
project(VlasolverConsumer LANGUAGES CXX)

find_package(vlasolver CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE vlasolver::vlasolver)
