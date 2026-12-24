#include "simulation.hpp"
#include <nanobind/nanobind.h>

NB_MODULE(_core, m) {
    m.doc() = "Native Vlasolver core";
    m.attr("backend") = Simulation::backend();
}
