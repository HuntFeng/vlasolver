#pragma once
#include "state.hpp"
#include <Kokkos_Core.hpp>
#include <set>
#include <string>

/**
 * Writes the fields of a State to one HDF5 file (VTKHDF/CellData/<name>). Pure output: it does not
 * compute diagnostics (the caller runs the diagnostics hooks first) and it does not
 * manage folders or file naming.
 */
struct Writer {
    /**
     * Write every field listed in `fields` to `path` (overwritten if it exists). Recognised names:
     * "f"+species name, "n"+species name, "phi", "Ex", "Ey", and any key of `s.diagnostics`.
     */
    static void write(const State& s, const std::string& path, const std::set<std::string>& fields);
};
