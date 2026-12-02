#pragma once
#include "state.hpp"
#include <Kokkos_Core.hpp>
#include <highfive/highfive.hpp>
#include <set>
#include <string>
#include <vector>

/**
 * Writes the fields of a State to one HDF5 file (VTKHDF/CellData/<name>). Pure output: it does not
 * compute diagnostics (Simulation::write() runs the Stage::Diagnostics hooks first) and it does not
 * manage folders or file naming.
 */
struct Writer {
    /**
     * Write every field listed in `fields` to `path` (overwritten if it exists). Recognised names:
     * "f"+species name, "n"+species name, "phi", "Ex", "Ey", and any key of `s.diagnostics`.
     */
    static void write(const State& s, const std::string& path, const std::set<std::string>& fields) {
        HighFive::File file(path, HighFive::File::Overwrite);
        auto [nx, ny, nvx, nvy] = s.grid.ncells;

        std::vector<double> f_buf; // per-species distribution buffer (allocated on demand)
        std::vector<double> n_buf(nx * ny);
        std::vector<double> phi(nx * ny);
        std::vector<double> Ex(nx * ny);
        std::vector<double> Ey(nx * ny);

        // Per-species distribution ("f"+name) and number density ("n"+name) fields.
        // e.g. species_names = {"e","i"} -> fe/fi, ne/ni; {"i"} -> fi, ni.
        bool need_f = false, need_n = false;
        for (int sp = 0; sp < s.nspecies; ++sp) {
            need_f |= fields.contains("f" + s.species_names[sp]);
            need_n |= fields.contains("n" + s.species_names[sp]);
        }

        if (need_f) {
            f_buf.resize(nx * ny * nvx * nvy);
            auto f_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.f);
            for (int sp = 0; sp < s.nspecies; ++sp) {
                std::string key = "f" + s.species_names[sp];
                if (!fields.contains(key))
                    continue;
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        for (int iv = 0; iv < nvx; ++iv)
                            for (int jv = 0; jv < nvy; ++jv)
                                f_buf[i * ny * nvx * nvy + j * nvx * nvy + iv * nvy + jv] = f_host(i, j, iv, jv, sp);
                file.createDataSet("VTKHDF/CellData/" + key, f_buf);
            }
        }

        if (need_n) {
            auto n_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.n);
            for (int sp = 0; sp < s.nspecies; ++sp) {
                std::string key = "n" + s.species_names[sp];
                if (!fields.contains(key))
                    continue;
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        n_buf[i * ny + j] = n_host(i, j, sp);
                file.createDataSet("VTKHDF/CellData/" + key, n_buf);
            }
        }

        if (fields.contains("phi")) {
            auto phi_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.phi);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    phi[i * ny + j] = phi_host(i, j);
            file.createDataSet("VTKHDF/CellData/phi", phi);
        }

        if (fields.contains("Ex")) {
            auto E_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.E);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    Ex[i * ny + j] = E_host(i, j, 0);
            file.createDataSet("VTKHDF/CellData/Ex", Ex);
        }

        if (fields.contains("Ey")) {
            auto E_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.E);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    Ey[i * ny + j] = E_host(i, j, 1);
            file.createDataSet("VTKHDF/CellData/Ey", Ey);
        }

        for (const auto& [key, view] : s.diagnostics) {
            if (!fields.contains(key))
                continue;
            auto view_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    n_buf[i * ny + j] = view_host(i, j);
            file.createDataSet("VTKHDF/CellData/" + key, n_buf);
        }
    }
};
