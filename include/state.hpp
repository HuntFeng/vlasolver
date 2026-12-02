#pragma once
#include "grid.hpp"
#include "poisson.hpp"
#include "species.hpp"
#include <Kokkos_Core.hpp>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

/**
 * Electron closure model selecting how the charge density is assembled.
 * - Kinetic:   every species (including electrons) is evolved kinetically and
 *              contributes q * n of each species to the charge density.
 * - Boltzmann: only ions are evolved kinetically; electrons follow a Boltzmann
 *              distribution n_e = exp(phi), contributing -exp(phi).
 */
enum class ElectronModel { Kinetic, Boltzmann };

/**
 * Physical state of a simulation: fields, species table and time. Pure data plus the derived
 * normal field; solver scratch lives in the solvers, behaviour lives in hooks.
 * The species count and the electron model are runtime values, so one compiled library
 * supports every combination.
 */
struct State {
    // Held by value: Grid is small and trivially copyable, so kernels can capture it directly.
    Grid grid;

    int nspecies;                 // number of kinetic species
    ElectronModel electron_model; // electron closure model

    // Species table. Device copy for kernels, host copy for host code; set_species() is the only
    // writer and keeps them in sync. In a kernel, copy the View handle (`auto species = s.species;`)
    // and read `species(sp)`; never capture the State.
    Kokkos::View<SpeciesParams*> species;
    Kokkos::View<SpeciesParams*>::host_mirror_type species_h;

    // Short species names used to build output dataset names ("n"+name, "f"+name).
    // e.g. {"i"} -> ni/fi, {"e","i"} -> ne/ni/fe/fi.
    std::vector<std::string> species_names;

    Kokkos::View<double*****> f;    // distribution function f(x,y,vx,vy,sp) of each kinetic species
    Kokkos::View<double***> n;      // number density of each species n(x,y,sp)
    Kokkos::View<double**> rho;     // total charge density
    Kokkos::View<double**> phi;     // potential field
    Kokkos::View<double***> E;      // Ex(x,y), Ey(x,y)
    Kokkos::View<double***> normal; // n1(x,y), n2(x,y) unit normal vector, derived from eta
    Kokkos::View<double**> eta;     // level set: > 0 plasma, < 0 immersed object, 0 on the surface
    Kokkos::View<double**> eps_p;   // permittivity in the eta > 0 region
    Kokkos::View<double**> eps_m;   // permittivity in the eta < 0 region
    Kokkos::View<double**> jump_a;  // jump condition [phi]_Gamma
    Kokkos::View<double**> jump_b;  // jump condition [d(phi)/dn]_Gamma
    Kokkos::View<PoissonBCPair**> poisson_bc_map;

    // Time. `step` counts time steps: 0 after initialization, k after the k-th step. While step k
    // is in progress (hooks running inside Simulation::step()), `step` already equals k and `time`
    // is still the time at the start of the step.
    double dt   = 0.0;
    double time = 0.0;
    size_t step = 0;

    // Named 2D diagnostic fields (nx, ny). Writers output every entry listed in their field set.
    std::map<std::string, Kokkos::View<double**>> diagnostics;

    /**
     * Allocate and zero-fill every field (permittivity = 1). Every species starts with
     * m = q = T = 1 and the velocity grid [0, 1]^2 until set_species() is called.
     */
    State(const Grid& grid, int nspecies, ElectronModel electron_model)
        : grid(grid),
          nspecies(nspecies),
          electron_model(electron_model),
          species("species", nspecies),
          species_names(nspecies) {
        if (nspecies < 1)
            Kokkos::abort("State: nspecies must be >= 1");
        species_h = Kokkos::create_mirror_view(species);
        for (int sp = 0; sp < nspecies; ++sp) {
            species_h(sp)     = SpeciesParams{};
            species_h(sp).dvx = species_h(sp).Lvx / grid.ncells_interior[2];
            species_h(sp).dvy = species_h(sp).Lvy / grid.ncells_interior[3];
            species_names[sp] = std::to_string(sp);
        }
        Kokkos::deep_copy(species, species_h);

        auto [nx, ny, nvx, nvy] = grid.ncells;
        f                       = Kokkos::View<double*****>("f", nx, ny, nvx, nvy, nspecies);
        n                       = Kokkos::View<double***>("n", nx, ny, nspecies);
        rho                     = Kokkos::View<double**>("rho", nx, ny);
        phi                     = Kokkos::View<double**>("phi", nx, ny);
        E                       = Kokkos::View<double***>("E", nx, ny, 2);
        normal                  = Kokkos::View<double***>("norm_vec", nx, ny, 2);
        eta                     = Kokkos::View<double**>("eta", nx, ny);
        eps_p                   = Kokkos::View<double**>("eps_p", nx, ny);
        eps_m                   = Kokkos::View<double**>("eps_m", nx, ny);
        jump_a                  = Kokkos::View<double**>("jump_a", nx, ny);
        jump_b                  = Kokkos::View<double**>("jump_b", nx, ny);
        poisson_bc_map          = Kokkos::View<PoissonBCPair**>("poisson_bc_map", nx, ny);
        // Views are zero-initialized on allocation; only the permittivity needs a non-zero default.
        Kokkos::deep_copy(eps_p, 1.0);
        Kokkos::deep_copy(eps_m, 1.0);
    }

    /**
     * Set the name, physical properties and velocity grid of species `sp`, on host and device.
     * @param v_origin velocity grid origin {vx_min, vy_min} (lower edge of the first interior cell)
     * @param v_size   velocity grid extent {Lvx, Lvy}
     */
    void set_species(int sp, const std::string& name, double m, double q, double T,
                     const Kokkos::Array<double, 2> v_origin, const Kokkos::Array<double, 2> v_size) {
        if (sp < 0 || sp >= nspecies)
            Kokkos::abort("State::set_species: species index out of range");
        SpeciesParams& p = species_h(sp);
        p.m              = m;
        p.q              = q;
        p.T              = T;
        p.vx0            = v_origin[0];
        p.vy0            = v_origin[1];
        p.Lvx            = v_size[0];
        p.Lvy            = v_size[1];
        p.dvx            = v_size[0] / grid.ncells_interior[2];
        p.dvy            = v_size[1] / grid.ncells_interior[3];
        species_names[sp] = name;
        Kokkos::deep_copy(species, species_h);
    }

    /**
     * Recompute the unit normal field from the level set `eta` (4th-order central differences).
     * Must be called whenever `eta` changes.
     */
    void update_normals() {
        auto normal             = this->normal;
        auto eta                = this->eta;
        auto [nx, ny, nvx, nvy] = grid.ncells;
        auto [dx, dy]           = grid.spacing();
        int ngc                 = grid.ngc;

        Kokkos::parallel_for(
            "update_normals", Kokkos::MDRangePolicy({ngc, ngc}, {nx - ngc, ny - ngc}),
            KOKKOS_LAMBDA(const int i, const int j) {
                double dx_eta = (-eta(i + 2, j) + 8 * eta(i + 1, j) - 8 * eta(i - 1, j) + eta(i - 2, j)) / (12 * dx);
                double dy_eta = (-eta(i, j + 2) + 8 * eta(i, j + 1) - 8 * eta(i, j - 1) + eta(i, j - 2)) / (12 * dy);
                double norm   = Kokkos::sqrt(Kokkos::pow(dx_eta, 2) + Kokkos::pow(dy_eta, 2));

                // |norm - 0| <= 1e-12 (same test as the former World::isclose(norm, 0.0))
                if (norm <= 1e-12) {
                    normal(i, j, 0) = 0.0;
                    normal(i, j, 1) = 0.0;
                } else {
                    normal(i, j, 0) = dx_eta / norm;
                    normal(i, j, 1) = dy_eta / norm;
                }
            });
    }
};
