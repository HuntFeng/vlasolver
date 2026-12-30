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
    Kokkos::View<int**> object_id;  // nearest immersed object
    Kokkos::View<double**> deposited; // signed charge crossing into each solid cell during spatial transport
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
    State(const Grid& grid, int nspecies, ElectronModel electron_model);

    /**
     * Set the name, physical properties and velocity grid of species `sp`, on host and device.
     * @param v_origin velocity grid origin {vx_min, vy_min} (lower edge of the first interior cell)
     * @param v_size   velocity grid extent {Lvx, Lvy}
     */
    void set_species(int sp, const std::string& name, double m, double q, double T,
                     const Kokkos::Array<double, 2> v_origin, const Kokkos::Array<double, 2> v_size);

    /**
     * Recompute the unit normal field from the level set `eta` (4th-order central differences).
     * Must be called whenever `eta` changes.
     */
    void update_normals();
};
