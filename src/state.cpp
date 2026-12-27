#include "state.hpp"

State::State(const Grid& grid, int nspecies, ElectronModel electron_model)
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
    object_id               = Kokkos::View<int**>("object_id", nx, ny);
    eps_p                   = Kokkos::View<double**>("eps_p", nx, ny);
    eps_m                   = Kokkos::View<double**>("eps_m", nx, ny);
    jump_a                  = Kokkos::View<double**>("jump_a", nx, ny);
    jump_b                  = Kokkos::View<double**>("jump_b", nx, ny);
    poisson_bc_map          = Kokkos::View<PoissonBCPair**>("poisson_bc_map", nx, ny);
    // Views are zero-initialized on allocation; only the permittivity needs a non-zero default.
    Kokkos::deep_copy(eps_p, 1.0);
    Kokkos::deep_copy(eps_m, 1.0);
}

void State::set_species(int sp, const std::string& name, double m, double q, double T,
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

void State::update_normals() {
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
