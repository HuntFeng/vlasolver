#pragma once
#include "state.hpp"
#include <Kokkos_Core.hpp>

/**
 * Legacy CRTP world: a State plus the user callbacks of the C++ examples.
 * Being replaced by Simulation + hooks; kept so the unported examples keep working.
 * @tparam WorldType    the derived World type (CRTP)
 */
template <typename WorldType>
struct World : State {
    // simulation time control (dt, step and time live in State)
    double total_time  = 1.0; // total simulation time
    size_t total_steps = 1;   // number of total steps
    size_t diag_steps  = 1;   // number of steps between diagnostics

    // NOTE: construct_normal_field() reads the surface field `eta`, so the derived
    // World must fill `eta` (via construct_surface()) and then call
    // construct_normal_field() from its own constructor.
    World(const Grid& grid, int nspecies, ElectronModel electron_model)
        : State(grid, nspecies, electron_model) {}

    KOKKOS_INLINE_FUNCTION
    bool isclose(double val1, double val2, double rtol = 1e-12, double atol = 1e-12) const {
        return Kokkos::abs(val1 - val2) <= atol + rtol * Kokkos::abs(val2);
    }

    void construct_normal_field() { this->update_normals(); }

    /**
     * Fill the surface field `eta`.
     * eta(i,j) = S(x,y), the signed value of the immersed boundary expression.
     * S = 0 is the surface of the immersed boundary.
     * S < 0 is the exterior of the computational domain (interior of the immersed object).
     * S > 0 is the interior of the computational domain (exterior of the immersed object).
     * Must be filled over the full domain (including ghost cells).
     * This function will be called by the derived World constructor.
     */
    void construct_surface() { static_cast<WorldType*>(this)->construct_surface(); }

    /**
     * Fill the permittivity field `eps` as a function of spatial coordinate.
     * Must be filled over the full domain (including ghost cells).
     * This function will be called by the derived World constructor.
     */
    void construct_permittivity() { static_cast<WorldType*>(this)->construct_permittivity(); }

    /**
     * Fill the Poisson jump condition fields `jump_a` ([phi]_Gamma) and
     * `jump_b` ([d(phi)/dn]_Gamma) over the full domain.
     * Because this is a host method filling fields, it has full access to all
     * World/derived state, so time-dependent jump conditions are straightforward.
     * This function will be called by the Poisson solver before each solve.
     */
    void poisson_jump_conditions() { static_cast<WorldType*>(this)->poisson_jump_conditions(); }

    /**
     * Fill the entries of `diagnostics` from the current state. Called before each output
     * (legacy::run() registers it as a Stage::Diagnostics hook). Default: nothing to compute; a derived World shadows this to provide its diagnostics.
     */
    void compute_diagnostics() {}

    /**
     * Initialize the particle distribution function.
     * This function will be called by legacy::run() as a hook
     */
    void initialize_distribution() { static_cast<WorldType*>(this)->initialize_distribution(); };

    /**
     * Boundary conditions for the particle distribution function.
     * This function will be called by legacy::run() as a hook
     */
    void particle_boundary_conditions() { static_cast<WorldType*>(this)->particle_boundary_conditions(); };

    /**
     * Apply boundary conditions to the potential field.
     * This function will be called by Poisson solver
     */
    void potential_boundary_conditions() { static_cast<WorldType*>(this)->potential_boundary_conditions(); };
};
