#pragma once
#include <Kokkos_Core.hpp>

enum PoissonBCType {
    Dirichlet,
    Neumann,
    Periodic,
    Symmetric, // mirror ghost: phi equals its image across every domain edge the ghost cell lies beyond
    None,
};

struct PoissonBCPair {
    PoissonBCType type;
    double val;

    KOKKOS_INLINE_FUNCTION
    PoissonBCPair()
        : type(PoissonBCType::None),
          val(0.0) {}

    KOKKOS_INLINE_FUNCTION
    PoissonBCPair(PoissonBCType t)
        : type(t),
          val(0.0) {}

    KOKKOS_INLINE_FUNCTION
    PoissonBCPair(PoissonBCType t, double v)
        : type(t),
          val(v) {}
};

struct State;

/**
 * Field solver interface: given state.rho, compute state.phi and state.E.
 *
 * Contract: state.poisson_bc_map, state.jump_a and state.jump_b are already filled when solve()
 * is called (Simulation runs the Stage::PotentialBC and Stage::JumpConditions hooks once before
 * each solve). The solver only reads them; it never calls back into user code.
 *
 * GPU rule: this class has a vtable, so subclasses must not use KOKKOS_CLASS_LAMBDA. Each solver
 * keeps its numerics in a non-polymorphic implementation class and owns it.
 */
class PoissonSolverBase {
  public:
    virtual ~PoissonSolverBase() = default;

    /**
     * Bind to `s` and allocate scratch space. Called once from Simulation::initialize(), after
     * eta, the normals and the permittivity are final and before the first solve(). solve() and
     * compute_electric_field() must be given the same State.
     */
    virtual void setup(State& s) = 0;

    /** Solve for s.phi from s.rho, s.poisson_bc_map, s.jump_a and s.jump_b. */
    virtual void solve(State& s) = 0;

    /** Fill s.E from s.phi (and the jump conditions at cut cells). */
    virtual void compute_electric_field(State& s) = 0;
};
