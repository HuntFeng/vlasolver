#pragma once
#include "hook.hpp"
#include "poisson.hpp"
#include "state.hpp"
#include "vlasov.hpp"
#include <cstddef>
#include <map>
#include <memory>
#include <vector>

/**
 * The generic simulation: a State, the Vlasov numerics, a field solver and the hooks. This is the
 * single place where the order of operations (the Strang splitting) lives.
 *
 * Usage: construct, fill the State (eta, eps, f, species), register hooks and the Poisson solver,
 * then initialize() once, then step()/advance() and compute_diagnostics() as needed.
 */
class Simulation {
  public:
    /** Name of the compiled Kokkos execution space. Safe before initialization. */
    static const char* backend();

    /** Owns a new zero-filled State. */
    Simulation(const Grid& grid, int nspecies, ElectronModel electron_model);

    /** Uses an existing State (e.g. a legacy World), which must outlive the Simulation. */
    explicit Simulation(State& state);

    Simulation(const Simulation&)            = delete;
    Simulation& operator=(const Simulation&) = delete;

    State& state();
    const State& state() const;

    void add_hook(Stage stage, std::shared_ptr<Hook> hook);

    /**
     * Set the Poisson solver: given rho, poisson_bc_map and jump_a/jump_b, it computes phi and E.
     * Without one, phi and E are left unchanged (e.g. a prescribed field). Set it before
     * initialize(), which calls its setup().
     */
    void set_poisson_solver(std::shared_ptr<PoissonSolverBase> solver);

    /**
     * Run once after the State has been filled and the hooks registered: Setup hooks, normals and
     * ghost-cell reconstruction from eta, Poisson solver setup, particle BCs, charge density and the
     * first field solve.
     * Leaves `step` and `time` unchanged.
     */
    void initialize();
    bool initialized() const { return initialized_; }

    /**
     * One Strang-split step of size state.dt. `step` is incremented first, so hooks inside step k
     * see step == k; `time` is advanced at the end.
     */
    void step();

    void advance(size_t nsteps);

    /** Run the Diagnostics hooks in registration order to refresh derived fields in State. */
    void compute_diagnostics();

  private:
    void run(Stage s);

    void apply_particle_bc();

    /** PotentialBC and JumpConditions hooks run exactly once per solve, before the solver. */
    void solve_fields();

    std::unique_ptr<State> owned_; // set only when the Simulation owns its State
    State& state_;
    Vlasolver vlasov_;             // owns flux/flux_1st/df and the ghost-cell tables
    std::shared_ptr<PoissonSolverBase> poisson_;
    std::map<Stage, std::vector<std::shared_ptr<Hook>>> hooks_;
    bool initialized_ = false;
};
