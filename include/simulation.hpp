#pragma once
#include "hook.hpp"
#include "poisson.hpp"
#include "state.hpp"
#include "vlasov.hpp"
#include "writer.hpp"
#include <Kokkos_Core.hpp>
#include <cstddef>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

/**
 * The generic simulation: a State, the Vlasov numerics, a field solver and the hooks. This is the
 * single place where the order of operations (the Strang splitting) lives.
 *
 * Usage: construct, fill the State (eta, eps, f, species), register hooks and the Poisson solver,
 * then initialize() once, then step()/advance() and write() as often as needed.
 */
class Simulation {
  public:
    /** Owns a new zero-filled State. */
    Simulation(const Grid& grid, int nspecies, ElectronModel electron_model)
        : owned_(std::make_unique<State>(grid, nspecies, electron_model)),
          state_(*owned_),
          vlasov_(state_) {}

    /** Uses an existing State (e.g. a legacy World), which must outlive the Simulation. */
    explicit Simulation(State& state)
        : state_(state),
          vlasov_(state_) {}

    Simulation(const Simulation&)            = delete;
    Simulation& operator=(const Simulation&) = delete;

    State& state() { return state_; }
    const State& state() const { return state_; }

    void add_hook(Stage stage, std::shared_ptr<Hook> hook) { hooks_[stage].push_back(std::move(hook)); }

    /**
     * Set the Poisson solver: given rho, poisson_bc_map and jump_a/jump_b, it computes phi and E.
     * Without one, phi and E are left unchanged (e.g. a prescribed field). Set it before
     * initialize(), which calls its setup().
     */
    void set_poisson_solver(std::shared_ptr<PoissonSolverBase> solver) { poisson_ = std::move(solver); }

    /**
     * Run once after the State has been filled and the hooks registered: Setup hooks, normals and
     * ghost-cell reconstruction from eta, Poisson solver setup, particle BCs, charge density and the
     * first field solve.
     * Leaves `step` and `time` unchanged.
     */
    void initialize() {
        for (auto& [stage, list] : hooks_)
            for (auto& h : list)
                h->setup(state_);
        run(Stage::Setup);
        state_.update_normals();             // eta may have been set in Setup
        vlasov_.build_ghost_reconstruction(); // depends on eta, so must come after
        if (poisson_)
            poisson_->setup(state_);          // reads eta, the normals and eps_p/eps_m
        apply_particle_bc();
        vlasov_.compute_charge_density();
        solve_fields();
        initialized_ = true;
    }

    /**
     * One Strang-split step of size state.dt. `step` is incremented first, so hooks inside step k
     * see step == k; `time` is advanced at the end.
     */
    void step() {
        if (!initialized_)
            Kokkos::abort("Simulation::step: call initialize() first");
        state_.step += 1;
        run(Stage::StepBegin);
        const double dt = state_.dt;

        vlasov_.space_update(dt / 2.0);
        apply_particle_bc();
        vlasov_.compute_charge_density();
        solve_fields();

        vlasov_.velocity_update(dt);
        apply_particle_bc();

        vlasov_.space_update(dt / 2.0);
        apply_particle_bc();
        vlasov_.compute_charge_density();

        state_.time += dt;
        run(Stage::StepEnd);
    }

    void advance(size_t nsteps) {
        for (size_t k = 0; k < nsteps; ++k)
            step();
    }

    /** Run the Diagnostics hooks, then write `fields` of the State to the HDF5 file `path`. */
    void write(const std::string& path, const std::set<std::string>& fields) {
        run(Stage::Diagnostics);
        Writer::write(state_, path, fields);
    }

  private:
    void run(Stage s) {
        auto it = hooks_.find(s);
        if (it == hooks_.end())
            return;
        for (auto& h : it->second)
            h->apply(state_);
    }

    void apply_particle_bc() {
        run(Stage::ParticleBC);
        vlasov_.extrapolate_ib();
    }

    /** PotentialBC and JumpConditions hooks run exactly once per solve, before the solver. */
    void solve_fields() {
        run(Stage::PotentialBC);
        run(Stage::JumpConditions);
        if (poisson_) {
            poisson_->solve(state_);
            poisson_->compute_electric_field(state_);
        }
    }

    std::unique_ptr<State> owned_; // set only when the Simulation owns its State
    State& state_;
    Vlasolver vlasov_;             // owns flux/flux_1st/df and the ghost-cell tables
    std::shared_ptr<PoissonSolverBase> poisson_;
    std::map<Stage, std::vector<std::shared_ptr<Hook>>> hooks_;
    bool initialized_ = false;
};
