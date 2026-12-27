#include "simulation.hpp"
#include <utility>

const char* Simulation::backend() { return Kokkos::DefaultExecutionSpace::name(); }

Simulation::Simulation(const Grid& grid, int nspecies, ElectronModel electron_model)
    : owned_(std::make_unique<State>(grid, nspecies, electron_model)),
      state_(*owned_),
      vlasov_(state_) {}

Simulation::Simulation(State& state)
    : state_(state),
      vlasov_(state_) {}

State& Simulation::state() { return state_; }

const State& Simulation::state() const { return state_; }

void Simulation::add_hook(Stage stage, std::shared_ptr<Hook> hook) { hooks_[stage].push_back(std::move(hook)); }

void Simulation::set_poisson_solver(std::shared_ptr<PoissonSolverBase> solver) { poisson_ = std::move(solver); }

void Simulation::initialize() {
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

void Simulation::step() {
    if (!initialized_)
        Kokkos::abort("Simulation::step: call initialize() first");
    state_.step += 1;
    run(Stage::StepBegin);
    const double dt = state_.dt;

    vlasov_.space_update(dt / 2.0);
    run(Stage::AfterTransport);
    apply_particle_bc();
    vlasov_.compute_charge_density();
    solve_fields();

    vlasov_.velocity_update(dt);
    apply_particle_bc();

    vlasov_.space_update(dt / 2.0);
    run(Stage::AfterTransport);
    apply_particle_bc();
    vlasov_.compute_charge_density();

    state_.time += dt;
    run(Stage::StepEnd);
}

void Simulation::advance(size_t nsteps) {
    for (size_t k = 0; k < nsteps; ++k)
        step();
}

void Simulation::compute_diagnostics() { run(Stage::Diagnostics); }

void Simulation::run(Stage s) {
    auto it = hooks_.find(s);
    if (it == hooks_.end())
        return;
    for (auto& h : it->second)
        h->apply(state_);
}

void Simulation::apply_particle_bc() {
    run(Stage::ParticleBC);
    vlasov_.extrapolate_ib();
}

void Simulation::solve_fields() {
    run(Stage::PotentialBC);
    run(Stage::JumpConditions);
    if (poisson_) {
        poisson_->solve(state_);
        poisson_->compute_electric_field(state_);
    }
}
