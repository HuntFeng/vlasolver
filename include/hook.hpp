#pragma once
#include "state.hpp"
#include <functional>
#include <memory>
#include <string>

/**
 * Points in the simulation where hooks run. Each stage runs once per occurrence; there is no
 * hidden per-iteration call.
 */
enum class Stage {
    Setup,          // once in Simulation::initialize(): geometry, permittivity, initial f/phi
    ParticleBC,     // after every PFC sub-step, before the IB extrapolation (3x per step)
    PotentialBC,    // once before each field solve: fill state.poisson_bc_map
    JumpConditions, // once before each field solve: fill state.jump_a / jump_b
    StepBegin,      // once at the start of Simulation::step(), after `step` is incremented
    StepEnd,        // once at the end of Simulation::step(), after the final charge density
    Diagnostics,    // fill state.diagnostics on demand in Simulation::compute_diagnostics()
};

/**
 * User code plugged into a Simulation at a Stage. Hooks within one stage run in registration
 * order, so in overlapping cells the last registered hook wins.
 *
 * GPU rule: a Hook has a vtable, so never use KOKKOS_CLASS_LAMBDA (which copies *this to the
 * device) inside apply(). Copy the Views and values you need into locals and use KOKKOS_LAMBDA.
 */
class Hook {
  public:
    virtual ~Hook() = default;

    /** Runs on the host; implementations launch Kokkos kernels. */
    virtual void apply(State& s) = 0;

    /** Called once from Simulation::initialize() before any stage runs, e.g. to allocate Views. */
    virtual void setup(State& /*s*/);

    virtual std::string name() const;
};

/** Hook that calls a host function. Used to plug existing callables (e.g. legacy World methods). */
class FunctionHook : public Hook {
  public:
    explicit FunctionHook(std::function<void(State&)> fn, std::string name = "function_hook");

    void apply(State& s) override;
    std::string name() const override;

  private:
    std::function<void(State&)> fn_;
    std::string name_;
};

std::shared_ptr<Hook> make_hook(std::function<void(State&)> fn, std::string name = "function_hook");
