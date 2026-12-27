#include "bc/particle.hpp"
#include "bc/potential.hpp"
#include "physics/surface_charge.hpp"
#include "simulation.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <class View>
auto host(const View& v) {
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
}

void test_particle_bc() {
    // Interior velocities are -1, 0, 1 for species 0 and 1, 2, 3 for species 1.
    State s(Grid({4, 5, 3, 3}, 2, {0, 0}, {2, 5}), 2, ElectronModel::Kinetic);
    s.set_species(0, "e", 1, -1, 1, {-1.5, -1.5}, {3, 3});
    s.set_species(1, "i", 1, 1, 1, {0.5, 0.5}, {3, 3});
    Kokkos::deep_copy(s.f, 1.0);
    bc::ZeroInflow(bc::Side::YLow).apply(s);
    bc::ZeroInflow(bc::Side::YHigh).apply(s);
    bc::ZeroInflow(bc::Side::XLow, 0).apply(s);
    bc::ZeroInflow(bc::Side::XHigh, 0).apply(s);
    auto f = host(s.f);
    check(f(3, 0, 2, 4, 0) == 0 && f(3, 1, 2, 3, 0) == 1 && f(3, 1, 2, 2, 0) == 1, "bottom inflow");
    check(f(3, 1, 2, 2, 1) == 0 && f(3, 8, 2, 2, 1) == 1 && f(3, 7, 2, 2, 0) == 0, "species velocities");
    check(f(1, 3, 4, 2, 0) == 0 && f(1, 3, 4, 2, 1) == 1 && f(6, 3, 2, 2, 0) == 0, "x inflow");
    check(f(3, 2, 2, 4, 0) == 1 && f(3, 0, 2, 5, 0) == 1, "interior and velocity ghosts");

    auto eta = host(s.eta);
    auto normal = host(s.normal);
    eta(3, 3) = -1;
    for (int i : {3, 4}) {
        normal(i, 3, 0) = -0.6;
        normal(i, 3, 1) = 0.8;
    }
    Kokkos::deep_copy(s.eta, eta);
    Kokkos::deep_copy(s.normal, normal);
    bc::AbsorbingWall(0).apply(s);
    f = host(s.f);
    check(f(3, 3, 2, 3, 0) == 0 && f(3, 3, 4, 3, 0) == 1 && f(3, 3, 3, 3, 0) == 1, "wall direction");
    check(f(3, 3, 3, 4, 1) == 1 && f(4, 3, 3, 4, 0) == 1, "wall species and eta mask");
    bc::AbsorbingWall().apply(s);
    check(host(s.f)(3, 3, 3, 4, 1) == 0, "wall all species");

    Kokkos::View<double****> profile("top", 8, 2, 7, 7);
    auto p = host(profile);
    p(2, 0, 2, 2) = 4;
    p(5, 1, 3, 4) = 7;
    Kokkos::deep_copy(profile, p);
    bc::PrescribedInflow inflow(bc::Side::YHigh, 1, profile);
    inflow.apply(s);
    check(host(s.f)(2, 7, 2, 2, 1) == 4, "default scale");
    inflow.set_scale(0.5);
    inflow.apply(s);
    bc::Periodic(0).apply(s);
    f = host(s.f);
    check(f(2, 7, 2, 2, 1) == 2 && f(5, 8, 3, 4, 1) == 3.5, "scaled profile");
    check(f(5, 8, 3, 4, 0) == 1 && f(5, 8, 3, 5, 1) == 1, "profile species and velocity ghosts");
    check(f(6, 7, 2, 2, 1) == 2 && f(1, 8, 3, 4, 1) == 3.5, "periodic x corners");
    bc::Periodic(1).apply(s);
    f = host(s.f);
    check(f(2, 7, 2, 2, 1) == 1 && f(3, 0, 2, 4, 0) == 1, "periodic y");
    try {
        bc::PrescribedInflow(bc::Side::XLow, 0, profile).apply(s);
        throw std::runtime_error("accepted mismatched profile");
    } catch (const std::invalid_argument&) {
    }
}

void test_electron_inflow_scale() {
    State s(Grid({4, 5, 3, 3}, 2, {0, 0}, {2, 5}), 2, ElectronModel::Kinetic);
    Kokkos::deep_copy(s.f, 7.0);
    Kokkos::View<double****> profile("electrons", 8, 2, 7, 7);
    Kokkos::deep_copy(profile, 2.0);
    bc::PrescribedInflow top(bc::Side::YHigh, 0, profile);
    bc::ElectronInflowScale scale(bc::Side::YHigh, 0, 1);

    // Before the first solve n is zero and the initial ghost potential is nonzero.
    auto phi = host(s.phi);
    phi(2, 8) = Kokkos::log(0.5);
    Kokkos::deep_copy(s.phi, phi);
    top.apply(s);
    scale.apply(s);
    auto f = host(s.f);
    check(Kokkos::abs(f(2, 8, 3, 3, 0) - 1.0) < 1e-12 && f(2, 7, 3, 3, 0) == 2, "initial electron potential");

    auto n = host(s.n);
    n(2, 6, 0) = 2;
    n(2, 6, 1) = 3;
    n(3, 6, 0) = 4;
    n(3, 6, 1) = 1;
    n(4, 6, 1) = 1;
    Kokkos::deep_copy(s.n, n);
    Kokkos::deep_copy(s.phi, 0.0);
    top.apply(s);
    scale.apply(s);
    f = host(s.f);
    check(f(2, 8, 2, 2, 0) == 3 && f(3, 7, 4, 4, 0) == 0.5, "column-wise density ratio");
    check(f(4, 7, 2, 2, 0) == 2, "empty electron column");
    check(f(2, 6, 2, 2, 0) == 7 && f(2, 7, 1, 2, 0) == 7 && f(2, 7, 2, 2, 1) == 7,
          "leave interior, velocity ghosts and ions unchanged");

    bc::ElectronInflowScale(bc::Side::XLow, 0, 1).apply(s);
    check(host(s.f)(0, 6, 3, 3, 0) == 10.5, "left boundary samples the first interior column");
}

void test_narrow_periodic_grid() {
    State s(Grid({1, 2, 2, 2}, 3, {0, 0}, {1, 2}), 1, ElectronModel::Kinetic);
    auto f = host(s.f);
    f(3, 3, 0, 0, 0) = 1;
    f(3, 4, 0, 0, 0) = 2;
    Kokkos::deep_copy(s.f, f);
    bc::Periodic(0).apply(s);
    bc::Periodic(1).apply(s);
    f = host(s.f);
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 8; ++j)
            check(f(i, j, 0, 0, 0) == (j % 2 ? 1 : 2), "wrap from interior across multiple periods");
}

void test_potential_bc() {
    State s(Grid({4, 5, 3, 3}, 2, {0, 0}, {2, 5}), 1, ElectronModel::Kinetic);
    auto eta = host(s.eta);
    eta(3, 3) = 1;
    Kokkos::deep_copy(s.eta, eta);
    bc::PotentialBC bc_map({{Periodic}, {Periodic}, {Neumann, 2}, {Dirichlet, 3}, true, -4});
    bc_map.apply(s);
    auto map = host(s.poisson_bc_map);
    check(map(0, 0).type == Periodic && map(7, 8).type == Periodic, "x wins at corners");
    check(map(3, 1).type == Neumann && map(3, 1).val == 2, "bottom wins over object");
    check(map(3, 7).type == Dirichlet && map(3, 7).val == 3, "top wins over object");
    check(map(2, 2).type == Dirichlet && map(2, 2).val == -4 && map(3, 3).type == None, "object mask");
    bc_map.set_object_value(-5);
    bc_map.apply(s);
    check(host(s.poisson_bc_map)(2, 2).val == -5, "updated object potential");
    bc::PotentialBC({}).apply(s);
    check(host(s.poisson_bc_map)(2, 2).type == None, "clear old object BC");
}

void test_compute_diagnostics() {
    Simulation sim(Grid({4, 5, 4, 4}, 3, {0, 0}, {4, 5}), 1, ElectronModel::Kinetic);
    auto& state = sim.state();
    state.dt = 0.125;
    Kokkos::deep_copy(state.eta, 1.0);
    int calls = 0;
    sim.add_hook(Stage::Diagnostics, make_hook([&](State& s) {
        ++calls;
        s.diagnostics["sample"] = Kokkos::View<double**>("sample", s.grid.ncells[0], s.grid.ncells[1]);
        Kokkos::deep_copy(s.diagnostics.at("sample"), s.time);
    }));
    sim.add_hook(Stage::Diagnostics, make_hook([](State& s) {
        check(host(s.diagnostics.at("sample"))(3, 3) == s.time, "diagnostics run in registration order");
    }));

    sim.initialize();
    check(calls == 0, "initialization does not compute diagnostics");
    sim.compute_diagnostics();
    check(calls == 1 && state.step == 0 && state.time == 0, "initial diagnostics");
    sim.advance(2);
    check(calls == 1 && host(state.diagnostics.at("sample"))(3, 3) == 0, "diagnostics are on demand");
    sim.compute_diagnostics();
    check(calls == 2 && state.step == 2 && state.time == 0.25, "refresh diagnostics without advancing");
}

void test_surface_charge() {
    Simulation sim(Grid({4, 8, 4, 4}, 3, {0, 0}, {10, 8}), 2, ElectronModel::Kinetic);
    auto& s = sim.state();
    auto ids = host(s.object_id);
    check(ids.extent(0) == s.eta.extent(0) && ids.extent(1) == s.eta.extent(1), "object map shape");
    for (int i = 0; i < ids.extent_int(0); ++i)
        for (int j = 0; j < ids.extent_int(1); ++j)
            check(ids(i, j) == 0, "object map defaults to zero including ghosts");
    s.dt = 0.125;
    s.set_species(0, "e", 1, -1, 1, {-3, -2}, {6, 4});
    s.set_species(1, "i", 1, 1, 1, {-2, -4}, {4, 8});
    auto eta = host(s.eta);
    for (int i = 0; i < eta.extent_int(0); ++i)
        for (int j = 0; j < eta.extent_int(1); ++j)
            eta(i, j) = j - 4;
    Kokkos::deep_copy(s.eta, eta);
    Kokkos::deep_copy(s.f, 1.0);
    Kokkos::deep_copy(s.jump_a, 1.0);
    // Supply a known distribution at StepEnd, independent of the transport scheme.
    sim.add_hook(Stage::StepBegin, make_hook([](State& s) { Kokkos::deep_copy(s.f, 0.0); }));
    sim.add_hook(Stage::StepEnd, make_hook([](State& s) { Kokkos::deep_copy(s.f, 1.0); }));
    auto charge = std::make_shared<SurfaceCharge>(-3.0);
    auto publish = charge->jump_conditions();
    sim.add_hook(Stage::StepEnd, charge);
    sim.add_hook(Stage::JumpConditions, publish);
    sim.initialize();
    check(charge->sigma() == -3 && host(s.jump_a)(3, 5) == 0 && host(s.jump_b)(3, 5) == 3, "initial jump");
    // Per unit length the ions contribute 4*(3+1)*2, electrons -4*(1.5+0.5)*1.5.
    // The integrated current is 200 over Lx=10, so each step adds 2.5 to sigma.
    sim.step();
    check(charge->sigma() == -0.5 && host(s.jump_b)(3, 5) == 3, "accumulate only at StepEnd");
    sim.step();
    check(charge->sigma() == 2 && host(s.jump_b)(3, 5) == 0.5, "publish on the next solve");
    publish->apply(s);
    publish->apply(s);
    check(charge->sigma() == 2 && host(s.jump_b)(3, 5) == -2, "publication does not accumulate charge");

    // Exclude the interface row from both current collection and jump publication.
    for (int i = 0; i < ids.extent_int(0); ++i)
        ids(i, 5) = 1;
    Kokkos::deep_copy(s.object_id, ids);
    Kokkos::deep_copy(s.jump_a, 1.0);
    Kokkos::deep_copy(s.jump_b, 7.0);
    charge->apply(s);
    publish->apply(s);
    check(charge->sigma() == 2, "ignore current from other objects");
    check(host(s.jump_a)(3, 5) == 1 && host(s.jump_b)(3, 5) == 7, "preserve other objects' jumps");
    check(host(s.jump_a)(0, 0) == 0 && host(s.jump_b)(0, 0) == -2, "publish to object zero ghosts");
}

void test_dielectric_charge() {
    State s(Grid({6, 6, 2, 2}, 2, {0, 0}, {6, 6}), 1, ElectronModel::Kinetic);
    s.deposited = DielectricCharge::Field("dq", 10, 10);
    DielectricCharge::Field area("area", 10, 10);
    auto weights = host(area);
    weights(3, 3) = 1.;
    weights(4, 3) = 3.;
    Kokkos::deep_copy(area, weights);
    for (bool uniform : {false, true}) {
        DielectricCharge charge(0, area, 4., 2., uniform);
        auto dq = host(s.deposited);
        dq(3, 3) = -1.;
        dq(4, 3) = 9.;
        Kokkos::deep_copy(s.deposited, dq);
        for (int k = 0; k < 3; ++k) {
            bc::AbsorbingWall().apply(s);
            charge.publish(s);
        }
        check(host(s.jump_b)(3, 3) == -2., "BC refresh must not deposit");
        charge.apply(s);
        charge.apply(s); // no more transport
        charge.publish(s);
        auto sigma = host(charge.density());
        check(sigma(3, 3) == (uniform ? 4. : 1.), "area-weighted density");
        check(sigma(3, 3) + 3.*sigma(4, 3) == 16., "conserve signed net charge");
        check(host(s.jump_b)(4, 4) == -sigma(4, 3), "extend jump across cut edge");
    }
}
} // namespace

int main(int argc, char** argv) {
    Kokkos::ScopeGuard guard(argc, argv);
    try {
        test_particle_bc();
        test_electron_inflow_scale();
        test_narrow_periodic_grid();
        test_potential_bc();
        test_compute_diagnostics();
        test_surface_charge();
        test_dielectric_charge();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
