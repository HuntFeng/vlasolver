#include "common.hpp"
#include "bc/particle.hpp"
#include "bc/potential.hpp"
#include "physics/surface_charge.hpp"
#include "physics/cylinder.hpp"
#include "poisson_1st_order.hpp"
#include "poisson_2nd_order.hpp"
#include "simulation.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <array>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace nb = nanobind;
using namespace nb::literals;

namespace {
// A Python name may outlive its session. Keep Kokkos alive until the last
// allocation (including a standalone inflow profile) has been destroyed.
struct Runtime {
    Runtime() { Kokkos::initialize(); }
    ~Runtime() { Kokkos::finalize(); }
};
std::shared_ptr<Runtime> runtime;
} // namespace

namespace bindings {
void require_runtime() {
    if (!runtime)
        throw std::runtime_error("Call initialize() or enter a session() first");
}
std::shared_ptr<void> runtime_lease() { return runtime; }
} // namespace bindings

namespace {
void require_runtime() {
    if (!runtime)
        throw std::runtime_error("Call initialize() or enter a session() first");
}

template <class T, class... Args>
std::shared_ptr<T> managed(Args&&... args) {
    require_runtime();
    return {new T(std::forward<Args>(args)...), [lease = runtime](T* p) { delete p; }};
}

using Pair = std::array<double, 2>;
using Counts = std::array<int, 4>;
using Input = nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu>;

// Input also accepts generic buffers. Restrict field setters to NumPy arrays.
struct NumpyFields {
    static void precall(PyObject** args, size_t count, nb::detail::cleanup_list*) {
        auto ndarray = nb::module_::import_("numpy").attr("ndarray");
        for (size_t i = 1; i < count; ++i)
            if (!nb::isinstance(nb::handle(args[i]), ndarray))
                throw nb::type_error("Expected a NumPy array");
    }
    static void postcall(PyObject**, size_t, PyObject*) {}
};

template <class View, class Scalar, size_t... I>
auto host_array(Scalar* data, const View& v, std::index_sequence<I...>) {
    using Data = std::conditional_t<std::is_const_v<Scalar>, typename View::const_data_type,
                                    typename View::non_const_data_type>;
    using Host = Kokkos::View<Data, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    return Host(data, v.extent(I)...);
}

template <class View>
void validate_shape(View v, Input a) {
    if (a.ndim() != v.rank())
        throw nb::value_error("Wrong array rank");
    for (size_t d = 0; d < a.ndim(); ++d)
        if (a.shape(d) != v.extent(d))
            throw nb::value_error("Array shape must include ghost cells");
}

// Kokkos can convert layouts and gather strided species slices when both
// views are accessible. Stage just the requested slice on discrete GPUs.
template <class View>
void copy_in(View v, Input a) {
    validate_shape(v, a);
    auto h = host_array(a.data(), v, std::make_index_sequence<View::rank()>{});
    if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename View::memory_space>::accessible)
        Kokkos::deep_copy(v, h);
    else {
        auto tmp = Kokkos::create_mirror_view_and_copy(typename View::memory_space{}, h);
        Kokkos::deep_copy(v, tmp);
    }
}

template <class View>
nb::object copy_out(View v) {
    std::array<size_t, View::rank()> shape;
    for (size_t d = 0; d < shape.size(); ++d)
        shape[d] = v.extent(d);
    auto result = nb::module_::import_("numpy").attr("empty")(shape, "float64");
    auto a = nb::cast<nb::ndarray<nb::numpy, double, nb::c_contig>>(result);
    auto h = host_array(a.data(), v, std::make_index_sequence<View::rank()>{});
    if constexpr (Kokkos::SpaceAccessibility<Kokkos::HostSpace, typename View::memory_space>::accessible)
        Kokkos::deep_copy(h, v);
    else {
        auto tmp = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, typename View::memory_space{}, h);
        Kokkos::deep_copy(tmp, v);
        Kokkos::deep_copy(h, tmp);
    }
    return result;
}

int checked_species(const State& s, int sp) {
    if (sp < 0 || sp >= s.nspecies)
        throw nb::index_error("Species index out of range");
    return sp;
}

auto distribution(State& s, int sp) {
    return Kokkos::subview(s.f, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL, checked_species(s, sp));
}

// A solver binds its scratch to one State. Create a fresh solver per registration.
struct Solver {
    std::function<std::shared_ptr<PoissonSolverBase>()> make;
};

bc::Side side(const std::string& name) {
    if (name == "x_low") return bc::Side::XLow;
    if (name == "x_high") return bc::Side::XHigh;
    if (name == "y_low") return bc::Side::YLow;
    if (name == "y_high") return bc::Side::YHigh;
    throw nb::value_error("Expected x_low, x_high, y_low or y_high");
}

void bind_hooks(nb::module_& m) {
    nb::class_<Hook>(m, "Hook");
    nb::class_<bc::ZeroInflow, Hook>(m, "ZeroInflow")
        .def(nb::new_([](std::string edge, int sp) { return new bc::ZeroInflow(side(edge), sp); }),
             "side"_a, "species"_a = -1);
    nb::class_<bc::ReflectingY, Hook>(m, "ReflectingY").def(nb::init<>());
    nb::class_<bc::Periodic, Hook>(m, "Periodic").def(nb::init<int>(), "axis"_a);
    nb::class_<bc::AbsorbingWall, Hook>(m, "AbsorbingWall")
        .def(nb::init<int>(), nb::kw_only(), "species"_a = -1);
    nb::class_<bc::PrescribedInflow, Hook>(m, "PrescribedInflow")
        .def(nb::new_([](std::string edge, int sp, Input a) {
            require_runtime();
            if (a.ndim() != 4)
                throw nb::value_error("Expected a 4D ghost slab");
            Kokkos::View<double****> profile("profile", a.shape(0), a.shape(1), a.shape(2), a.shape(3));
            copy_in(profile, a);
            return managed<bc::PrescribedInflow>(side(edge), sp, profile);
        }), "side"_a, "species"_a, "f"_a)
        .def("set_scale", &bc::PrescribedInflow::set_scale);
    nb::class_<bc::ElectronInflowScale, Hook>(m, "ElectronInflowScale")
        .def(nb::new_([](std::string edge, int e, int i, bool cutoff) {
            return new bc::ElectronInflowScale(side(edge), e, i, cutoff);
        }), "side"_a, "electron"_a, "ion"_a, "wall_cutoff"_a = false);
    nb::enum_<PoissonBCType>(m, "Boundary")
        .value("dirichlet", Dirichlet).value("neumann", Neumann)
        .value("periodic", Periodic).value("symmetric", Symmetric);
    m.attr("_interior") = int(None);
    nb::class_<PoissonBCPair>(m, "BoundaryValue").def(nb::init<PoissonBCType, double>());
    nb::class_<bc::PotentialBC, Hook>(m, "PotentialBC")
        .def(nb::new_([](PoissonBCPair xl, PoissonBCPair xh, PoissonBCPair yl, PoissonBCPair yh,
                         bool fixed, double value, bool bottom) {
            return new bc::PotentialBC({xl, xh, yl, yh, fixed, value, bottom});
        }))
        .def("set_object_value", &bc::PotentialBC::set_object_value);
    nb::class_<CylinderCharge, Hook>(m, "CylinderCharge")
        .def(nb::new_([](double radius, double sigma, int bins) {
            return managed<CylinderCharge>(radius, sigma, bins);
        }), nb::kw_only(), "radius"_a, "sigma0"_a, "bins"_a = 8);
    nb::class_<SurfaceCharge, Hook>(m, "SurfaceCharge")
        .def(nb::init<double>(), nb::kw_only(), "sigma0"_a)
        .def_prop_ro("value", &SurfaceCharge::sigma);
    nb::class_<Solver>(m, "PoissonSolver")
        .def("solve_dirichlet", [](const Solver& config, const Grid& grid, Input eta, double plus,
                                   double minus, Input rho, Input boundary, Input jump, Input flux) {
            require_runtime();
            const int g = grid.ngc;
            if (g < 3)
                throw nb::value_error("Interface solve requires ngc >= 3");
            State s(grid, 1, ElectronModel::Boltzmann);
            copy_in(s.eta, eta);
            s.update_normals();
            Kokkos::deep_copy(s.eps_p, plus);
            Kokkos::deep_copy(s.eps_m, minus);
            copy_in(s.rho, rho);
            copy_in(s.jump_a, jump);

            const int nx = grid.ncells[0], ny = grid.ncells[1];
            Kokkos::View<double**> values("Dirichlet values", nx, ny);
            Kokkos::View<double***> delta("Flux jump", nx, ny, 2);
            copy_in(values, boundary);
            copy_in(delta, flux);
            auto map = s.poisson_bc_map;
            auto normal = s.normal;
            auto b = s.jump_b;
            Kokkos::parallel_for("Interface data", Kokkos::MDRangePolicy({0, 0}, {nx, ny}),
                KOKKOS_LAMBDA(int i, int j) {
                    if (i < g || j < g || i >= nx - g || j >= ny - g)
                        map(i, j) = PoissonBCPair(Dirichlet, values(i, j));
                    else
                        b(i, j) = delta(i, j, 0) * normal(i, j, 0) + delta(i, j, 1) * normal(i, j, 1);
                });

            auto solver = config.make();
            solver->setup(s);
            solver->solve(s);
            solver->compute_electric_field(s);
            return nb::make_tuple(copy_out(s.phi), copy_out(s.E));
        }, "grid"_a, nb::kw_only(), "eta"_a, "eps_plus"_a, "eps_minus"_a, "rho"_a,
           "boundary"_a, "jump"_a, "flux_jump"_a,
           "Return (phi, E) for prescribed charge and Dirichlet ghost values. "
           "Supply plus-minus jumps in phi and eps * grad(phi) on the full spatial grid, "
           "with vector components on the last axis.");
    m.def("Poisson1stOrder", [](double tol, int max_iter, float omega) {
        return Solver{[=] { return std::make_shared<PoissonSolver1stOrder>(tol, max_iter, omega); }};
    }, "tol"_a = 1e-6, "max_iter"_a = 100000, "omega"_a = 1.9f);
    m.def("Poisson2ndOrder", [](double tol, int m, int restart, bool verbose, double drop, int iter, double fill) {
        return Solver{[=] {
            return std::make_shared<PoissonSolver2ndOrder>(tol, m, restart, verbose, drop, iter, fill);
        }};
    }, "tol"_a = 1e-12, "gmres_m"_a = 100, "max_restart"_a = 30, "verbose"_a = false,
       "ilut_drop_tol"_a = 1e-10, "ilut_max_iter"_a = 500, "ilut_fill_limit"_a = 20.);
}
} // namespace

NB_MODULE(_core, m) {
    m.doc() = "Native Vlasolver core";
    m.attr("backend") = Simulation::backend();
    m.def("initialize", [] {
        if (Kokkos::is_initialized() || Kokkos::is_finalized())
            throw std::runtime_error("Kokkos supports one session per process");
        runtime = std::make_shared<Runtime>();
    });
    m.def("finalize", [] { runtime.reset(); });

    nb::class_<Grid>(m, "Grid")
        .def(nb::new_([](Counts n, int g, Pair origin, Pair size) {
            if (g < 2 || !(size[0] > 0 && size[1] > 0))
                throw nb::value_error("Grid requires ngc >= 2 and positive size");
            for (int count : n)
                if (count <= 0 || count + 2LL * g > std::numeric_limits<int>::max())
                    throw nb::value_error("Invalid grid cell count");
            return new Grid({n[0], n[1], n[2], n[3]}, g, {origin[0], origin[1]}, {size[0], size[1]});
        }), "n"_a, "ngc"_a, "origin"_a, "size"_a)
        .def("center", [](const Grid& g, int i, int j) {
            auto xy = g.center(i, j);
            return nb::make_tuple(xy[0], xy[1]);
        }, "i"_a, "j"_a)
        .def_ro("ngc", &Grid::ngc)
        .def_ro("dx", &Grid::dx)
        .def_ro("dy", &Grid::dy)
        .def_prop_ro("n", [](const Grid& g) {
            auto [x, y, u, v] = g.ncells_interior;
            return nb::make_tuple(x, y, u, v);
        })
        .def_prop_ro("shape", [](const Grid& g) {
            auto [x, y, u, v] = g.ncells;
            return nb::make_tuple(x, y, u, v);
        })
        .def_prop_ro("origin", [](const Grid& g) { return nb::make_tuple(g.origin[0], g.origin[1]); })
        .def_prop_ro("size", [](const Grid& g) { return nb::make_tuple(g.size[0], g.size[1]); });
    nb::enum_<ElectronModel>(m, "ElectronModel")
        .value("Kinetic", ElectronModel::Kinetic).value("Boltzmann", ElectronModel::Boltzmann);
    bind_hooks(m);

    using Sim = Simulation;
    nb::class_<Sim>(m, "Simulation")
        .def(nb::new_([](const Grid& g, int count, ElectronModel model) {
            if (count < 1)
                throw nb::value_error("At least one species is required");
            return managed<Sim>(g, count, model);
        }), "grid"_a, "nspecies"_a, "electron_model"_a)
        .def("set_species", [](Sim& s, int sp, const std::string& name, double mass, double q, double T,
                               Pair origin, Pair size) {
            if (!(mass > 0 && size[0] > 0 && size[1] > 0))
                throw nb::value_error("Species mass and velocity extents must be positive");
            s.state().set_species(checked_species(s.state(), sp), name, mass, q, T,
                                  {origin[0], origin[1]}, {size[0], size[1]});
        }, "sp"_a, "name"_a, "m"_a, "q"_a, "T"_a, "v_origin"_a, "v_size"_a)
        .def_prop_rw("dt", [](Sim& s) { return s.state().dt; }, [](Sim& s, double dt) { s.state().dt = dt; })
        .def_prop_ro("step_index", [](Sim& s) { return s.state().step; })
        .def_prop_ro("time", [](Sim& s) { return s.state().time; })
        .def("_set_faces", [](Sim& s, int sp, std::array<std::string, 4> kinds, nb::list profiles) {
            using Faces = bc::ParticleFaces;
            auto hook = std::make_shared<Faces>(checked_species(s.state(), sp));
            auto [nx, ny, nu, nv] = s.state().grid.ncells;
            int g = s.state().grid.ngc;
            if (nb::len(profiles) != 4)
                throw nb::value_error("Expected four faces");
            for (int k = 0; k < 4; ++k) {
                auto& kind = hook->kinds[k];
                if (kinds[k] == "open") kind = Faces::Open;
                else if (kinds[k] == "absorbing") kind = Faces::Absorbing;
                else if (kinds[k] == "periodic") kind = Faces::Wrap;
                else if (kinds[k] == "reflecting") {
                    if ((k < 2 ? nx : ny) < 3*g)
                        throw nb::value_error("Reflection needs at least ngc interior cells");
                    kind = Faces::Reflecting;
                } else if (kinds[k] == "injecting") {
                    kind = Faces::Injecting;
                    hook->profiles[k] = Kokkos::View<double****>("profile", k < 2 ? g : nx,
                                                                 k < 2 ? ny : g, nu-2*g, nv-2*g);
                    copy_in(hook->profiles[k], nb::cast<Input>(profiles[k]));
                } else throw nb::value_error("Unknown particle condition");
            }
            s.add_hook(Stage::ParticleBC, hook);
        })
        .def("_potential_map", [](Sim& s, Input kinds, Input values) {
            auto map = s.state().poisson_bc_map;
            validate_shape(map, kinds);
            validate_shape(map, values);
            auto h = Kokkos::create_mirror_view(map);
            for (int i = 0; i < h.extent_int(0); ++i)
                for (int j = 0; j < h.extent_int(1); ++j) {
                    int k = i * h.extent_int(1) + j;
                    h(i, j) = PoissonBCPair(static_cast<PoissonBCType>(int(kinds.data()[k])), values.data()[k]);
                }
            Kokkos::deep_copy(map, h);
        })
        .def("_owners", [](Sim& s, Input ids) {
            auto owner = s.state().object_id;
            validate_shape(owner, ids);
            auto h = Kokkos::create_mirror_view(owner);
            for (int i = 0; i < h.extent_int(0); ++i)
                for (int j = 0; j < h.extent_int(1); ++j)
                    h(i,j) = int(ids.data()[i*h.extent_int(1)+j]);
            Kokkos::deep_copy(owner, h);
        })
        .def("_dielectric", [](Sim& s, int id, Input weights, double initial, bool uniform) {
            auto& state = s.state();
            int nx = state.grid.ncells[0], ny = state.grid.ncells[1];
            if (!state.deposited.data())
                state.deposited = DielectricCharge::Field("deposited", nx, ny);
            DielectricCharge::Field area("area", nx, ny);
            copy_in(area, weights);
            double total = 0.;
            for (size_t i = 0; i < weights.size(); ++i) total += weights.data()[i];
            auto charge = std::make_shared<DielectricCharge>(id, area, total, initial, uniform);
            s.add_hook(Stage::AfterTransport, charge);
            s.add_hook(Stage::JumpConditions, make_hook([charge](State& st) { charge->publish(st); }));
            state.diagnostics["sigma_" + std::to_string(id)] = charge->density();
        })
        .def("set_surface", [](Sim& s, Input a) { copy_in(s.state().eta, a); },
             "surface"_a.noconvert(), nb::call_policy<NumpyFields>())
        .def("set_potential", [](Sim& s, Input a) { copy_in(s.state().phi, a); },
             "potential"_a.noconvert(), nb::call_policy<NumpyFields>())
        .def("set_permittivity", [](Sim& s, Input plus, Input minus) {
            // copy_in checks plus before writing. Check minus up front for atomic validation.
            validate_shape(s.state().eps_m, minus);
            copy_in(s.state().eps_p, plus);
            copy_in(s.state().eps_m, minus);
        }, "plus"_a.noconvert(), "minus"_a.noconvert(), nb::call_policy<NumpyFields>())
        .def("set_f", [](Sim& s, int sp, Input a) { copy_in(distribution(s.state(), sp), a); },
             "species"_a, "f"_a)
        .def("get_f", [](Sim& s, int sp) { return copy_out(distribution(s.state(), sp)); }, "species"_a)
        .def("get_n", [](Sim& s, int sp) {
            return copy_out(Kokkos::subview(s.state().n, Kokkos::ALL, Kokkos::ALL, checked_species(s.state(), sp)));
        }, "species"_a)
        .def("get_eta", [](Sim& s) { return copy_out(s.state().eta); })
        .def("get_eps_p", [](Sim& s) { return copy_out(s.state().eps_p); })
        .def("get_eps_m", [](Sim& s) { return copy_out(s.state().eps_m); })
        .def("get_phi", [](Sim& s) { return copy_out(s.state().phi); })
        .def("get_rho", [](Sim& s) { return copy_out(s.state().rho); })
        .def("get_E", [](Sim& s) { return copy_out(s.state().E); })
        .def("get_Ex", [](Sim& s) { return copy_out(Kokkos::subview(s.state().E, Kokkos::ALL, Kokkos::ALL, 0)); })
        .def("get_Ey", [](Sim& s) { return copy_out(Kokkos::subview(s.state().E, Kokkos::ALL, Kokkos::ALL, 1)); })
        .def("get_normal", [](Sim& s) { return copy_out(s.state().normal); })
        .def("get_jump_a", [](Sim& s) { return copy_out(s.state().jump_a); })
        .def("get_jump_b", [](Sim& s) { return copy_out(s.state().jump_b); })
        .def("get_diagnostic", [](Sim& s, const std::string& name) {
            auto& fields = s.state().diagnostics;
            auto it = fields.find(name);
            if (it == fields.end())
                throw nb::key_error(name.c_str());
            return copy_out(it->second);
        })
        .def_prop_ro("diagnostic_names", [](Sim& s) {
            std::vector<std::string> names;
            for (const auto& [name, field] : s.state().diagnostics)
                names.push_back(name);
            return names;
        })
        .def("add", [](Sim& s, std::shared_ptr<Hook> hook) {
            if (s.initialized())
                throw std::runtime_error("Register hooks before initialization");
            if (auto* charge = dynamic_cast<SurfaceCharge*>(hook.get())) {
                s.add_hook(Stage::JumpConditions, charge->jump_conditions());
                s.add_hook(Stage::StepEnd, hook);
            } else if (auto cylinder = std::dynamic_pointer_cast<CylinderCharge>(hook)) {
                s.add_hook(Stage::JumpConditions, make_hook([cylinder](State& st) { cylinder->publish(st); }));
                s.add_hook(Stage::StepEnd, hook);
            } else if (dynamic_cast<bc::PotentialBC*>(hook.get()))
                s.add_hook(Stage::PotentialBC, hook);
            else
                s.add_hook(Stage::ParticleBC, hook);
        }, "hook"_a)
        .def("set_poisson_solver", [](Sim& s, const Solver& config) {
            if (s.initialized())
                throw std::runtime_error("Set the solver before initialization");
            auto solver = config.make();
            if (dynamic_cast<PoissonSolver2ndOrder*>(solver.get()) && s.state().grid.ngc < 3)
                throw nb::value_error("Poisson2ndOrder requires ngc >= 3");
            s.set_poisson_solver(std::move(solver));
        })
        .def("initialize", [](Sim& s) {
            require_runtime();
            if (s.initialized())
                throw std::runtime_error("Simulation already initialized");
            s.initialize();
        })
        .def("compute_diagnostics", &Sim::compute_diagnostics)
        .def("step", [](Sim& s) {
            require_runtime();
            if (!s.initialized())
                throw std::runtime_error("Initialize the simulation first");
            nb::gil_scoped_release release;
            s.step();
        })
        .def("advance", [](Sim& s, size_t n) {
            require_runtime();
            if (!s.initialized())
                throw std::runtime_error("Initialize the simulation first");
            nb::gil_scoped_release release;
            s.advance(n);
        }, "nsteps"_a);
}
