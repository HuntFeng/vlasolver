#include "poisson_1st_order.hpp"
#include "state.hpp"
#include <Kokkos_Core.hpp>
#include <memory>

/**
 * Numerics of the 1st-order solver: red-black Gauss-Seidel for
 *
 *  laplacian phi = -rho
 *
 * Non-polymorphic on purpose: the kernels use KOKKOS_CLASS_LAMBDA, which copies *this to the
 * device, and that must not carry a vtable. Use it through PoissonSolver1stOrder below.
 **/
class Poisson1stOrderImpl {
  public:
    State& state;

  private:
    double tol;
    Kokkos::View<double**> phi_old;
    Kokkos::View<double**> eps; // physical permittivity at each cell, built from eps_p/eps_m
    double omega;
    int max_iter; // max iterations for the solver

  public:
    /**
     * Using omega to control the relaxation rate of Gauss-Seidel iterations
     * For problem with Dirichlet boundaries, optimal omega is given by
     * omega     = 2.0 / (1.0 + (sin(pi / (nx - 2 * ngc))));
     * For mixed boundary conditions, a lower value is needed or it won't converge
     * If using Gauss-Seidel as a smoother for multigrid method, omega needs to be <= 1.0 it does under-relaxation
     */
    Poisson1stOrderImpl(State& state, double tol, int max_iter, double omega)
        : state(state),
          tol(tol),
          max_iter(max_iter),
          omega(omega) {
        int nx  = state.grid.ncells[0];
        int ny  = state.grid.ncells[1];
        phi_old = Kokkos::View<double**>("phi_old", nx, ny);
        eps     = Kokkos::View<double**>("eps", nx, ny);
        construct_permittivity(); // build eps from state.eps_p / state.eps_m
    }

    /**
     * Build the physical permittivity field from the region permittivity fields
     * `eps_p` (eta > 0) and `eps_m` (eta < 0). At each cell the value is the
     * permittivity of the region that cell belongs to.
     */
    void construct_permittivity() {
        auto eps_local          = eps;
        auto& eps_p             = state.eps_p;
        auto& eps_m             = state.eps_m;
        auto& eta               = state.eta;
        auto [nx, ny, nvx, nvy] = state.grid.ncells;
        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0}, {nx, ny}), KOKKOS_CLASS_LAMBDA(const int i, const int j) {
                eps_local(i, j) = (eta(i, j) > 0.0) ? eps_p(i, j) : eps_m(i, j);
            });
    }

    /**
     * Update the potential field using the red-black Gauss-Seidel method.
     *
     * @param u: Potential field.
     * @param g: Right-hand side of the Poisson equation.
     * @param eps: Permittivity field.
     * @param a: Jump condition [phi]_Gamma.
     * @param b: Jump condition [d(phi)/dn]_Gamma.
     * @param is_update_red: 1 for red update, 0 for black update.
     */
    void red_black_update(Kokkos::View<double**>& u,
                          const Kokkos::View<double**>& g,
                          const Kokkos::View<double**>& eps,
                          const Kokkos::View<double**>& a,
                          const Kokkos::View<double**>& b,
                          int is_update_red) {
        using Kokkos::abs;
        auto& grid      = state.grid;
        auto& normal    = state.normal;
        auto& eta_field = state.eta;
        int ngc         = grid.ngc;
        auto map = state.poisson_bc_map;
        int nx          = u.extent(0);
        int ny          = u.extent(1);
        auto [dx, dy]   = grid.spacing();

        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({ngc, ngc}, {nx - ngc, ny - ngc}), KOKKOS_CLASS_LAMBDA(const int i, const int j) {
                if ((i + j) % 2 != is_update_red)
                    return; // skip red grid points

                // jump condition term at left, right, top, bottom fluxes
                double F_l = 0.0, F_r = 0.0, F_b = 0.0, F_t = 0.0;

                // eps at left, right, top, bottom fluxes
                double eps_l = 0.5 * (eps(i - 1, j) + eps(i, j));
                double eps_r = 0.5 * (eps(i + 1, j) + eps(i, j));
                double eps_b = 0.5 * (eps(i, j - 1) + eps(i, j));
                double eps_t = 0.5 * (eps(i, j + 1) + eps(i, j));

                // interior indicator
                double eta   = eta_field(i, j);
                double eta_l = eta_field(i - 1, j);
                double eta_r = eta_field(i + 1, j);
                double eta_b = eta_field(i, j - 1);
                double eta_t = eta_field(i, j + 1);

                // normal vector
                double n1 = normal(i, j, 0);
                double n2 = normal(i, j, 1);
                // modify eps and F if discontinuity is detected
                if (eta * eta_l <= 0.0) {
                    double eta_p = (eta > 0.0) ? eta : eta_l;
                    double eta_m = (eta <= 0.0) ? eta : eta_l;
                    double eps_p = (eta > 0.0) ? eps(i, j) : eps(i - 1, j);
                    double eps_m = (eta <= 0.0) ? eps(i, j) : eps(i - 1, j);
                    eps_l       = eps_p * eps_m * (abs(eta_m) + abs(eta_p)) / (eps_p * abs(eta_m) + eps_m * abs(eta_p));

                    double n1_l = normal(i - 1, j, 0);
                    double n2_l = normal(i - 1, j, 1);
                    double theta   = abs(eta_l) / (abs(eta) + abs(eta_l));
                    double a_gamma = (a(i, j) * abs(eta_l) + a(i - 1, j) * abs(eta)) / (abs(eta) + abs(eta_l));
                    double b_gamma =
                        (b(i, j) * n1 * abs(eta_l) + b(i - 1, j) * n1_l * abs(eta)) / (abs(eta) + abs(eta_l));
                    if (eta <= 0.0)
                        F_l = eps_l * a_gamma / (dx * dx) - eps_l * b_gamma * theta / (eps_p * dx);
                    else
                        F_l = -eps_l * a_gamma / (dx * dx) + eps_l * b_gamma * theta / (eps_m * dx);
                }
                if (eta * eta_r <= 0.0) {
                    double eta_p = (eta > 0.0) ? eta : eta_r;
                    double eta_m = (eta <= 0.0) ? eta : eta_r;
                    double eps_p = (eta > 0.0) ? eps(i, j) : eps(i + 1, j);
                    double eps_m = (eta <= 0.0) ? eps(i, j) : eps(i + 1, j);
                    eps_r       = eps_p * eps_m * (abs(eta_m) + abs(eta_p)) / (eps_p * abs(eta_m) + eps_m * abs(eta_p));

                    double n1_r = normal(i + 1, j, 0);
                    double n2_r = normal(i + 1, j, 1);
                    double theta   = abs(eta_r) / (abs(eta) + abs(eta_r));
                    double a_gamma = (a(i, j) * abs(eta_r) + a(i + 1, j) * abs(eta)) / (abs(eta) + abs(eta_r));
                    double b_gamma =
                        (b(i, j) * n1 * abs(eta_r) + b(i + 1, j) * n1_r * abs(eta)) / (abs(eta) + abs(eta_r));
                    if (eta <= 0.0)
                        F_r = eps_r * a_gamma / (dx * dx) + eps_r * b_gamma * theta / (eps_p * dx);
                    else
                        F_r = -eps_r * a_gamma / (dx * dx) - eps_r * b_gamma * theta / (eps_m * dx);
                }
                if (eta * eta_b <= 0.0) {
                    double eta_p = (eta > 0.0) ? eta : eta_b;
                    double eta_m = (eta <= 0.0) ? eta : eta_b;
                    double eps_p = (eta > 0.0) ? eps(i, j) : eps(i, j - 1);
                    double eps_m = (eta <= 0.0) ? eps(i, j) : eps(i, j - 1);
                    eps_b       = eps_p * eps_m * (abs(eta_m) + abs(eta_p)) / (eps_p * abs(eta_m) + eps_m * abs(eta_p));

                    double n1_b = normal(i, j - 1, 0);
                    double n2_b = normal(i, j - 1, 1);
                    double theta   = abs(eta_b) / (abs(eta) + abs(eta_b));
                    double a_gamma = (a(i, j) * abs(eta_b) + a(i, j - 1) * abs(eta)) / (abs(eta) + abs(eta_b));
                    double b_gamma =
                        (b(i, j) * n2 * abs(eta_b) + b(i, j - 1) * n2_b * abs(eta)) / (abs(eta) + abs(eta_b));
                    if (eta <= 0.0)
                        F_b = eps_b * a_gamma / (dy * dy) - eps_b * b_gamma * theta / (eps_p * dy);
                    else
                        F_b = -eps_b * a_gamma / (dy * dy) + eps_b * b_gamma * theta / (eps_m * dy);
                }
                if (eta * eta_t <= 0.0) {
                    double eta_p = (eta > 0.0) ? eta : eta_t;
                    double eta_m = (eta <= 0.0) ? eta : eta_t;
                    double eps_p = (eta > 0.0) ? eps(i, j) : eps(i, j + 1);
                    double eps_m = (eta <= 0.0) ? eps(i, j) : eps(i, j + 1);
                    eps_t       = eps_p * eps_m * (abs(eta_m) + abs(eta_p)) / (eps_p * abs(eta_m) + eps_m * abs(eta_p));

                    double n1_t = normal(i, j + 1, 0);
                    double n2_t = normal(i, j + 1, 1);
                    double theta   = abs(eta_t) / (abs(eta) + abs(eta_t));
                    double a_gamma = (a(i, j) * abs(eta_t) + a(i, j + 1) * abs(eta)) / (abs(eta) + abs(eta_t));
                    double b_gamma =
                        (b(i, j) * n2 * abs(eta_t) + b(i, j + 1) * n2_t * abs(eta)) / (abs(eta) + abs(eta_t));
                    if (eta <= 0.0)
                        F_t = eps_t * a_gamma / (dy * dy) + eps_t * b_gamma * theta / (eps_p * dy);
                    else
                        F_t = -eps_t * a_gamma / (dy * dy) - eps_t * b_gamma * theta / (eps_m * dy);
                }

                // update potential field
                double denom   = (eps_l + eps_r) / (dx * dx) + (eps_b + eps_t) / (dy * dy);
                // Use the current red/black sweep's opposite colour at a
                // Neumann edge. Lagging that sample a full sweep destabilizes SOR.
                double l = u(i-1, j), r = u(i+1, j), bottom = u(i, j-1), top = u(i, j+1);
                if (nx > 2*ngc+1) {
                    if (i == ngc && map(i-1,j).type == Neumann)
                        l = r - 2*dx*map(i-1,j).val;
                    if (i == nx-ngc-1 && map(i+1,j).type == Neumann)
                        r = l + 2*dx*map(i+1,j).val;
                }
                if (ny > 2*ngc+1) {
                    if (j == ngc && map(i,j-1).type == Neumann)
                        bottom = top - 2*dy*map(i,j-1).val;
                    if (j == ny-ngc-1 && map(i,j+1).type == Neumann)
                        top = bottom + 2*dy*map(i,j+1).val;
                }
                double average = (eps_l * l + eps_r * r) / (dx * dx) +
                                 (eps_b * bottom + eps_t * top) / (dy * dy);
                double Fx      = F_l + F_r;
                double Fy      = F_b + F_t;

                // relaxation update
                u(i, j) = (1 - omega) * u(i, j) + omega * (average - g(i, j) - Fx - Fy) / denom;
            });
    }

    void compute_electric_field() const {
        auto& E         = state.E;
        auto& phi       = state.phi;
        auto& normal    = state.normal;
        auto& grid      = state.grid;
        auto& eta_field = state.eta;
        auto& eps       = this->eps;
        auto& b         = state.jump_b;
        double dx       = grid.spacing()[0];
        double dy       = grid.spacing()[1];
        int nx          = grid.ncells[0];
        int ny          = grid.ncells[1];
        int ngc         = grid.ngc;
        using Kokkos::abs;

        Kokkos::deep_copy(E, 0.0);
        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({ngc, ngc}, {nx - ngc, ny - ngc}), KOKKOS_CLASS_LAMBDA(const int i, const int j) {
                // for non-boundary cells, compute electric field using central difference
                E(i, j, 0) = -(phi(i + 1, j) - phi(i - 1, j)) / (2.0 * dx);
                E(i, j, 1) = -(phi(i, j + 1) - phi(i, j - 1)) / (2.0 * dy);

                // for boundary cells, compute electric field using jump conditions
                double eta   = eta_field(i, j);
                double eta_l = eta_field(i - 1, j);
                double eta_r = eta_field(i + 1, j);
                double eta_b = eta_field(i, j - 1);
                double eta_t = eta_field(i, j + 1);

                double n1    = normal(i, j, 0);
                double n2    = normal(i, j, 1);
                if (eta * eta_l <= 0.0) {
                    double eps_c = eps(i, j);
                    double eps_l = eps(i - 1, j);
                    double theta = abs(eta_l) / (abs(eta) + abs(eta_l));
                    double n1_l  = normal(i - 1, j, 0);
                    double n2_l  = normal(i - 1, j, 1);
                    double b_gamma =
                        (b(i, j) * n1 * abs(eta_l) + b(i - 1, j) * n1_l * abs(eta)) / (abs(eta) + abs(eta_l));
                    double phi_I = eps_c * theta * phi(i, j) + eps_l * (1 - theta) * phi(i - 1, j);
                    phi_I += ((eta <= 0.0) ? 1 : -1) * b_gamma * theta * (1 - theta) * dx;
                    phi_I /= eps_c * theta + eps_l * (1 - theta);
                    E(i, j, 0) = -(phi(i, j) - phi_I) / ((1 - theta) * dx);
                }
                if (eta * eta_r <= 0.0) {
                    double eps_c = eps(i, j);
                    double eps_r = eps(i + 1, j);
                    double n1_r  = normal(i + 1, j, 0);
                    double n2_r  = normal(i + 1, j, 1);
                    double theta = abs(eta_r) / (abs(eta) + abs(eta_r));
                    double b_gamma =
                        (b(i, j) * n1 * abs(eta_r) + b(i + 1, j) * n1_r * abs(eta)) / (abs(eta) + abs(eta_r));
                    double phi_I = eps_c * theta * phi(i, j) + eps_r * (1 - theta) * phi(i + 1, j);
                    phi_I += ((eta <= 0.0) ? -1 : 1) * b_gamma * theta * (1 - theta) * dx;
                    phi_I /= eps_c * theta + eps_r * (1 - theta);
                    E(i, j, 0) = -(phi_I - phi(i, j)) / ((1 - theta) * dx);
                }
                if (eta * eta_b <= 0.0) {
                    double eps_c = eps(i, j);
                    double eps_b = eps(i, j - 1);
                    double n1_b  = normal(i, j - 1, 0);
                    double n2_b  = normal(i, j - 1, 1);
                    double theta = abs(eta_b) / (abs(eta) + abs(eta_b));
                    double b_gamma =
                        (b(i, j) * n2 * abs(eta_b) + b(i, j - 1) * n2_b * abs(eta)) / (abs(eta) + abs(eta_b));
                    double phi_I = eps_c * theta * phi(i, j) + eps_b * (1 - theta) * phi(i, j - 1);
                    phi_I += ((eta <= 0.0) ? 1 : -1) * b_gamma * theta * (1 - theta) * dy;
                    phi_I /= eps_c * theta + eps_b * (1 - theta);
                    E(i, j, 1) = -(phi(i, j) - phi_I) / ((1 - theta) * dy);
                }
                if (eta * eta_t <= 0.0) {
                    double eps_c = eps(i, j);
                    double eps_t = eps(i, j + 1);
                    double n1_t  = normal(i, j + 1, 0);
                    double n2_t  = normal(i, j + 1, 1);
                    double theta = abs(eta_t) / (abs(eta) + abs(eta_t));
                    double b_gamma =
                        (b(i, j) * n2 * abs(eta_t) + b(i, j + 1) * n2_t * abs(eta)) / (abs(eta) + abs(eta_t));
                    double phi_I = eps_c * theta * phi(i, j) + eps_t * (1 - theta) * phi(i, j + 1);
                    phi_I += ((eta <= 0.0) ? -1 : 1) * b_gamma * theta * (1 - theta) * dy;
                    phi_I /= eps_c * theta + eps_t * (1 - theta);
                    E(i, j, 1) = -(phi_I - phi(i, j)) / ((1 - theta) * dy);
                }
            });
    }

    // Interior image of a ghost, including repeated reflections on narrow grids.
    KOKKOS_INLINE_FUNCTION
    static int reflected(int i, int g, int n) {
        int k = ((i - g) % (2 * n) + 2 * n) % (2 * n);
        return g + (k < n ? k : 2 * n - 1 - k);
    }

    void apply_boundary_conditions() {
        const int g = state.grid.ngc;
        const int nx = state.grid.ncells_interior[0], ny = state.grid.ncells_interior[1];
        auto [dx, dy] = state.grid.spacing();
        auto map = state.poisson_bc_map;
        auto phi = state.phi;

        // Gauss-Seidel also updates object cells. Restore them before any ghost reads its source.
        Kokkos::parallel_for(
            "Poisson Dirichlet", Kokkos::MDRangePolicy({0, 0}, {nx + 2 * g, ny + 2 * g}),
            KOKKOS_LAMBDA(int i, int j) {
                if (map(i, j).type == Dirichlet)
                    phi(i, j) = map(i, j).val;
            });

        // The BC map gives x precedence at corners. Finish the y faces first so that
        // x extrapolation and periodic copies can read them, even for two periodic axes.
        Kokkos::parallel_for(
            "Poisson y faces", Kokkos::MDRangePolicy({g, 0}, {g + nx, 2 * g}),
            KOKKOS_LAMBDA(int i, int k) {
                const int j = k < g ? k : k + ny;
                const auto bc = map(i, j);
                if (bc.type == Neumann) {
                    const int src = ny == 1 ? g : (k < g ? g + 1 : g + ny - 2);
                    phi(i, j) = phi(i, src) + (j - src) * dy * bc.val;
                } else if (bc.type == Symmetric) {
                    phi(i, j) = phi(i, reflected(j, g, ny));
                } else if (bc.type == Periodic) {
                    phi(i, j) = phi(i, g + (k + ny - g % ny) % ny);
                }
            });

        Kokkos::parallel_for(
            "Poisson x faces and corners", Kokkos::MDRangePolicy({0, 0}, {2 * g, ny + 2 * g}),
            KOKKOS_LAMBDA(int k, int j) {
                const int i = k < g ? k : k + nx;
                const auto bc = map(i, j);
                if (bc.type == Neumann) {
                    const int src = nx == 1 ? g : (k < g ? g + 1 : g + nx - 2);
                    phi(i, j) = phi(src, j) + (i - src) * dx * bc.val;
                } else if (bc.type == Symmetric) {
                    phi(i, j) = phi(reflected(i, g, nx), reflected(j, g, ny));
                } else if (bc.type == Periodic) {
                    phi(i, j) = phi(g + (k + nx - g % nx) % nx, j);
                }
            });
    }

    /**
     * Compute infinity norm of the difference between the old and new potential fields.
     */
    double compute_error() {
        using Kokkos::abs;
        auto& phi = state.phi;
        int nx    = state.grid.ncells[0];
        int ny    = state.grid.ncells[1];
        int ngc   = state.grid.ngc;
        double err;
        Kokkos::Max<double> max_reducer(err);
        Kokkos::parallel_reduce(
            Kokkos::MDRangePolicy({ngc, ngc}, {nx - ngc, ny - ngc}),
            KOKKOS_CLASS_LAMBDA(const int i, const int j, double& err) {
                max_reducer.join(err, abs(phi(i, j) - phi_old(i, j)));
            },
            max_reducer);
        return err;
    }

    /**
     * Iteratively solve the potential field until error is less than tolerance or iteration larger than max_iter.
     */
    void solve() {
        // state.jump_a/jump_b and state.poisson_bc_map were filled by the Simulation before this
        // solve. The permittivity field `eps` is built once from state.eps_p / state.eps_m in
        // the constructor.
        auto& a   = state.jump_a;
        auto& b   = state.jump_b;
        auto& rho = state.rho;
        Kokkos::View<double**> g("g", rho.extent(0), rho.extent(1));

        Kokkos::parallel_for(
            Kokkos::MDRangePolicy({0, 0}, {rho.extent(0), rho.extent(1)}),
            KOKKOS_CLASS_LAMBDA(const int i, const int j) { g(i, j) = -rho(i, j); });
        apply_boundary_conditions();
        for (int iter = 0; iter < max_iter; ++iter) {
            Kokkos::deep_copy(phi_old, state.phi);
            gauss_seidel(state.phi, g, eps, a, b, 1);
            apply_boundary_conditions(); // refresh Neumann/Periodic ghosts from updated interior
            double err = compute_error();
            if (iter % 1000 == 0 || iter == max_iter - 1) {
                Kokkos::printf("(PoissonSolver) Iteration = %d, Error(L_inf) = %e\n", iter, err);
            }
            if (err < tol) {
                Kokkos::printf("(PoissonSolver) Converged in %d iterations with error %e\n", iter, err);
                return;
            }
        }
    }

    /**
     * Perform red-black Gauss-Seidel iteration to smooth / solve the Poisson equation.
     *
     * @param u: Initial guess for the potential field.
     * @param g: Right-hand side of the Poisson equation.
     * @param eps: Permittivity field.
     * @param a: Jump condition [phi]_Gamma.
     * @param b: Jump condition [d(phi)/dn]_Gamma.
     * @param iters: Number of iterations to perform.
     */
    void gauss_seidel(Kokkos::View<double**>& u,
                      const Kokkos::View<double**>& g,
                      const Kokkos::View<double**>& eps,
                      const Kokkos::View<double**>& a,
                      const Kokkos::View<double**>& b,
                      int iters = 1) {

        for (int iter = 0; iter < iters; ++iter) {
            red_black_update(u, g, eps, a, b, 0); // red update
            red_black_update(u, g, eps, a, b, 1); // black update
        }
    }
};

PoissonSolver1stOrder::PoissonSolver1stOrder(double tol, int max_iter, float omega)
    : tol_(tol),
      max_iter_(max_iter),
      omega_(omega) {}

PoissonSolver1stOrder::~PoissonSolver1stOrder() = default;

void PoissonSolver1stOrder::setup(State& s) { impl_ = std::make_unique<Poisson1stOrderImpl>(s, tol_, max_iter_, omega_); }

void PoissonSolver1stOrder::solve(State& s) { impl(s).solve(); }

void PoissonSolver1stOrder::compute_electric_field(State& s) { impl(s).compute_electric_field(); }

Poisson1stOrderImpl& PoissonSolver1stOrder::impl(State& s) {
    if (!impl_ || &impl_->state != &s)
        Kokkos::abort("PoissonSolver1stOrder: call setup() with this State first");
    return *impl_;
}
