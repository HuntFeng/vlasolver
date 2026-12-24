/*
 * Solve laplacian phi = -rho (Au=rhs)
 * This Poisson sovler uses the algorithm described in:
 * A Second-Order Boundary Condition Capturing Method for Solving the Elliptic Interface Problems on Irregular Domains
 * by Hyuntae Cho 2019, Journal of Scientific Computing, doi: https://doi.org/10.1007/s10915-019-01016-y
 *
 * NOTE: On very coarse grids (8x8, 16x16) a few degenerate cells remain where the
 * interface crosses a stencil ray twice but the cell has ncuts == 1 or 3; the extra
 * crossing is only detected/handled for ncuts == 2 (case 3). Such cells fall back to
 * case 1/4 stencils that reach one wrong-region point. The error is localized and
 * vanishes under refinement ("use finer grid" category).
 **/
#pragma once
#include "poisson.hpp"
#include <memory>

class Poisson2ndOrderImpl;

/** 2nd-order immersed-interface Poisson solver (GMRES with a par-ILUT preconditioner). */
class PoissonSolver2ndOrder : public PoissonSolverBase {
  public:
    explicit PoissonSolver2ndOrder(double tol             = 1e-12,
                                   int gmres_m            = 100,
                                   int max_restart        = 30,
                                   bool verbose           = false,
                                   double ilut_drop_tol   = 1e-10,
                                   int ilut_max_iter      = 500,
                                   double ilut_fill_limit = 20.0);

    ~PoissonSolver2ndOrder() override;

    void setup(State& s) override;
    void solve(State& s) override;
    void compute_electric_field(State& s) override;

  private:
    Poisson2ndOrderImpl& impl(State& s);

    double tol_;
    int gmres_m_;
    int max_restart_;
    bool verbose_;
    double ilut_drop_tol_;
    int ilut_max_iter_;
    double ilut_fill_limit_;
    std::unique_ptr<Poisson2ndOrderImpl> impl_;
};
