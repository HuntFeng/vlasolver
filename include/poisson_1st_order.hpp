/*
 * This Poisson solver uses the algorithm described in:
 * A Boundary Condition Capturing Method for Poisson’s Equation on Irregular Domains
 * by Xu-Dong Liu 2000, Jornal of Computational Physics, doi:10.1006/jcph.2000.6444
 *
 * When the interface is aligned with corrdinate axis, this solver is 2nd order accurate.
 * When the interface is curved, this solver is 1st order accurate.
 * The accuracy drop is due to the lack of tangential component when discretizing the Poisson jump conditions.
 **/
#pragma once
#include "poisson.hpp"
#include <memory>

class Poisson1stOrderImpl;

/**
 * 1st-order immersed-interface Poisson solver (red-black Gauss-Seidel with over-relaxation).
 *
 * `omega` is a float so the default keeps the historic value 1.9f (1.8999999761...); passing the
 * double 1.9 instead shifts the stopping iteration of slowly converging cases such as `cylinder`.
 */
class PoissonSolver1stOrder : public PoissonSolverBase {
  public:
    explicit PoissonSolver1stOrder(double tol = 1e-6, int max_iter = 1e5, float omega = 1.9);

    ~PoissonSolver1stOrder() override;

    void setup(State& s) override;
    void solve(State& s) override;
    void compute_electric_field(State& s) override;

  private:
    Poisson1stOrderImpl& impl(State& s);

    double tol_;
    int max_iter_;
    double omega_;
    std::unique_ptr<Poisson1stOrderImpl> impl_;
};
