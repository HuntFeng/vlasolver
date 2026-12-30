/* 2d2v vlasov simulation
 *
 * Normalization:
 * x_tilde = x / lamda_D
 * v_tilde = v / v_th
 * t_tilde = t * omega_pe
 * E_tilde = E / (m_e * v_th,e * omega_pe / e)
 * f_tilde = f / (n_0 / v_th,e)
 * The subscript tilde denotes normalized quantities.
 *
 * Normalized Vlasov-Poisson system (subscript n omitted):
 * fe_t + ve fe_x - E fe_v = 0 (electron)
 * fi_t + vi fi_x + E fi_v / mu = 0 (ion)
 * d^2phi/dx^2 = -int (fi - fe) dv
 * where mu = m_i / m_e is the mass ratio of the ion to the electron.
 *
 * The species count (State::nspecies) and electron closure (State::electron_model) are runtime
 * values; per-species m, q, T and velocity grids live in the species table (State::species).
 * - Kinetic model:   all species evolved kinetically; rho = sum_sp q_sp n_sp.
 * - Boltzmann model: only ions evolved kinetically; rho = sum_sp q_sp n_sp - exp(phi).
 */
#pragma once
#include "state.hpp"
#include <Kokkos_Core.hpp>

// Role of a physical-space cell in the GCIB-PFC scheme (papers/2026VlasovIBM.pdf, Section 3.1).
enum IBCellType : int {
    IB_PLASMA = 0, // interior cell with eta >= 0, updated by the PFC scheme
    IB_GHOST  = 1, // object cell in the PFC stencil of a plasma cell, filled by extrapolate_distribution_3rd_order()
    IB_OUTER  = 2, // outer ghost cell, filled by the Stage::ParticleBC hooks
    IB_OBJECT = 3, // object cell outside every PFC stencil, never read
};

/**
 * Numerics engine of the Vlasov equation on a State: PFC sweeps, immersed-boundary ghost-cell
 * reconstruction and charge density. It owns only solver scratch; the time loop and the order of
 * operations live in Simulation::step().
 */
class Vlasolver {
  private:
    State& state;

    // PFC scratch, sized like one species of f
    Kokkos::View<double****> flux;     // limited high-order flux correction at cell interfaces
    Kokkos::View<double****> flux_1st; // first-order fluxes at cell interfaces
    Kokkos::View<double****> df;       // per-cell PFC update increment (computed before applying to f)

    // ---- ghost-cell reconstruction of the GCIB-PFC scheme (Section 3.1.2) ----
    // The least-squares fit of Eqs. (28)-(31) only depends on the geometry, so the ghost-cell value is a
    // fixed linear combination of the VDF in the stencil S_G. The weights are precomputed once on the host.
    static constexpr int ghost_half_width = 5;                                                 // w in the paper
    static constexpr int ghost_max_stencil = (2 * ghost_half_width + 1) * (2 * ghost_half_width + 1);
    int n_ghost = 0;
    Kokkos::View<int**> cell_type;       // IBCellType of every physical-space cell (nx, ny)
    Kokkos::View<int**> ghost_id;        // index into the ghost arrays below, -1 if not a ghost cell (nx, ny)
    Kokkos::View<int**> ghost_index;     // (i, j) of each ghost cell (n_ghost, 2)
    Kokkos::View<double**> ghost_normal; // unit normal n_I at the boundary intercept (n_ghost, 2)
    Kokkos::View<int*> ghost_nstencil;   // number of plasma cells in S_G (n_ghost)
    Kokkos::View<int***> ghost_stencil;  // (I, J) of the cells in S_G (n_ghost, ghost_max_stencil, 2)
    Kokkos::View<double**> ghost_w_out;  // weights for outflow velocities, mu < 0 (n_ghost, ghost_max_stencil)
    Kokkos::View<double**> ghost_w_in;   // weights for inflow velocities, mu >= 0 (n_ghost, ghost_max_stencil)

  public:
    /**
     * Allocate the PFC scratch. The ghost-cell reconstruction depends on `eta`, so it is not built
     * here: call build_ghost_reconstruction() once `eta` is final (Simulation::initialize() does).
     * `state` must outlive the solver.
     */
    explicit Vlasolver(State& state);

  private:
    friend struct GhostReconstructionTest;
    using EtaHost = Kokkos::View<double**>::host_mirror_type;

    /**
     * Interpolate the level set eta and its gradient at an arbitrary point (x, y) with tensor-product
     * cubic Lagrange interpolation of the cell-centre values. Host only.
     */
    void interpolate_eta(const EtaHost& eta_h, double x, double y, double& e, double& ex, double& ey) const;

    /**
     * Closest point (xc, yc) on Gamma (eta = 0) to the point (x, y): project onto eta = 0 along the gradient
     * (Newton step), then remove the tangential component of (x, y) - (xc, yc), until convergence.
     * If the iteration fails, restart from a bracketed interface crossing near the stencil. Host only.
     */
    void closest_point(const EtaHost& eta_h, double x, double y, double& xc, double& yc) const;

    void closest_point_fallback(const EtaHost& eta_h, double x, double y, double& xc, double& yc) const;

    /**
     * Signed distance from (x, y) to Gamma: positive in the plasma (eta > 0), negative in the object.
     * Host only.
     */
    double signed_distance(const EtaHost& eta_h, double x, double y) const;

  public:
    /**
     * Precompute the ghost cells and the weights of the ghost-cell reconstruction, Eqs. (26)-(31).
     *
     * For each ghost cell with centre x_G:
     *  - x_I is the closest point on Gamma (eta = 0), found by projecting onto eta = 0 along the normal and
     *    correcting along the tangent until convergence; n_I, tau_I are the unit normal/tangent at x_I.
     *  - S_G contains the plasma cells in the (2w+1)x(2w+1) box around the ghost cell whose centre "sees"
     *    x_I, i.e. the segment from the cell centre to x_I does not cross the object (plasma-facing cells).
     *  - outflow (mu = v.n_I < 0): p = c0 + c1 s + c2 tau + c3 s^2 + c4 s tau + c5 tau^2, s = (x-x_I).n_I,
     *    tau = (x-x_I).tau_I, fitted in the least-squares sense to the cell averages in S_G; f_G = <p>_G.
     *  - inflow (mu >= 0): p = s (c1 + c3 s + c4 tau) with s the signed distance to Gamma, so that p = 0 on
     *    Gamma; f_G is the cell average of the mirror image of the fit (|s| in place of s).
     * eta only enters through its zero level set and its sign: x_I and s are computed from closest points,
     * so eta may be any level-set function (it does not need to be a signed distance).
     * Cell averages of p are evaluated with 3x3 Gauss quadrature. Since f_G is linear in the data,
     * f_G = sum_k w_k f_k, with w = e^T (A^T A)^{-1} A^T, where A holds the cell averages of the basis in S_G
     * and e holds the (mirrored) cell average of the basis over the ghost cell.
     */
    void build_ghost_reconstruction();

  private:
    /**
     * Zhang-Shu scaling limiter theta_j, Eqs. (24)-(25): the largest theta in [0, 1] such that
     * f_j + theta (p_j - f_j) stays within [0, f_inf] on the cell, where p_j is the PFC quadratic
     * reconstruction from f_{j-1}, f_j, f_{j+1}.
     */
    KOKKOS_INLINE_FUNCTION
    static double scaling_limiter(double fm, double f0, double fp, double f_inf) {
        double a    = 0.5 * (fp - fm);
        double b    = 0.5 * (fp - 2.0 * f0 + fm);
        double pl   = f0 - 0.5 * a + b / 6.0; // p(-1/2)
        double pr   = f0 + 0.5 * a + b / 6.0; // p(+1/2)
        double pmin = Kokkos::min(pl, pr);
        double pmax = Kokkos::max(pl, pr);
        if (b != 0.0) {
            double xs = -a / (2.0 * b); // vertex of the parabola
            if (Kokkos::abs(xs) <= 0.5) {
                double pv = f0 + a * xs + b * (xs * xs - 1.0 / 12.0);
                pmin      = Kokkos::min(pmin, pv);
                pmax      = Kokkos::max(pmax, pv);
            }
        }
        double theta = 1.0;
        if (pmin < 0.0)
            theta = (f0 - pmin > 0.0) ? Kokkos::min(theta, Kokkos::max(f0, 0.0) / (f0 - pmin)) : 0.0;
        if (pmax > f_inf)
            theta = (pmax - f0 > 0.0) ? Kokkos::min(theta, Kokkos::max(f_inf - f0, 0.0) / (pmax - f0)) : 0.0;
        return Kokkos::clamp(theta, 0.0, 1.0);
    }

  public:

    void extrapolate_distribution_1st_order() const;

    void extrapolate_distribution_2nd_order() const;

    /**
     * Ghost-cell reconstruction of the GCIB-PFC scheme (Section 3.1.2), third-order accurate for outflow.
     * Fills every ghost cell (object cells in the PFC stencil of a plasma cell, two layers deep) for each
     * discrete velocity, using the weights precomputed by build_ghost_reconstruction():
     *   mu = v.n_I <  0 (outflow): quadratic least-squares fit, Eqs. (28)-(30)
     *   mu = v.n_I >= 0 (inflow):  fit vanishing on Gamma, mirrored across Gamma, Eq. (31)
     * The result is limited to [0, max_{S_G} f] so that the ghost cells obey the same bounds as the plasma.
     */
    void extrapolate_distribution_3rd_order() const;

    void compute_charge_density() const;

    void pfc_update_deprecated(double dt, int axis, int sp) const;

    /**
     * GCIB-PFC update along one axis (papers/2026VlasovIBM.pdf, Sections 3.1.1-3.1.2).
     *
     * f_i^{n+1} = f_i^n + F_{i-1/2} - F_{i+1/2},  F = F^L + alpha * theta_j * (F^H - F^L),       Eqs. (19), (23)
     *   F^L  : first-order flux, whole swept cells + r f_j,                                         Eq. (22)
     *   F^H  : third-order PFC flux,                                                                Eq. (21)
     *   theta_j : Zhang-Shu scaling limiter of the reconstruction in the upwind cell j,          Eqs. (24)-(25)
     *   alpha   : Xiong face limiter, used only on faces between a plasma and a ghost cell,       Eqs. (32)-(39)
     * At a plasma|ghost face whose upwind cell is the ghost cell with mu = v.n_I >= 0, the flux is zero
     * (no particles enter the plasma from the object). The update keeps f within [0, f_inf], where f_inf
     * is the maximum of f over the plasma, ghost and outer ghost cells.
     *
     * Requires extrapolate_distribution_3rd_order() to have filled the ghost cells. Along x and y the
     * displacement |v dt/dx| must stay below one cell next to the interface.
     */
    void pfc_update(double dt, int axis, int sp) const;

    /** PFC sweeps along x then y for every species, over a time `dt`. */
    void space_update(double dt) const;

    /** PFC sweeps along vx then vy for every species, over a time `dt`, using the current E. */
    void velocity_update(double dt) const;

    /** Fill the immersed-boundary ghost cells from the plasma (needs build_ghost_reconstruction()). */
    void extrapolate_ib() const;
};
