import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare_antiderivative, _compare_derivative
from math import pi
import pytest

# ============================================================================================================
# Test Problem NT: NT corrections, at the quadrature nodes and at arbitrary `mu` (`interpolate_mu=True`)
# ============================================================================================================

# Inhomogeneous 3-layer atmosphere with delta-M scaling and NT corrections applicable
tau_arr = np.array([2, 5, 8])
NLayers = tau_arr.size
omega_arr = np.array([0.85, 0.75, 0.6])
NQuad = 8
g_per_layer = np.array([0.85, 0.6, 0.2])
Leg_coeffs_all = g_per_layer[:, None] ** np.arange(32)[None, :]
mu0 = 0.6
I0 = pi / mu0
phi0 = 0.9 * pi
f_arr = Leg_coeffs_all[:, NQuad]

# Evaluation points; |mu| >= 0.01 since closer to the horizon the finite differences of `test_NT_derivative` are inaccurate
rng = np.random.default_rng(0) # Seed the RNG
mu_eval = np.repeat([-1, 1], 4) * rng.uniform(0.01, 1, 8)
phi_eval = rng.uniform(0, 2 * pi, 4)
tau_eval = np.concatenate([[0], tau_arr, rng.uniform(0, tau_arr[-1], 2)])
# Antiderivatives are defined only up to a constant in each layer
layer_tops = np.concatenate([[0], np.nextafter(tau_arr[:-1], np.inf)])  # Just inside each layer
tau_top = layer_tops[np.searchsorted(tau_arr, tau_eval)]  # For the layer of each `tau_eval`


def _pydisort(NT_cor, **kwargs):
    return PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, phi0,
        NQuad,
        f_arr=f_arr,
        NT_cor=NT_cor,
        **kwargs,
    )


# ===== Consistency tests =====

def test_NT_at_quad_nodes():
    """At the quadrature nodes, the corrections which are evaluated at the `mu` values passed to `u`
    (`interpolate_mu=True`) must agree with those which are evaluated at the quadrature nodes."""
    mu_arr, _, _, _, u_nodes = _pydisort(True)
    u = _pydisort(True, interpolate_mu=True)[4]

    for tau_derivative_order in (0, -1, 1):
        ref = u_nodes(tau_eval, phi_eval, tau_derivative_order)
        res = u(mu_arr, tau_eval, phi_eval, tau_derivative_order)
        if tau_derivative_order == -1:
            ref = ref - u_nodes(tau_top, phi_eval, -1)
            res = res - u(mu_arr, tau_top, phi_eval, -1)
        assert np.max(np.abs(res - ref)) < 1e-12 * np.max(np.abs(ref))


def test_NT_Fourier_error():
    """`return_Fourier_error` leaves the intensities unchanged and, with the NT corrections, its last Fourier term
    excludes the single scattering, which the corrections compute exactly. The Fourier error is then the relative
    change of the corrected intensity from that term, max |u(NFourier) - u(NFourier - 1)| / |u(NFourier)|,
    both at the quadrature nodes and at arbitrary `mu` (`interpolate_mu=True`)."""
    print()
    for interpolate_mu in (False, True):
        args = (mu_eval, tau_eval, phi_eval) if interpolate_mu else (tau_eval, phi_eval)
        for NFourier in (NQuad, NQuad // 2):
            u = _pydisort(True, NFourier=NFourier, interpolate_mu=interpolate_mu)[-1]
            u_prev = _pydisort(True, NFourier=NFourier - 1, interpolate_mu=interpolate_mu)[-1]
            for tau_derivative_order in (0, -1, 1):
                vals, Fourier_error = u(*args, tau_derivative_order, True)
                ref = u(*args, tau_derivative_order)
                assert np.max(np.abs(vals - ref)) <= 1e-12 * np.max(np.abs(ref))

                u_abs = np.abs(vals)
                mask = u_abs > 1e-8 * np.max(u_abs)
                Fourier_error_ref = np.max(np.abs(vals - u_prev(*args, tau_derivative_order))[mask] / u_abs[mask])
                print(
                    f"interpolate_mu={interpolate_mu}, NFourier={NFourier}, order {tau_derivative_order}: "
                    f"Fourier error {Fourier_error:.6e}, relative change {Fourier_error_ref:.6e}"
                )
                assert np.abs(Fourier_error - Fourier_error_ref) <= 1e-8 * Fourier_error_ref
        u = _pydisort(True, NFourier=1, interpolate_mu=interpolate_mu)[-1]
        assert np.isnan(u(*args, return_Fourier_error=True)[1])


def test_NT_NFourier_single_scattering():
    """The NT corrections include the single scattering in every Fourier mode. In an atmosphere which scatters little
    the single scattering dominates, so `NFourier < NLeg` may change the intensity only by
    the multiple scattering in the dropped Fourier modes at the quadrature nodes and at
    arbitrary `mu` (`interpolate_mu=True`)."""
    print()
    for interpolate_mu in (False, True):
        args = (mu_eval, tau_eval, phi_eval) if interpolate_mu else (tau_eval, phi_eval)
        args_top = (mu_eval, tau_top, phi_eval) if interpolate_mu else (tau_top, phi_eval)
        u = {
            NFourier: PythonicDISORT.pydisort(
                tau_arr, 1e-3 * omega_arr,
                Leg_coeffs_all,
                mu0, I0, phi0,
                NQuad,
                f_arr=f_arr,
                NT_cor=True,
                NFourier=NFourier,
                interpolate_mu=interpolate_mu,
            )[-1]
            for NFourier in (NQuad, NQuad // 2, 1)
        }
        for NFourier in (NQuad // 2, 1):
            for tau_derivative_order in (0, -1, 1):
                ref = u[NQuad](*args, tau_derivative_order)
                res = u[NFourier](*args, tau_derivative_order)
                if tau_derivative_order == -1:
                    ref = ref - u[NQuad](*args_top, -1)
                    res = res - u[NFourier](*args_top, -1)
                diff = np.max(np.abs(res - ref))
                print(
                    f"interpolate_mu={interpolate_mu}, NFourier={NFourier}, order {tau_derivative_order}: "
                    f"max diff {diff:.2e}, relative to max {diff / np.max(np.abs(ref)):.2e}"
                )
                assert diff <= 1e-3 * np.max(np.abs(ref))



def test_NT_inapplicable():
    """Without a beam, delta-M scaling, scattering or a truncated phase function,
    `NT_cor=True` must warn and leave the intensity as it is."""
    for omega_arr_case, Leg_coeffs_all_case, I0_case, f_arr_case in (
        (omega_arr, Leg_coeffs_all, 0, f_arr),
        (omega_arr, Leg_coeffs_all, I0, 0),
        (0 * omega_arr, Leg_coeffs_all, I0, f_arr),
        (omega_arr, Leg_coeffs_all[:, :NQuad], I0, f_arr),
    ):
        args = (tau_arr, omega_arr_case, Leg_coeffs_all_case, mu0, I0_case, phi0, NQuad)
        ref = PythonicDISORT.pydisort(*args, b_neg=1, f_arr=f_arr_case)[4](tau_eval, phi_eval)
        with pytest.warns(UserWarning, match="NT_cor"):
            u = PythonicDISORT.pydisort(*args, b_neg=1, f_arr=f_arr_case, NT_cor=True)[4]
        assert np.array_equal(u(tau_eval, phi_eval), ref)


# ===== Identity tests =====

def test_interp_NT_antiderivative():
    """The antiderivative branch of the corrections at evaluation points must
    integrate correctly over each layer."""
    u = _pydisort(True, interpolate_mu=True)[4]
    diff, tol = _compare_antiderivative(lambda tau, *args: u(mu_eval, tau, phi_eval, *args), tau_arr)
    assert diff <= tol


def test_NT_derivative():
    """The tau-derivative of the corrected intensity must match central finite differences of it,
    at the quadrature nodes and at arbitrary `mu` (`interpolate_mu=True`), including at the
    removable singularities of the corrections."""
    tau_interior = np.random.default_rng(1).uniform(0.01, tau_arr[-1] - 0.01, 8)
    u_nodes = _pydisort(True)[4]
    diff, tol = _compare_derivative(lambda tau, *args: u_nodes(tau, phi_eval, *args), tau_interior)
    assert diff <= tol

    u = _pydisort(True, interpolate_mu=True)[4]
    mu = np.append(mu_eval, -mu0)
    diff, tol = _compare_derivative(lambda tau, *args: u(mu, tau, phi_eval, *args), tau_interior)
    assert diff <= tol


# ===== Singularity tests =====

def test_interp_NT_singularity_continuity():
    """The NT corrections' removable singularities at mu = -mu0 (TMS) and at the
    IMS-scaled -mu0 are handled exactly by the phi-kernel formulations: evaluating
    exactly AT the singular angles must give finite values matching the limit of
    nearby evaluations to increasing accuracy."""
    u_interpol_eval = _pydisort(True, interpolate_mu=True)[4]

    # An IMS-scaled mu0: the whole-atmosphere average below equals the BOTTOM-boundary
    # set of `pydisort`'s per-boundary NT statics (which weight by layer optical
    # thickness following DISORT's `SECSCA`), so it is a removable-singularity candidate
    # for evaluation points in the last layer
    thickness_arr = np.diff(tau_arr, prepend=0)
    sum1 = np.sum(omega_arr * thickness_arr)
    omega_avg = sum1 / tau_arr[-1]
    sum2 = np.sum(f_arr * omega_arr * thickness_arr)
    f_avg = sum2 / sum1
    scaled_mu0 = mu0 / (1 - omega_avg * f_avg)

    for mu_sing in (-mu0, -scaled_mu0):
        if mu_sing < -1:
            continue
        vals_at = u_interpol_eval(np.array([mu_sing]), tau_eval, phi_eval)
        assert np.all(np.isfinite(vals_at))
        scale = np.max(np.abs(vals_at))
        for eps, rtol in ((1e-6, 1e-3), (1e-9, 1e-6), (1e-12, 1e-9)):
            vals_near = u_interpol_eval(np.array([mu_sing * (1 + eps)]), tau_eval, phi_eval)
            assert np.allclose(vals_near, vals_at, rtol=0, atol=rtol * scale)


def test_NT_tau_continuity_at_layer_boundaries():
    """The NT-corrected intensity must be continuous in `tau` across layer boundaries
    of an inhomogeneous atmosphere. This exercises the IMS boundary-blending scheme
    (the correction's per-boundary optical-property averages follow DISORT's `SECSCA`
    at the layer boundaries and are blended/interpolated linearly in `tau` within each layer)."""
    u_interpol_eval = _pydisort(True, interpolate_mu=True)[4]

    scale = np.max(np.abs(u_interpol_eval(mu_eval, tau_eval, phi_eval)))
    eps = 1e-11
    for tau_b in tau_arr[:-1]:
        above = u_interpol_eval(mu_eval, np.array([tau_b - eps]), phi_eval)
        below = u_interpol_eval(mu_eval, np.array([tau_b + eps]), phi_eval)
        assert np.allclose(above, below, rtol=0, atol=1e-8 * scale)


def test_NT_mu0_at_quadrature_node():
    """`pydisort` no longer forbids `mu0` from coinciding with a quadrature node when
    `NT_cor=True`; the corrected intensity must be finite there and continuous in `mu0`."""
    mu_q = PythonicDISORT.subroutines.Gauss_Legendre_quad(NQuad // 2)[0]
    mu0_sing = mu_q[2]

    def solve(m0):
        return PythonicDISORT.pydisort(
            tau_arr, omega_arr,
            Leg_coeffs_all,
            m0, I0, phi0,
            NQuad,
            f_arr=f_arr,
            NT_cor=True,
        )[4]

    u_at = solve(mu0_sing)(tau_eval, phi_eval)
    assert np.all(np.isfinite(u_at))
    u_near = solve(mu0_sing * (1 + 1e-9))(tau_eval, phi_eval)
    assert np.allclose(u_near, u_at, rtol=0, atol=1e-6 * np.max(np.abs(u_at)))
