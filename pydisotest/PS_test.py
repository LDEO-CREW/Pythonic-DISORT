import numpy as np
from scipy.integrate import quad, quad_vec
import PythonicDISORT
from PythonicDISORT.subroutines import _compare, _compare_antiderivative, _compare_derivative
from math import pi
import pytest

# ============================================================================================================
# Test Problem PS: Pseudo-spherical correction (`radii_arr`)
# ============================================================================================================
# This subsumes test problem 16 of Stamnes' DISORT (`disotest.f90`), see case C of `test_PS_vs_Stamnes_DISORT`

# Six layers between an altitude of 60 km and the surface of the Earth, with the sun 5 degrees above the horizon
earth_radius = 6371
altitudes = np.array([60, 40, 25, 15, 8, 3, 0])
radii_arr = earth_radius + altitudes
tau_arr = np.array([0.05, 0.15, 0.4, 0.9, 1.6, 2.5])
NLayers = tau_arr.size
omega_arr = np.array([0.99, 0.95, 0.9, 0.97, 0.85, 0.9])
NQuad = 16
mu0 = np.cos(85 * pi / 180)
I0 = 1
phi0 = 1
albedo = 0.2

# A: Rayleigh-like scattering; B: Henyey-Greenstein scattering
Leg_coeffs_all_A = np.zeros((NLayers, NQuad + 1))
Leg_coeffs_all_A[:, 0] = 1
Leg_coeffs_all_A[:, 2] = 0.1
Leg_coeffs_all_B = np.array([0.2, 0.5, 0.7, 0.8, 0.75, 0.6])[:, None] ** np.arange(NQuad + 1)[None, :]

# Test points: one optical depth inside each layer, none of which is on a layer boundary; |mu| >= 0.01 since closer
# to the horizon the finite differences of `test_PS_derivatives` are inaccurate
rng = np.random.default_rng(0)  # Seed the RNG
tau_test_arr = tau_arr - rng.uniform(0.1, 0.9, NLayers) * np.diff(tau_arr, prepend=0)
phi_arr = rng.uniform(0, 2 * pi, 3)
mu_test_arr = np.repeat([-1, 1], 4) * rng.uniform(0.01, 1, 8)

# C: test problem 16 of Stamnes' DISORT: 13 Rayleigh layers at 412 nm between an altitude of 70 km and a black
# surface, nearly conservative scattering, 30 streams, the same sun
radii_arr_C = earth_radius + np.array([70, 50, 40, 30, 24, 20, 16, 12, 10, 8, 6, 4, 2, 0])
tau_arr_C = np.cumsum([
    0.234663486e-03, 0.765681267e-03, 0.315219164e-02, 0.598260760e-02, 0.857555866e-02, 0.162254870e-01,
    0.301396251e-01, 0.226671547e-01, 0.286127925e-01, 0.357458740e-01, 0.442614332e-01, 0.543503761e-01,
    0.665201172e-01,
])
NQuad_C = 30
Leg_coeffs_all_C = np.zeros((tau_arr_C.size, NQuad_C + 1))
Leg_coeffs_all_C[:, 0] = 1
Leg_coeffs_all_C[:, 2] = 0.47821149 / 5


def _pydisort_C(**kwargs):
    kwargs.setdefault("radii_arr", radii_arr_C)
    return PythonicDISORT.pydisort(
        tau_arr_C, np.full(tau_arr_C.size, 0.99999),
        Leg_coeffs_all_C,
        mu0, I0, 0,
        NQuad_C,
        **kwargs,
    )


def _pydisort(Leg_coeffs_all, **kwargs):
    kwargs.setdefault("radii_arr", radii_arr)
    return PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, phi0,
        NQuad,
        f_arr=Leg_coeffs_all[:, NQuad],
        BDRF=[albedo],
        **kwargs,
    )


# ===== Accuracy tests =====

@pytest.mark.parametrize("case", ["A", "B", "C"])
def test_PS_vs_Stamnes_DISORT(case):
    # Stamnes' DISORT (single precision) with DO_PSEUDO_SPHERE = TRUE, EARTH_RADIUS = `earth_radius`, H_LYR =
    # `altitudes`, a Lambertian surface and USRANG = TRUE, at the top and bottom of the atmosphere and random test
    # points (`PS_test.ipynb`); in case C also at the test points of test problem 16 and in the direction of the beam.
    # Stamnes' DISORT always delta-M scales with the moment of degree NSTR, which is zero in cases A and C.
    # Case C is test problem 16 of Stamnes' DISORT, which evaluates only the upward intensities at the top of the
    # atmosphere; here both hemispheres (including the direction of the beam), depths down to the surface and the
    # fluxes are compared too.
    # With delta-M scaling (case B), Stamnes' DISORT attenuates the direct beam with the layer cosines of the
    # delta-scaled atmosphere, whereas PythonicDISORT uses the slant optical depth of the unscaled atmosphere.
    # The tau-derivative of the net flux is not compared, see `run_disort` in `PS_test.ipynb`.
    print()
    solve = {
        "A": lambda **kwargs: _pydisort(Leg_coeffs_all_A, **kwargs),
        "B": lambda **kwargs: _pydisort(Leg_coeffs_all_B, **kwargs),
        "C": _pydisort_C,
    }[case]
    results = dict(np.load("Stamnes_results/PS" + case + "_test.npz"))
    mu_arr, flux_up, flux_down, u0, u = solve()
    u_at_mu = solve(interpolate_mu=True)[-1]
    errors, tols = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    assert all(np.all(errors[name] <= tols[name]) for name in errors)

    # The plane-parallel solution is far from these results, i.e. the correction matters for this test
    flup = results["flup"]
    _, flux_up_PP, _, _, _ = solve(radii_arr=np.array([]))
    max_diff = np.max(np.abs(flux_up_PP(results["utau"]) - flup))
    assert max_diff / np.max(np.abs(flup)) > 5e-2


# ===== Consistency tests =====

def test_PS_plane_parallel_limits():
    # The correction vanishes as the radii grow, and for an overhead sun
    print()
    for kwargs in ({}, {"interpolate_mu": True}):
        args = (mu_test_arr,) if kwargs else ()
        for mu0_test, radii_test in ((mu0, 1e12 * earth_radius + altitudes), (1, radii_arr)):
            outputs = []
            for radii in (np.array([]), radii_test):
                outputs.append(
                    PythonicDISORT.pydisort(
                        tau_arr, omega_arr,
                        Leg_coeffs_all_B,
                        mu0_test, I0, phi0,
                        NQuad,
                        f_arr=Leg_coeffs_all_B[:, NQuad],
                        BDRF=[albedo],
                        radii_arr=radii,
                        **kwargs,
                    )
                )
            (_, Fp, Fm, _, u), (_, Fp_PS, Fm_PS, _, u_PS) = outputs
            for tau_derivative_order in (0, -1, 1):
                assert np.allclose(Fp_PS(tau_test_arr, tau_derivative_order), Fp(tau_test_arr, tau_derivative_order), rtol=1e-8)
                assert np.allclose(Fm_PS(tau_test_arr, tau_derivative_order), Fm(tau_test_arr, tau_derivative_order), rtol=1e-8)
                ref = u(*args, tau_test_arr, phi_arr, tau_derivative_order)
                res = u_PS(*args, tau_test_arr, phi_arr, tau_derivative_order)
                assert np.max(np.abs(res - ref)) < 1e-8 * np.max(np.abs(ref))


def test_PS_NT():
    print()
    # With the pseudo-spherical correction the NT corrections exclude the IMS correction, which applies only to
    # downward directions. In the plane-parallel limit the upward intensities therefore match those with the
    # plane-parallel NT corrections, and the downward intensities do not.
    Leg_coeffs_all = np.array([0.2, 0.5, 0.7, 0.8, 0.75, 0.6])[:, None] ** np.arange(2 * NQuad)[None, :]
    u_PS = _pydisort(Leg_coeffs_all, NT_cor=True, radii_arr=1e12 * earth_radius + altitudes)[-1](tau_test_arr, phi_arr)
    u_PP = _pydisort(Leg_coeffs_all, NT_cor=True, radii_arr=np.array([]))[-1](tau_test_arr, phi_arr)
    N = NQuad // 2
    assert np.max(np.abs(u_PS[:N] - u_PP[:N])) < 1e-8 * np.max(np.abs(u_PP[:N]))
    assert not np.allclose(u_PS[N:], u_PP[N:])


# ===== Identity tests =====

def test_PS_direct_beam():
    # The direct flux is mu0 * I0 * exp(-slant optical depth); at the layer boundaries the slant optical depth
    # is the sum over the layers above of their optical thickness times the slant-to-vertical ratio of the path
    # of the beam across them, which is computed here from the geometry of the spherical shells
    print()
    flux_down = _pydisort(Leg_coeffs_all_B)[2]
    thickness_arr = np.diff(tau_arr, prepend=0)
    for l in range(NLayers):
        closest = radii_arr[l + 1] * np.sqrt(1 - mu0**2)  # Closest distance of the beam to the centre of the Earth
        along_beam = np.sqrt(radii_arr[: l + 2] ** 2 - closest**2)
        slant_tau = np.sum(thickness_arr[: l + 1] * -np.diff(along_beam) / -np.diff(radii_arr[: l + 2]))
        assert np.abs(flux_down(tau_arr[l])[1] - mu0 * I0 * np.exp(-slant_tau)) <= 1e-12 * mu0 * I0
    assert np.abs(flux_down(0)[1] - mu0 * I0) <= 1e-12 * mu0 * I0


def test_PS_derivatives():
    # The tau-derivative against central finite differences, and the tau-integral over each layer
    # (telescoping idiom) against adaptive quadrature; the intensities include the NT (TMS) corrections
    print()
    mu_arr, flux_up, flux_down, u0, u = _pydisort(Leg_coeffs_all_B, NT_cor=True)
    u_at_mu = _pydisort(Leg_coeffs_all_B, NT_cor=True, interpolate_mu=True)[-1]
    funcs = (
        flux_up,
        lambda tau, *args: flux_down(tau, *args)[0],
        lambda tau, *args: flux_down(tau, *args)[1],
        lambda tau, *args: u(tau, phi_arr, *args),
        lambda tau, *args: u_at_mu(mu_test_arr, tau, phi_arr, *args),
    )
    for func in funcs:
        diff, tol = _compare_derivative(func, tau_test_arr)
        assert diff <= tol
        diff, tol = _compare_antiderivative(func, tau_arr)
        assert diff <= tol


def test_PS_TMS():
    # With the pseudo-spherical correction the NT corrections are the TMS correction: the intensity singly scattered
    # from the beam by the difference between the full phase function (divided by 1 - f) and its delta-M truncation.
    # It is compared against adaptive quadrature along each line of sight, with the beam computed from the geometry
    # of the spherical shells, also at the downward directions of the beam in each layer (removable singularities).
    print()
    Leg_coeffs_all = Leg_coeffs_all_B
    f_arr = Leg_coeffs_all[:, NQuad]
    ell = np.arange(NQuad + 1)

    # The delta-scaled atmosphere, the slant optical depth of the beam at its layer boundaries (as in
    # `test_PS_direct_beam`) and the cosine of the beam in each layer
    scale_tau = 1 - omega_arr * f_arr
    scaled_thickness_arr = scale_tau * np.diff(tau_arr, prepend=0)
    scaled_tau_arr_with_0 = np.concatenate([[0], np.cumsum(scaled_thickness_arr)])
    slant_tau_arr_with_0 = np.zeros(NLayers + 1)
    for l in range(NLayers):
        closest = radii_arr[l + 1] * np.sqrt(1 - mu0**2)
        along_beam = np.sqrt(radii_arr[: l + 2] ** 2 - closest**2)
        slant_tau_arr_with_0[l + 1] = np.sum(
            scaled_thickness_arr[: l + 1] * -np.diff(along_beam) / -np.diff(radii_arr[: l + 2])
        )
    mu0_arr = scaled_thickness_arr / np.diff(slant_tau_arr_with_0)

    # Weighted Legendre coefficients of the source function of each layer, without the beam
    coeffs = (2 * ell + 1) * Leg_coeffs_all / (1 - f_arr)[:, None]
    coeffs[:, :NQuad] = (2 * ell[:NQuad] + 1) * (f_arr / (1 - f_arr))[:, None]
    coeffs *= ((1 - f_arr) / scale_tau * omega_arr * I0 / (4 * pi))[:, None]

    def TMS(mu, tau):
        nu = -mu * mu0 + np.sqrt((1 - mu**2) * (1 - mu0**2)) * np.cos(phi_arr - phi0)
        source = np.polynomial.legendre.legval(nu, coeffs.T)  # (NLayers, Nphi)
        scaled_tau = np.interp(tau, np.concatenate([[0], tau_arr]), scaled_tau_arr_with_0)
        total = np.zeros(phi_arr.size)
        for l in range(NLayers):
            top, bottom = scaled_tau_arr_with_0[l], scaled_tau_arr_with_0[l + 1]
            lo, hi = (max(top, scaled_tau), bottom) if mu > 0 else (top, min(bottom, scaled_tau))
            if lo < hi:
                total += quad_vec(
                    lambda t: source[l]
                    * np.exp(-slant_tau_arr_with_0[l] - (t - top) / mu0_arr[l] + (scaled_tau - t) / mu)
                    / abs(mu),
                    lo, hi, epsabs=0, epsrel=1e-12,
                )[0]
        return total

    mu_arr, _, _, _, u_NT = _pydisort(Leg_coeffs_all, NT_cor=True)
    u = _pydisort(Leg_coeffs_all)[-1]
    u_at_mu_NT = _pydisort(Leg_coeffs_all, NT_cor=True, interpolate_mu=True)[-1]
    u_at_mu = _pydisort(Leg_coeffs_all, interpolate_mu=True)[-1]
    mu_eval = np.concatenate([mu_test_arr, -mu0_arr])
    for taus in (tau_test_arr, tau_test_arr[2:3]):  # many layers, and a single one (different code paths)
        for mus, result in (
            (mu_arr, u_NT(taus, phi_arr) - u(taus, phi_arr)),
            (mu_eval, u_at_mu_NT(mu_eval, taus, phi_arr) - u_at_mu(mu_eval, taus, phi_arr)),
        ):
            ref = np.array([[TMS(mu, tau) for tau in taus] for mu in mus])
            assert np.max(np.abs(np.reshape(result, ref.shape) - ref)) < 1e-12 * np.max(np.abs(ref))


# ===== Input-handling tests =====

def test_PS_input_checks():
    print()
    with pytest.raises(ValueError):
        _pydisort(Leg_coeffs_all_B, radii_arr=radii_arr[:-1])   # One radius per layer boundary is required
    with pytest.raises(ValueError):
        _pydisort(Leg_coeffs_all_B, radii_arr=radii_arr[::-1])  # The radii must decrease from top to bottom
    with pytest.raises(ValueError):
        _pydisort(Leg_coeffs_all_B, radii_arr=altitudes)        # Altitudes are not radii: the bottom one is zero
