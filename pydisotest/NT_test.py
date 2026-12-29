import numpy as np
from PythonicDISORT.subroutines import Gauss_Legendre_quad
from shared_setup import (
    NQuad, PROBLEM, assert_small, beam_depth, delta_M, lowest_layers, mu_arr, mu_eval, phase_function, phi0, phi_eval,
    phi_nodes, pseudo_spherical, relative_difference, solve, tau_arr, tau_eval,
)
from math import pi
import pytest

# ============================================================================================================
# Test Problem NT: the Nakajima-Tanaka corrections of the intensity
# ============================================================================================================
# TMS restores the single scattering which the solver neglects. IMS reduces the error which remains around the direct beam.
# See `D_test.py` and `I_test.py` for their tau-derivatives and antiderivatives


def TMS(problem, mu, tau):
    """The single scattering which the solver neglects, because delta-M scaling and `NFourier` truncate the phase function:
    the integral along the line of sight which arrives at `tau` in the direction `mu, phi_eval`."""
    vertical = {**problem, "mu0": 1, "radii_arr": np.array([])}  # The depth along an overhead beam is the vertical one
    modes = np.arange(problem.get("NFourier", NQuad))[:, None]
    tau_arr_with_0 = np.append(0, problem["tau_arr"])
    intensity = np.zeros(phi_eval.size)
    for l, (omega, f, Leg_coeffs) in enumerate(zip(problem["omega_arr"], problem["f_arr"], problem["Leg_coeffs_all"])):
        exact = phase_function(Leg_coeffs, mu, phi_eval, -problem["mu0"], phi0)
        # The solver has `NQuad` coefficients, without the fraction `f_arr`, and the first `NFourier` modes in `phi`
        solver = phase_function(Leg_coeffs[:NQuad] - f, mu, phi_nodes, -problem["mu0"], phi0)
        solver_modes = np.mean(solver * np.cos(modes * (phi_nodes - phi0)), axis=1) * (2 - (modes[:, 0] == 0))
        neglected = exact - solver_modes @ np.cos(modes * (phi_eval - phi0))
        # The part of the line of sight in layer l. What comes from more than 60 optical depths away is negligible
        start, end = np.clip([tau, tau + 60 * mu], tau_arr_with_0[l], tau_arr_with_0[l + 1])
        if start != end:
            t, weights = Gauss_Legendre_quad(100, start, end)
            attenuation = (beam_depth(vertical, t, True) - beam_depth(vertical, tau, True)) / mu + beam_depth(problem, t, True)
            intensity += omega * problem["I0"] / (4 * pi) * neglected * (np.exp(-attenuation) @ weights / mu)
    return intensity


def IMS(problem, mu, tau):
    """The IMS correction for downward `mu` as defined in section 3.7.2 of the Comprehensive Documentation: between the
    layer boundaries it is interpolated between the corrections with the averages over the layers above each boundary."""
    tau_arr_with_0 = np.append(0, problem["tau_arr"])
    scattering = problem["omega_arr"] * np.diff(tau_arr_with_0)
    residual = problem["Leg_coeffs_all"].copy()  # The part of the phase function which delta-M scaling removes
    residual[:, :NQuad] = problem["f_arr"][:, None]

    def with_averages_above(boundary):
        k = max(boundary, 1)  # Number of layers above
        peak = np.sum((scattering * problem["f_arr"])[:k])
        if peak == 0:
            return np.zeros(phi_eval.size)
        fraction = peak / tau_arr_with_0[k]
        coeffs = scattering[:k] @ residual[:k] / peak
        mu0 = problem["mu0"] / (1 - fraction)
        t, weights = Gauss_Legendre_quad(100, 0, tau)
        chi = (t * np.exp(-t / mu0 + (tau - t) / mu)) @ weights / (mu0 * -mu)
        p = phase_function(2 * coeffs - coeffs**2, mu, phi_eval, -problem["mu0"], phi0)
        return problem["I0"] / (4 * pi) * fraction**2 / (1 - fraction) * p * chi

    l = np.searchsorted(problem["tau_arr"], tau)
    weight = (tau - tau_arr_with_0[l]) / (tau_arr_with_0[l + 1] - tau_arr_with_0[l])
    return (1 - weight) * with_averages_above(l) + weight * with_averages_above(l + 1)


def singular_directions(problem):
    """The downward `mu` for which the closed forms of the corrections are 0 / 0."""
    thickness_arr = np.diff(problem["tau_arr"], prepend=0)
    scaled_thickness_arr = (1 - problem["omega_arr"] * problem["f_arr"]) * thickness_arr
    # TMS: the direction of the beam, which depends on the layer if there is `radii_arr`
    mu_TMS = scaled_thickness_arr / np.diff(beam_depth(problem, problem["tau_arr"], delta_scaled=True), prepend=0)
    # IMS: `mu0 / (1 - fraction)` with the fraction of `with_averages_above`, for each layer boundary
    mu_IMS = problem["mu0"] * problem["tau_arr"] / np.cumsum(scaled_thickness_arr)
    return -np.append(mu_TMS, mu_IMS)


CASES = {
    "plane-parallel": {},
    "one layer": lowest_layers(1, **delta_M),
    "two layers": lowest_layers(2, **delta_M),
    # REVIEW (2026-12-29): changed case: the beam now grows downward in the second layer
    "pseudo-spherical": pseudo_spherical,
    "NFourier = 1": dict(NFourier=1),
    "NFourier = 3": dict(NFourier=3),
    "thick layers": lowest_layers(2, **delta_M, tau_arr=300 * tau_arr, mu0=0.1),
}


@pytest.mark.parametrize("case", CASES)
def test_NT_corrections(case):
    """Do the NT corrections add the single scattering which the solver neglects (TMS) and, only downward and without
    `radii_arr`, subtract the IMS correction?

    Compared against: the integrals which define them, by quadrature along each line of sight.
    Catches: the IMS correction added (until version 1.9) or with the wrong averages (1.7), the modes beyond `NFourier` lost
    (2.0.1), 0 / 0 in thick atmospheres (1.5) or where the direct beam grows downward (2.0.4).
    If it fails: look in `_NT_corrections.py`. Upward and for "pseudo-spherical" there is only TMS, see `_TMS_correction`; so
    if these pass, see `_IMS_correction` and its averages over the layers. If only upward fails, see how the atmosphere is
    turned upside down for it. If only "interpolate_mu" fails, the reason may be the directions for which the closed forms
    are 0 / 0.
    """
    changes = {**delta_M, **CASES[case]}
    problem = {**PROBLEM, **changes}
    tau = np.append(tau_eval, problem["tau_arr"])
    mu_interpolated = np.append(mu_eval, singular_directions(problem))
    differences = {}
    for name, interpolate_mu, mu in (("nodes", False, mu_arr), ("interpolate_mu", True, mu_interpolated)):
        points = (mu, tau, phi_eval) if interpolate_mu else (tau, phi_eval)
        corrections = np.array([[TMS(problem, m, t) for t in tau] for m in mu])
        if case != "pseudo-spherical":
            corrections[mu < 0] -= [[IMS(problem, m, t) for t in tau] for m in mu[mu < 0]]
        reference = solve(**changes, interpolate_mu=interpolate_mu)[-1](*points) + corrections
        result = solve(**changes, interpolate_mu=interpolate_mu, NT_cor=True)[-1](*points)
        differences[f"{name}, upward"] = relative_difference(result[mu > 0], reference[mu > 0])
        differences[f"{name}, downward"] = relative_difference(result[mu < 0], reference[mu < 0])
    assert_small(differences)


INAPPLICABLE = {
    "no beam": dict(I0=0),
    "no delta-M scaling": dict(f_arr=0),
    "no scattering": dict(omega_arr=np.zeros(3)),
    "no more coefficients than the solver uses": dict(Leg_coeffs_all=delta_M["Leg_coeffs_all"][:, :NQuad]),
}


@pytest.mark.parametrize("case", INAPPLICABLE)
def test_NT_inapplicable(case):
    """If there is nothing to correct, does `NT_cor=True` warn and change nothing?

    If it fails: look at the beginning of `_NT_corrections.py`.
    """
    changes = {**delta_M, "b_neg": 1, **INAPPLICABLE[case]}
    with pytest.warns(UserWarning, match="`NT_cor=True` has no effect"):
        u = solve(**changes, NT_cor=True)[-1]
    assert np.array_equal(u(tau_eval, phi_eval), solve(**changes)[-1](tau_eval, phi_eval))
