import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import Gauss_Legendre_quad, generate_emissivity_from_BDRF
from shared_setup import (
    BDRF_function, BDRF_modes, N, NQuad, PROBLEM, Rayleigh, assert_small, b_neg_function, b_pos_function, beam_depth,
    delta_M, layer_tops, lowest_layers, mu_arr, mu_eval, mu_nodes, mu_weights, output_functions, phase_function, phi0,
    phi_eval, phi_nodes, pseudo_spherical, quadratic_source, relative_difference, small_planet, solve, tau_arr,
    tau_derivative, tau_eval, varies_between_nodes,
)
from math import pi
import pytest

# ============================================================================================================
# The solver: do the outputs solve the mathematical problem which was posed?
# ============================================================================================================
# The first three tests need no reference solution. They verify the outputs mathematically, by
# substituting them into the equations which define the problem:
#   1. `test_RTE`: inside each layer the intensity solves the radiative transfer equation
#   2. `test_boundary_conditions`: it satisfies the boundary conditions and is continuous between the layers
#   3. `test_fluxes`: the fluxes are its integrals over the directions
#
# The tests integrate the scattering and the reflection directly over the directions, without the solver's Fourier modes and
# eigenvectors, so as not to repeat its mistakes. They use as many streams as the solver, so they do not tell whether a
# problem needs more.

# {test ID: the arguments of `pydisort` that differ from the setup stored in the dictionary `PROBLEM` in `shared_setup.py`}
# The comment above each group names the code to suspect if that group fails.
CASES = {
    # `_solve_for_gen_and_part_sols.py`; `scattered_mode_counts` in `_assemble_intensity_and_fluxes.py`;
    # `_asso_leg_table` in `subroutines.py`
    "beam": {},
    "vertical beam": dict(mu0=1),
    "isotropic scattering": dict(Leg_coeffs_all=np.ones((3, 1)), NLeg=1),
    "negative phase function coefficients": dict(Leg_coeffs_all=np.array([-0.7, -0.5, -0.6])[:, None] ** np.arange(NQuad)),
    "non-scattering layer": dict(omega_arr=np.array([0.9, 0, 0.8]), s_poly_coeffs=quadratic_source),
    # `_solve_for_coeffs.py`
    "one layer": lowest_layers(1, s_poly_coeffs=quadratic_source),
    "two layers": lowest_layers(2, s_poly_coeffs=quadratic_source),
    # `s_poly_coeffs` in `pydisort.py`; `_mathscr_v_coeffs` in `subroutines.py`
    "constant source in one layer": dict(I0=0, mu0=0, s_poly_coeffs=np.array([[0], [2], [0]])),
    "linear source": dict(I0=0, s_poly_coeffs=np.array([[0, 0.5], [0, 0.3], [0, 0.1]])),
    "quadratic source": dict(I0=0, s_poly_coeffs=quadratic_source),
    # `compute_BC_Fourier_modes` in `subroutines.py`; `_boundary_beyond` in `_assemble_intensity_and_fluxes.py`
    "boundary sources": dict(I0=0, b_pos=b_pos_function, b_neg=b_neg_function),
    "boundary source which varies between the nodes": dict(I0=0, b_neg=varies_between_nodes),
    # `NBDRF` in `pydisort.py`; `compute_BDRF_Fourier_modes` in `subroutines.py`; `_solve_for_coeffs.py`; `_boundary_beyond`
    "black surface": dict(BDRF=[]),
    "BDRF as a list": dict(BDRF=BDRF_modes, b_neg=b_neg_function),
    "BDRF as a function": dict(BDRF=BDRF_function, b_neg=b_neg_function),
    "BDRF as a function, Rayleigh scattering": dict(**Rayleigh, BDRF=BDRF_function),
    "BDRF as a function, Rayleigh scattering, no beam": dict(**Rayleigh, BDRF=BDRF_function, b_neg=b_neg_function, I0=0),
    "functions which return a constant": dict(
        BDRF=lambda mu, neg_mup, dphi: 0.2, b_pos=lambda mu, phi: 0.3, b_neg=lambda mu, phi: 0.1
    ),
    # `f_arr` in `pydisort.py`; `affine_transform_poly_coeffs` in `subroutines.py`; `_boundary_beyond`
    "delta-M scaling": delta_M,
    "delta-M scaling, linear source": dict(**delta_M, I0=0, s_poly_coeffs=quadratic_source[:, :2]),
    "delta-M scaling, quadratic source": dict(**delta_M, I0=0, s_poly_coeffs=quadratic_source),
    "delta-M scaling, boundary functions": dict(**delta_M, b_pos=b_pos_function, b_neg=b_neg_function, BDRF=BDRF_function),
    # `compute_Chapman_factors` in `subroutines.py`; `mu0`, `mu0_arr` and `scaled_mu0_arr` may be mixed up anywhere
    "pseudo-spherical": dict(**delta_M, **pseudo_spherical),
    # REVIEW (2026-12-29): new case
    # If only this one fails: `reflected_beam`, and `mu0` in the BDRF
    "pseudo-spherical, boundary functions": dict(
        **delta_M, **small_planet, b_pos=b_pos_function, b_neg=b_neg_function, BDRF=BDRF_function
    ),
}


def intensities(case):
    """Solves the case without and with `interpolate_mu`, and returns both intensities in the 
    same form so that the tests can loop over them."""
    u_nodes = solve(**CASES[case])[-1]
    u = solve(**CASES[case], interpolate_mu=True)[-1]
    return {
        "nodes": (mu_arr, lambda tau: u_nodes(tau, phi_eval)),
        "interpolate_mu": (mu_eval, lambda tau: u(mu_eval, tau, phi_eval)),
    }


def source_function(problem, u_nodes, mu, tau):
    """What the atmosphere scatters and emits at `tau` into the directions `mu, phi_eval`, per unit optical depth."""
    l = np.searchsorted(problem["tau_arr"], tau)
    # With delta-M scaling the fraction `f_arr` of the scattering counts as not scattered
    omega, f = problem["omega_arr"][l], problem["f_arr"][l]
    Leg_coeffs = (problem["Leg_coeffs_all"][l, : problem.get("NLeg", NQuad)] - f) / (1 - f)
    # The axes of `p` are those of `mu`, `phi_eval`, `mu_arr` and `phi_nodes`
    p = phase_function(Leg_coeffs, mu[:, None, None, None], phi_eval[:, None, None], mu_arr[:, None], phi_nodes)
    diffuse = np.mean(p * u_nodes(tau, phi_nodes), axis=-1) @ np.tile(mu_weights, 2) / 2
    p_beam = phase_function(Leg_coeffs, mu[:, None], phi_eval, -problem["mu0"], phi0)
    direct = problem["I0"] / (4 * pi) * p_beam * np.exp(-beam_depth(problem, tau, delta_scaled=True))
    emission = (1 - omega) * np.polyval(problem["s_poly_coeffs"][l][::-1], tau)
    return omega * (1 - f) * (diffuse + direct) + emission


@pytest.mark.parametrize("case", CASES)
def test_RTE(case):
    """Inside each layer does the intensity solve the radiative transfer equation, `mu * du/dtau = extinction * u - sources`?

    Compared against: the equation itself, with the scattering from quadrature of the intensity over all directions.
    If it fails: `CASES` says where to look for each test ID. If most fail, look for what they share, probably in
    `_solve_for_gen_and_part_sols.py`; if they fail only with `interpolate_mu`, in `_IotS.py`.
    """
    problem = {**PROBLEM, **CASES[case]}
    u_nodes = solve(**CASES[case])[-1]
    extinction = 1 - (problem["omega_arr"] * problem["f_arr"])[np.searchsorted(problem["tau_arr"], tau_eval)]
    differences = {}
    for name, (mu, intensity) in intensities(case).items():
        sources = np.stack([source_function(problem, u_nodes, mu, tau) for tau in tau_eval], axis=1)
        values = intensity(tau_eval)
        residual = mu[:, None, None] * tau_derivative(intensity, tau_eval) - extinction[:, None] * values + sources
        differences[name] = np.max(np.abs(residual)) / np.max(np.abs(values))
    assert_small(differences, 1e-9)


def BDRF_values(BDRF, mu, neg_mup, dphi):
    """The BDRF, which is a function or the list of its Fourier modes, with axes for `mu`, `neg_mup` and `dphi`."""
    if callable(BDRF):
        return np.broadcast_to(BDRF(mu[:, None, None], neg_mup[:, None], dphi), (mu.size, neg_mup.size, dphi.size))
    values = np.zeros((mu.size, neg_mup.size, dphi.size))
    for m, mode in enumerate(BDRF):
        mode_values = mode(mu, neg_mup) if callable(mode) else np.full((mu.size, neg_mup.size), mode)
        values += mode_values[:, :, None] * np.cos(m * dphi)
    return values


def surface_reflection(problem, u_nodes, mu):
    """What the surface reflects of the direct beam and of the diffuse radiation into the directions `mu, phi_eval`."""
    BDRF, mu0, tau_BoA = problem["BDRF"], problem["mu0"], problem["tau_arr"][-1]
    direct = mu0 * problem["I0"] / pi * np.exp(-beam_depth(problem, tau_BoA, delta_scaled=True))
    reflected = direct * BDRF_values(BDRF, mu, np.array([mu0]), phi0 - phi_eval)[:, 0]
    diffuse = u_nodes(tau_BoA, phi_nodes)[N:]
    for j, phi in enumerate(phi_eval):
        average_over_phi = np.mean(BDRF_values(BDRF, mu, mu_nodes, phi_nodes - phi) * diffuse, axis=-1)
        reflected[:, j] += 2 * average_over_phi @ (mu_nodes * mu_weights)
    return reflected


@pytest.mark.parametrize("case", CASES)
def test_boundary_conditions(case):
    """Does the intensity satisfy the boundary conditions, i.e. is what enters the atmosphere `b_neg` at the top, and `b_pos`
    plus what the surface reflects at the bottom? Is the intensity continuous between the layers?

    Compared against: the boundary conditions themselves, with the reflection from quadrature over the BDRF.
    If it fails: `CASES` says where to look for each test ID. If most fail, look for what they share, probably in
    `_solve_for_coeffs.py`; if they fail only with `interpolate_mu`, in `_boundary_modes` in `_IotS.py`.
    """
    problem = {**PROBLEM, **CASES[case]}
    tau_arr, b_pos, b_neg = problem["tau_arr"], problem["b_pos"], problem["b_neg"]
    u_nodes = solve(**CASES[case])[-1]
    differences = {}
    for name, (mu, intensity) in intensities(case).items():
        up, down = mu[mu > 0], -mu[mu < 0]
        top = b_neg(down[:, None], phi_eval) if callable(b_neg) else b_neg
        bottom = b_pos(up[:, None], phi_eval) if callable(b_pos) else b_pos
        bottom = bottom + surface_reflection(problem, u_nodes, up)
        jumps = intensity(layer_tops(tau_arr)) - intensity(np.append(0, tau_arr[:-1]))
        largest = np.max(np.abs(intensity(tau_eval)))
        differences[f"{name}, top"] = np.max(np.abs(intensity(0)[mu < 0] - top)) / largest
        differences[f"{name}, bottom"] = np.max(np.abs(intensity(tau_arr[-1])[mu > 0] - bottom)) / largest
        differences[f"{name}, between layers"] = np.max(np.abs(jumps)) / largest
    assert_small(differences)


@pytest.mark.parametrize("case", CASES)
def test_fluxes(case):
    """Does integrating the intensity over the directions give `u0`, the fluxes and the actinic fluxes? The diffuse fluxes
    include the strongly forward scattered radiation which delta-M scaling counts as direct beam.

    Compared against: quadrature of the intensity `u`, and the direct beam along its path through the atmosphere.
    If it fails: look for the output in `_assemble_intensity_and_fluxes.py`; for "u0 with interpolate_mu" in `_IotS.py`, and
    for the actinic fluxes also in `generate_diff_act_flux_funcs` in `subroutines.py`.
    """
    problem = {**PROBLEM, **CASES[case]}
    tau = np.concatenate([[0], tau_eval, tau_arr])
    u = solve(**CASES[case])[-1]
    u_at_mu = solve(**CASES[case], interpolate_mu=True)[-1]
    average = np.mean(u(tau, phi_nodes), axis=-1)
    up = 2 * pi * mu_weights[:, None] * average[:N]
    down = 2 * pi * mu_weights[:, None] * average[N:]
    beam = problem["I0"] * np.exp(-beam_depth(problem, tau, delta_scaled=False))
    forward_scattered = problem["I0"] * np.exp(-beam_depth(problem, tau, delta_scaled=True)) - beam
    references = {
        "flux_up": mu_nodes @ up,
        "flux_down, diffuse": mu_nodes @ down + problem["mu0"] * forward_scattered,
        "flux_down, direct": problem["mu0"] * beam,
        "actinic flux, up": np.sum(up, axis=0),
        "actinic flux, down": np.sum(down, axis=0) + forward_scattered,
        "u0": average,
        "u0 with interpolate_mu": np.mean(u_at_mu(mu_eval, tau, phi_nodes), axis=-1),
    }
    outputs = output_functions(**CASES[case])
    assert_small({name: relative_difference(outputs[name](tau), references[name]) for name in references})


# REVIEW (2026-12-29): was one test with the next; the cases in which the beam grows or is nearly constant are new
RESONANT_BEAMS = {  # The changes to the problem, and the relative distance of the reference from the resonance
    "plane-parallel": (dict(mu0=0.7), 1e-4),
    "beam which grows downward": ({**pseudo_spherical, "mu0": 0.11}, 1e-4),
    "nearly constant beam, tiny eigenvalue": ({**pseudo_spherical, "mu0": 0.1197}, 1e-6),
}


@pytest.mark.parametrize("case", RESONANT_BEAMS)
def test_beam_resonance(case):
    """Is the intensity still accurate if the direct beam decays or grows across a layer at the rate of an eigenvalue, where the
    solution for the beam divides by zero? With two streams and isotropic scattering the eigenvalue is `2 * sqrt(1 - omega)`,
    so the albedo of the second layer is chosen such that it equals the rate of the beam there.

    Compared against: the mean for albedos slightly to either side. The tolerance is 1e-6 because the solver moves a resonant
    eigenvalue by up to that much.
    Catches: NaN or a loss of accuracy where the beam grows downward or for a tiny eigenvalue (both until version 2.0.4), and
    the resonant part being dropped (2.0).
    If it fails: look for "resonance" in `_solve_for_gen_and_part_sols.py`.
    """
    beam, distance = RESONANT_BEAMS[case]
    changes = {**beam, "NQuad": 2, "Leg_coeffs_all": np.tile([1, 0], (3, 1))}
    problem = {**PROBLEM, **changes}
    boundaries = problem["tau_arr"][:2]  # Those of the second layer
    rate = np.diff(beam_depth(problem, boundaries, delta_scaled=True)) / np.diff(boundaries)
    resonance = 1 - rate[0] ** 2 / 4

    def intensity(omega):
        return solve(**changes, omega_arr=[0.9, omega, 0.8])[-1](tau_eval, phi_eval)

    # Round-off decides which float is the closest; the last is outside the range in which the solver moves the eigenvalue
    differences = {}
    for omega in resonance * (1 + np.append(np.finfo(float).eps * np.arange(-5, 6), distance / 10)):
        reference = (intensity(omega * (1 - distance)) + intensity(omega * (1 + distance))) / 2
        differences[f"omega = {omega:.17f}"] = relative_difference(intensity(omega), reference)
    assert_small(differences, 1e-6)


def test_beam_resonance_at_nodes():
    """Is the intensity still accurate if `mu0` is a quadrature node? The higher Fourier modes are hardly scattered and have the
    eigenvalues `1 / mu_arr`, so with many streams every node is resonant.

    Compared against: the mean for `mu0` slightly to either side, with the tolerance of `test_beam_resonance`.
    Catches: a loss of accuracy with many streams (version 1.9), and the resonant part being dropped (2.0).
    If it fails: see `test_beam_resonance`.
    """
    NQuad, distance = 32, 1e-5

    def intensity(mu0):
        return PythonicDISORT.pydisort(3, 0.5, 0.5 ** np.arange(NQuad), mu0, 1, phi0, NQuad)[-1](tau_eval, phi_eval)

    differences = {}
    for mu0 in Gauss_Legendre_quad(NQuad // 2)[0]:
        reference = (intensity(mu0 * (1 - distance)) + intensity(mu0 * (1 + distance))) / 2
        differences[f"mu0 = {mu0:.17f}"] = relative_difference(intensity(mu0), reference)
    assert_small(differences, 1e-6)


@pytest.mark.parametrize("NQuad, g", [(16, 0.98), (4, 0.95)], ids=["complex", "negative"])
def test_unusable_eigenvalues(NQuad, g):
    """If squared eigenvalues are complex or negative, does `pydisort` warn and return NaN? This can happen if the phase
    function needs more streams or delta-M scaling. An error would stop a long run, and any other values would be wrong.

    Catches: continuing with the real parts of the eigenvalues (until version 2.0.2).
    If it fails: look after `np.linalg.eig` in `_solve_for_gen_and_part_sols.py`. If there is a `LinAlgError`, look after
    `dgbsv` in `_solve_for_coeffs.py`; it depends on the LAPACK library whether a matrix with NaN counts as singular.
    """
    changes = dict(NQuad=NQuad, omega_arr=np.full(3, 0.99), Leg_coeffs_all=np.tile(g ** np.arange(NQuad), (3, 1)))
    for use_banded_solver_NLayers in (3, 5):  # The banded and the dense solver
        with pytest.warns(UserWarning, match="squared eigenvalues"), np.errstate(invalid="ignore"):
            u = solve(**changes, use_banded_solver_NLayers=use_banded_solver_NLayers)[-1]
        assert np.all(np.isnan(u(tau_eval, phi_eval)))


def test_emissivity():
    """In thermal equilibrium is the intensity that of a blackbody everywhere? The layers, the space above and a surface with
    the emissivity of `generate_emissivity_from_BDRF` have the same temperature.

    If it fails: provided that `test_RTE` and `test_boundary_conditions` pass, `generate_emissivity_from_BDRF` in
    `subroutines.py` is wrong for the BDRFs which the message names.
    """
    blackbody = 2.5
    differences = {}
    for name, BDRF in (("black", []), ("Lambertian", [0.2]), ("list", BDRF_modes), ("function", BDRF_function)):
        emissivity = generate_emissivity_from_BDRF(N, BDRF)
        if name in ("list", "function"):
            b_pos = lambda mu, phi: emissivity(mu) * blackbody
        else:
            b_pos = emissivity * blackbody
        u = solve(I0=0, b_neg=blackbody, b_pos=b_pos, s_poly_coeffs=np.full((3, 1), blackbody), BDRF=BDRF)[-1]
        differences[name] = relative_difference(u(tau_eval, phi_eval), blackbody)
    assert_small(differences)
