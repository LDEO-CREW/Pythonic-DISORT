"""The problem, test points and helper functions which the tests without saved reference results share."""

import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import generate_diff_act_flux_funcs
from math import pi

# Three different layers above a Lambertian surface; the direct beam is the only source
NQuad = 8
N = NQuad // 2
PROBLEM = dict(
    tau_arr=np.array([0.4, 1.3, 2.5]),
    omega_arr=np.array([0.9, 0.7, 0.8]),
    Leg_coeffs_all=np.array([0.7, 0.5, 0.6])[:, None] ** np.arange(3 * NQuad),
    mu0=0.41, I0=1.3, phi0=1.0,  # As 0.41 * (1 / 0.41) != 1, formulas which are 0 / 0 along the beam must tolerate round-off
    NQuad=NQuad,
    s_poly_coeffs=np.zeros((3, 1)),
    b_pos=0, b_neg=0,
    f_arr=np.zeros(3),
    BDRF=[0.2],
    radii_arr=np.array([]),
)
tau_arr, phi0 = PROBLEM["tau_arr"], PROBLEM["phi0"]
# Two layers with a strong forward peak below one without, like clear sky above a cloud. Delta-M scaling allows any `f_arr`,
# not only the recommended one
delta_M = dict(
    Leg_coeffs_all=np.array([0, 0.85, 0.8])[:, None] ** np.arange(4 * NQuad),
    f_arr=np.array([0, 0.25, 0.15]),
)
Rayleigh = dict(Leg_coeffs_all=np.tile([1, 0, 0.1], (3, 1)), NLeg=3)
quadratic_source = np.array([[1.0, 0.5, -0.1], [2.0, 0.3, 0.2], [0.5, 0.1, 0.3]])
radii_arr = 6371.0 + np.array([60, 20, 5, 0])
# The direct beam grows downward in the thin second layer, where one of `tau_eval` is: the sun is low, and the lower the point,
# the less slanted is the path of the beam through the thick first layer
pseudo_spherical = dict(tau_arr=np.array([1.1, 1.2, 2.5]), radii_arr=radii_arr, mu0=0.1)
# REVIEW (2026-12-29): new, for the two new cases with `small_planet`
# The same, but the atmosphere is as thick as its planet, so that enough of the beam reaches the surface to test its reflection
small_planet = {**pseudo_spherical, "radii_arr": np.array([3, 2, 1, 0.5])}


# Boundary conditions. Their Fourier mode `NQuad + 1` is beyond those which are solved for, so it is only transmitted
def b_neg_function(mu, phi):
    return 0.1 + 0.05 * mu + 0.02 * np.sqrt(1 - mu**2) * (np.cos(phi - phi0) + np.cos((NQuad + 1) * (phi - phi0)))


def b_pos_function(mu, phi):
    return 0.3 + 0.05 * mu**2 + 0.03 * np.sqrt(1 - mu**2) * (np.cos(phi - phi0) + np.cos((NQuad + 1) * (phi - phi0)))


def varies_between_nodes(mu, phi):
    """A boundary condition which varies with `phi` except at the quadrature nodes, so that the solver does not notice it."""
    return 0.1 + np.prod([mu - node for node in mu_nodes], axis=0) * np.cos(phi - phi0)


# The same BDRF as a function and as the list of its Fourier modes. It is not reciprocal, i.e. it changes if `mu` and
# `neg_mup` are swapped. Its mode `NQuad + 2` only reflects the direct beam; `b_neg_function` must not have it, as modes
# which are not solved for are not reflected
def BDRF_function(mu, neg_mup, dphi):
    sines = np.sqrt((1 - mu**2) * (1 - neg_mup**2))
    return (0.1 + 0.2 * mu) * (1 + neg_mup) + 0.1 * sines * (np.cos(dphi) + np.cos((NQuad + 2) * dphi))


def BDRF_mode_0(mu, neg_mup):
    return np.outer(0.1 + 0.2 * mu, 1 + neg_mup)


def BDRF_mode_1(mu, neg_mup):
    return 0.1 * np.outer(np.sqrt(1 - mu**2), np.sqrt(1 - neg_mup**2))


BDRF_modes = [BDRF_mode_0, BDRF_mode_1] + [0] * NQuad + [BDRF_mode_1]

# Test points: random ones, of which two optical depths are inside each layer, plus vertical directions and that of the beam.
# They are not sorted. |mu| >= 0.05 and the distance of 1e-3 from the layer boundaries keep the finite differences accurate
rng = np.random.default_rng(0)  # Seed the RNG
tau_eval = rng.permutation(rng.uniform(np.append(0, tau_arr[:-1]) + 1e-3, tau_arr - 1e-3, (2, 3)).ravel())
mu_eval = np.concatenate([[1, -1, -PROBLEM["mu0"]], np.array([-1, 1, -1, 1]) * rng.uniform(0.05, 1, 4)])
phi_eval = rng.uniform(0, 2 * pi, 3)

# If PythonicDISORT modifies an array of the user, this raises an error there instead of quietly changing the other tests
for array in (
    *PROBLEM.values(), *delta_M.values(), *pseudo_spherical.values(), *small_planet.values(),
    quadratic_source, tau_eval, mu_eval, phi_eval,
):
    if isinstance(array, np.ndarray):
        array.setflags(write=False)

# Quadrature over the directions: Gauss-Legendre in each hemisphere, like the solver, and equally spaced azimuths
nodes, weights = np.polynomial.legendre.leggauss(N)
mu_nodes, mu_weights = (nodes + 1) / 2, weights / 2
mu_arr = np.append(mu_nodes, -mu_nodes)  # As `pydisort` returns it
phi_nodes = 2 * pi * np.arange(64) / 64

# For the tests of the derivatives and antiderivatives: the changes to `PROBLEM` and the optical depths. The comments say where
# to look for a mistake in what `tau_derivative_order` does; if only the outputs with `interpolate_mu` fail, look in `_IotS.py`
DERIVATIVE_CASES = {
    # `_um_at_nodes` and `_direct_beam` in `_assemble_intensity_and_fluxes.py`
    "beam and internal source": (dict(**delta_M, s_poly_coeffs=quadratic_source), tau_eval),
    "no beam": (dict(**delta_M, I0=0, mu0=0, s_poly_coeffs=quadratic_source), tau_eval),
    "thick layers": (dict(tau_arr=60 * tau_arr, s_poly_coeffs=quadratic_source), 60 * tau_eval),
    # `_boundary_beyond` in `_assemble_intensity_and_fluxes.py`
    "boundary functions": (dict(**delta_M, b_pos=b_pos_function, b_neg=b_neg_function, BDRF=BDRF_function), tau_eval),
    # `_NT_corrections.py` for `u`, else `_direct_beam`. If only the thick layers fail, look for an exponential which overflows,
    # as the direct beam grows downward in the second one (see `pseudo_spherical`)
    "NT corrections": (dict(**delta_M, NT_cor=True), tau_eval),
    "pseudo-spherical": (dict(**delta_M, **pseudo_spherical, NT_cor=True), tau_eval),
    "pseudo-spherical, thick layers": (
        dict(**delta_M, tau_arr=200 * pseudo_spherical["tau_arr"], radii_arr=radii_arr, mu0=0.02, NT_cor=True), 200 * tau_eval
    ),
}


def lowest_layers(n, **changes):
    """The `changes` to the problem, and those which leave only its `n` lowest layers."""
    problem = {**PROBLEM, **changes}
    per_layer = ("tau_arr", "omega_arr", "Leg_coeffs_all", "s_poly_coeffs", "f_arr")
    return {**changes, **{name: problem[name][-n:] for name in per_layer}}


def solve(**changes):
    """Solves the problem with these changes."""
    return PythonicDISORT.pydisort(**{**PROBLEM, **changes})


def output_functions(**changes):
    """{name: function of `tau` and optionally `tau_derivative_order`} for every output of the changed problem; `tau` varies
    along the last axis. Those with `interpolate_mu` are at `mu_eval`, the others at the quadrature nodes."""
    _, flux_up, flux_down, u0, u = solve(**changes)
    u0_at_mu, u_at_mu = solve(**changes, interpolate_mu=True)[3:]
    flux_act_up, flux_act_down = generate_diff_act_flux_funcs(u0)
    return {
        "flux_up": flux_up,
        "flux_down, diffuse": lambda tau, *order: flux_down(tau, *order)[0],
        "flux_down, direct": lambda tau, *order: flux_down(tau, *order)[1],
        "actinic flux, up": flux_act_up,
        "actinic flux, down": flux_act_down,
        "u0": u0,
        "u": lambda tau, *order: np.swapaxes(u(tau, phi_eval, *order), 1, 2),
        "u0 with interpolate_mu": lambda tau, *order: u0_at_mu(mu_eval, tau, *order),
        "u with interpolate_mu": lambda tau, *order: np.swapaxes(u_at_mu(mu_eval, tau, phi_eval, *order), 1, 2),
    }


def layer_tops(tau_arr):
    """The optical depths just inside the top of each layer; at a boundary the outputs are those of the layer above."""
    return np.append(0, np.nextafter(tau_arr[:-1], np.inf))


def relative_difference(result, reference):
    """The largest difference relative to the largest value of the reference (absolute if the latter is zero)."""
    assert np.ndim(reference) == 0 or np.shape(result) == np.shape(reference), "The shapes differ"
    difference = np.max(np.abs(np.subtract(result, reference)))
    largest = np.max(np.abs(reference))
    return difference / largest if largest > 0 else difference


def assert_small(differences, tolerance=1e-12):
    """Fails if any of the named `differences` exceeds the `tolerance` or is NaN. The message lists all of them, since those
    which are small also tell where the mistake is."""
    table = "".join(f"\n{difference:10.1e}  {name}" for name, difference in differences.items())
    failing = [name for name, difference in differences.items() if not difference <= tolerance]
    assert not failing, f"{'; '.join(failing)} (tolerance {tolerance:.0e}){table}"
    print(table)  # For `pytest -s`


def tau_derivative(func, tau):
    """Fourth-order finite differences."""
    h = 2e-4
    return (func(tau - 2 * h) - 8 * func(tau - h) + 8 * func(tau + h) - func(tau + 2 * h)) / (12 * h)


def beam_depth(problem, tau, delta_scaled):
    """Optical depth along the direct beam, if there is one, from the top of the atmosphere to `tau`."""
    if problem["I0"] == 0:
        return np.zeros(np.shape(tau))
    thickness_arr = np.diff(problem["tau_arr"], prepend=0)
    if delta_scaled:
        thickness_arr = thickness_arr * (1 - problem["omega_arr"] * problem["f_arr"])
    depths = np.append(0, np.cumsum(thickness_arr)) / problem["mu0"]
    radii_arr = problem["radii_arr"]
    for l in range(radii_arr.size - 1):
        # Spherical shells: the beam which reaches the bottom of layer l passes the centre of the planet at the distance
        # `closest`, and crosses each radius at the distance `along_beam` from there
        closest = radii_arr[l + 1] * np.sqrt(1 - problem["mu0"] ** 2)
        along_beam = np.sqrt(radii_arr[: l + 2] ** 2 - closest**2)
        depths[l + 1] = np.sum(thickness_arr[: l + 1] * np.diff(along_beam) / np.diff(radii_arr[: l + 2]))
    return np.interp(tau, np.append(0, problem["tau_arr"]), depths)


def phase_function(Leg_coeffs, mu, phi, mu_p, phi_p):
    """The phase function with these Legendre coefficients for scattering from the direction `mu_p, phi_p` into `mu, phi`."""
    cos_angle = mu * mu_p + np.sqrt((1 - mu**2) * (1 - mu_p**2)) * np.cos(phi - phi_p)
    return np.polynomial.legendre.legval(cos_angle, (2 * np.arange(Leg_coeffs.size) + 1) * Leg_coeffs)
