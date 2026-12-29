import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare
from shared_setup import assert_small, phi_eval, relative_difference, solve, tau_eval
from math import pi
import pytest

# ============================================================================================================
# Test Problem PS: Pseudo-spherical correction (`radii_arr`)
# ============================================================================================================
# This subsumes test problem 16 of Stamnes' DISORT (`disotest.f90`), see case C below. The test IDs
# "pseudo-spherical" of `solver_test.py`, `D_test.py`, `I_test.py` and `NT_test.py` check the correction against the geometry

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

# REVIEW (2026-12-29): new case D
# D: thin cirrus from 12 to 10 km and haze in the lowest 2 km, in the atmosphere of case C but at 870 nm, with a Lambertian surface
# and 32 streams. The direct beam grows downward through the clear air between them. The rows are the molecules, cirrus and haze
NQuad_D = 32
degrees = np.arange(NQuad_D + 1)
thicknesses = np.zeros((3, tau_arr_C.size))
thicknesses[0] = np.diff(tau_arr_C, prepend=0) * (412 / 870) ** 4
thicknesses[1, 7], thicknesses[2, 12] = 0.3, 0.05
scattering = np.array([0.99999, 0.9999, 0.93])[:, None] * thicknesses
Leg_coeffs = np.array([np.append(Leg_coeffs_all_C[0], [0, 0]), 0.8**degrees, 0.65**degrees])
tau_arr_D = np.cumsum(np.sum(thicknesses, axis=0))
omega_arr_D = np.sum(scattering, axis=0) / np.sum(thicknesses, axis=0)
Leg_coeffs_all_D = scattering.T @ Leg_coeffs / np.sum(scattering, axis=0)[:, None]


def _pydisort_C(**kwargs):
    kwargs.setdefault("radii_arr", radii_arr_C)
    return PythonicDISORT.pydisort(
        tau_arr_C, np.full(tau_arr_C.size, 0.99999),
        Leg_coeffs_all_C,
        mu0, I0, 0,
        NQuad_C,
        **kwargs,
    )


def _pydisort_D(**kwargs):
    kwargs.setdefault("radii_arr", radii_arr_C)
    return PythonicDISORT.pydisort(
        tau_arr_D, omega_arr_D,
        Leg_coeffs_all_D,
        mu0, I0, 0,
        NQuad_D,
        f_arr=Leg_coeffs_all_D[:, NQuad_D],
        BDRF=[albedo],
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

# REVIEW (2026-12-29): new case D; last assertion is new
@pytest.mark.parametrize("case", ["A", "B", "C", "D"])
def test_PS_vs_Stamnes_DISORT(case):
    # Stamnes' DISORT (single precision) with DO_PSEUDO_SPHERE = TRUE, EARTH_RADIUS = `earth_radius`, H_LYR =
    # `altitudes`, a Lambertian surface and USRANG = TRUE, at the top and bottom of the atmosphere and random test
    # points (`PS_test.ipynb`); in case C also at the test points of test problem 16 and in the direction of the beam, in
    # case D also in the middle of every layer.
    # Stamnes' DISORT always delta-M scales with the moment of degree NSTR, which is zero in cases A and C.
    # Case C is test problem 16 of Stamnes' DISORT, which evaluates only the upward intensities at the top of the
    # atmosphere; here both hemispheres (including the direction of the beam), depths down to the surface and the
    # fluxes are compared too.
    # With delta-M scaling (cases B and D), Stamnes' DISORT attenuates the direct beam with the layer cosines of the
    # delta-scaled atmosphere, whereas PythonicDISORT uses the slant optical depth of the unscaled atmosphere.
    # The tau-derivative of the net flux is not compared, see `run_disort` in `PS_test.ipynb`.
    print()
    solve = {
        "A": lambda **kwargs: _pydisort(Leg_coeffs_all_A, **kwargs),
        "B": lambda **kwargs: _pydisort(Leg_coeffs_all_B, **kwargs),
        "C": _pydisort_C,
        "D": _pydisort_D,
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
    assert max_diff / np.max(np.abs(flup)) > (2e-2 if case == "D" else 5e-2)
    # Only in case D the direct beam grows downward
    assert np.any(np.diff(results["rfldir"]) > 0) == (case == "D")


# ===== Consistency tests =====

def test_huge_planet():
    """Does the pseudo-spherical correction vanish for a huge planet?

    Compared against: the plane-parallel solution.
    Catches: Chapman factors which subtract nearly equal numbers, and so lose precision as the radii grow.
    If it fails: look in `compute_Chapman_factors` in `subroutines.py`.
    """
    u, u_ref = solve(radii_arr=4e15 + np.array([60, 20, 5, 0]))[-1], solve()[-1]
    assert_small({"u": relative_difference(u(tau_eval, phi_eval), u_ref(tau_eval, phi_eval))})
