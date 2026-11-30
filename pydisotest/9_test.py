import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare, blackbody_contrib_to_BCs, generate_s_poly_coeffs
from math import pi
import pytest

# ======================================================================================================
# Test Problem 9:  General Emitting / Absorbing / Scattering Medium with Every Computational Layer Different
# ======================================================================================================
# Compared against the results of Stamnes' DISORT at the test points of `disotest.f90`, the top and bottom of the
# atmosphere and random test points, which `9_test.ipynb` saves. In 9corrections Stamnes' DISORT uses 4 times as many
# streams.

tau_arr = np.array([np.sum(np.arange(i + 2)) for i in range(6)], dtype=float)  # Six layers of different thicknesses
omega_arr = 0.6 + np.arange(1, 7) * 0.05
NQuad = 8
isotropic = np.zeros((6, 9))
isotropic[:, 0] = 1


def every_source(Leg_coeffs_all, omega_arr, NQuad):
    """The inputs of 9c and 9corrections: a direct beam, every thermal source and a Lambertian surface."""
    WVNMLO, WVNMHI = 999, 1000
    return dict(
        tau_arr=tau_arr, omega_arr=omega_arr, NQuad=NQuad, Leg_coeffs_all=Leg_coeffs_all, mu0=0.5, I0=pi, phi0=0,
        BDRF_Fourier_modes=[0.5],
        s_poly_coeffs=generate_s_poly_coeffs(tau_arr, 600 + np.arange(7) * 10, WVNMLO, WVNMHI),
        b_pos=blackbody_contrib_to_BCs(700, WVNMLO, WVNMHI) * (1 - 0.5),
        b_neg=blackbody_contrib_to_BCs(550, WVNMLO, WVNMHI) + 1,  # Emissivity 1
    )


Leg_coeffs_9b = np.tile(
    np.array([1, 2.00916, 1.56339, 0.67407, 0.22215, 0.04725, 0.00671, 0.00068, 0.00005]) / (2 * np.arange(9) + 1),
    (6, 1),
)
Leg_coeffs_9c = np.vstack([(l / 7) ** np.arange(NQuad + 1) for l in np.arange(1, 7)])
cases = {  # The inputs of pydisort; f_arr gives the delta-M scaling of Stamnes' DISORT
    "9a": dict(tau_arr=tau_arr, omega_arr=omega_arr, NQuad=NQuad, Leg_coeffs_all=isotropic, mu0=0, I0=0, phi0=0, b_neg=1 / pi),
    "9b": dict(tau_arr=tau_arr, omega_arr=omega_arr, NQuad=NQuad, Leg_coeffs_all=Leg_coeffs_9b, mu0=0, I0=0, phi0=0, b_neg=1 / pi,
               f_arr=Leg_coeffs_9b[:, NQuad]),
    "9c": dict(**every_source(Leg_coeffs_9c, omega_arr, NQuad), f_arr=Leg_coeffs_9c[:, NQuad]),
}


@pytest.mark.parametrize("case", cases)
def test_9(case):
    print()
    mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(**cases[case])
    u_at_mu = PythonicDISORT.pydisort(**cases[case], interpolate_mu=True)[-1]
    results = dict(np.load("Stamnes_results/" + case + "_test.npz"))
    diffs = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    assert max(diffs.values()) <= 1


def test_9corrections():
    # With significant `f_arr`, delta-M scaling and the NT corrections bring every output of 4 streams closer
    # to that of Stamnes' DISORT with 16 streams; they do not change the direct flux
    print()
    NQuad = 4
    Leg_coeffs_all = np.vstack([((l / 3 + 4) / 7) ** np.arange(NQuad * 5) for l in np.arange(1, 7)])
    inputs = every_source(Leg_coeffs_all, 0.9 + np.arange(1, 7) * 0.01, NQuad)
    results = dict(np.load("Stamnes_results/9corrections_test.npz"))
    all_diffs = []
    for kwargs in ({}, dict(f_arr=Leg_coeffs_all[:, NQuad], NT_cor=True)):
        mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(**inputs, **kwargs)
        u_at_mu = PythonicDISORT.pydisort(**inputs, **kwargs, interpolate_mu=True)[-1]
        all_diffs.append(_compare(results, mu_arr, flux_up, flux_down, u, u_at_mu))
    diffs, diffs_NT = all_diffs
    assert all(diffs_NT[name] < diffs[name] for name in diffs if name != "direct flux")
