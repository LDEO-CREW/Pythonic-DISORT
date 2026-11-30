import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare
from math import pi
import pytest

# ======================================================================================================
# Test Problem 1:  Isotropic Scattering
# ======================================================================================================
# One layer with isotropic scattering, a direct beam and a black surface. The results of Stamnes' DISORT
# at the test points of `disotest.f90`, the top and bottom of the atmosphere and random test points are saved by
# `1_test.ipynb`.

cases = {  # tau_arr, omega_arr
    "1a": (0.03125, 0.2),
    "1b": (0.03125, 1 - 1e-6),  # Reduced from 1 (conservative scattering) which is not implemented
    "1c": (0.03125, 0.99),
    "1d": (32, 0.2),
    "1e": (32, 1 - 1e-6),
    "1f": (32, 0.99),
}
NQuad = 16
Leg_coeffs_all = np.zeros(17)
Leg_coeffs_all[0] = 1
mu0 = 0.1
I0 = pi / mu0
phi0 = pi


@pytest.mark.parametrize("case", cases)
def test_1(case):
    print()
    tau_arr, omega_arr = cases[case]
    mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr, NQuad, Leg_coeffs_all, mu0, I0, phi0,
    )
    u_at_mu = PythonicDISORT.pydisort(
        tau_arr, omega_arr, NQuad, Leg_coeffs_all, mu0, I0, phi0, interpolate_mu=True,
    )[-1]
    results = dict(np.load("Stamnes_results/" + case + "_test.npz"))
    diffs = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    assert max(diffs.values()) <= 1
