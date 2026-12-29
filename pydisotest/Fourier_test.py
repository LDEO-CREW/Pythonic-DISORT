import numpy as np
from PythonicDISORT._solve_for_gen_and_part_sols import _solve_for_gen_and_part_sols
from shared_setup import (
    BDRF_function, BDRF_modes, NQuad, Rayleigh, assert_small, b_neg_function, b_pos_function, delta_M, mu_eval, phi_eval,
    quadratic_source, small_planet, solve, tau_arr, tau_eval,
)
import pytest

# ============================================================================================================
# Fourier modes in the azimuth: which ones are solved for, and the Fourier error
# ============================================================================================================

# Phase function coefficients of the three layers
degrees = np.tile(np.arange(NQuad), (3, 1))
isotropic = 1.0 * (degrees == 0)
weakly_peaked = 0.01**degrees  # The solver neglects those below 1e-8, i.e. from degree 5 on

# The changes to the problem, and the number of Fourier modes to solve for. The solver does not check which modes a boundary
# condition has if it varies with `phi`
SOLVED_MODES = {
    "slanted beam": ({}, NQuad),
    "only_flux": (dict(only_flux=True), 1),
    "vertical beam": (dict(mu0=1), 1),
    "no beam": (dict(I0=0, b_neg=1, b_pos=lambda mu, phi: 1 - mu), 1),
    "no beam but b_pos varies with phi": (dict(I0=0, b_pos=b_pos_function), NQuad),
    "no beam but b_neg varies with phi": (dict(I0=0, b_neg=b_neg_function), NQuad),
    "isotropic scattering": (dict(Leg_coeffs_all=isotropic), 1),
    "Rayleigh scattering": (Rayleigh, 3),
    "weakly peaked scattering": (dict(Leg_coeffs_all=weakly_peaked), 5),
    "b_neg reflected by two BDRF modes": (dict(Leg_coeffs_all=isotropic, b_neg=b_neg_function, BDRF=BDRF_modes[:2]), 2),
    "b_neg reflected by a BDRF function": (dict(Leg_coeffs_all=isotropic, b_neg=b_neg_function, BDRF=BDRF_function), NQuad),
}


@pytest.mark.parametrize("case", SOLVED_MODES)
def test_solved_modes(case, monkeypatch):
    """Are only the necessary Fourier modes solved for, and is the Fourier error 0 if the last mode is skipped?

    Catches: solving for every mode (until version 2.0.4), which gives the right intensity but is several times slower.
    If it fails: look for `Nm_needed` in `_assemble_intensity_and_fluxes.py`, or for `_Fourier_error` in `subroutines.py` if
    only the Fourier error is wrong.
    """
    changes, expected = SOLVED_MODES[case]
    solved = []  # The intensities agree either way, so the solver is wrapped to record how many modes it is passed

    def solve_and_record(NFourier, *args):
        solved.append(NFourier)
        return _solve_for_gen_and_part_sols(NFourier, *args)

    monkeypatch.setattr("PythonicDISORT._assemble_intensity_and_fluxes._solve_for_gen_and_part_sols", solve_and_record)
    u = solve(**changes)[-1]
    assert solved == [expected]
    if expected < NQuad and case != "only_flux":
        assert u(tau_eval, phi_eval, return_Fourier_error=True)[1] == 0


FOURIER_ERRORS = {
    "beam": {},
    "Rayleigh scattering": Rayleigh,
    "NT corrections": dict(**delta_M, NT_cor=True),
    "transmitted b_neg": dict(b_neg=b_neg_function),
    "transmitted b_pos": dict(b_pos=b_pos_function),
    "beam reflected by a BDRF list": dict(BDRF=BDRF_modes),
    "beam reflected by a BDRF function": dict(BDRF=BDRF_function),
    # REVIEW (2026-12-29): new case
    # With hardly any scattering the reflected beam dominates the last mode, else the Fourier error does not depend on it
    "pseudo-spherical beam reflected by a BDRF function": dict(
        **small_planet, BDRF=BDRF_function, omega_arr=np.full(3, 1e-6), s_poly_coeffs=quadratic_source
    ),
}


@pytest.mark.parametrize("case", FOURIER_ERRORS)
def test_Fourier_error(case):
    """Is the Fourier error the largest relative change of the intensity by its last Fourier mode, `NFourier - 1`?

    Compared against: that change, from solving again with one mode fewer.
    Catches: counting what the intensity includes whatever `NFourier` is, e.g. through the NT corrections (until 2.0.1).
    If it fails: if every test ID does, look in `_Fourier_error` in `subroutines.py`. Else look for the last mode in
    `_NT_corrections.py` or, for the other test IDs, in `_boundary_beyond` in `_assemble_intensity_and_fluxes.py`.
    """
    changes = {"b_neg": 0.1, **FOURIER_ERRORS[case]}
    tau = np.append(tau_eval, tau_arr[-1])  # Not the top, where some antiderivatives are zero
    differences = {}
    for name, interpolate_mu, points in (
        ("nodes", False, (tau, phi_eval)),
        ("interpolate_mu, upward", True, (mu_eval[mu_eval > 0], tau, phi_eval)),
        ("interpolate_mu, downward", True, (mu_eval[mu_eval < 0], tau, phi_eval)),
    ):
        for NFourier in (2, NQuad):
            u = solve(**changes, NFourier=NFourier, interpolate_mu=interpolate_mu)[-1]
            u_fewer_modes = solve(**changes, NFourier=NFourier - 1, interpolate_mu=interpolate_mu)[-1]
            for order in (0, 1, -1):
                values, Fourier_error = u(*points, order, return_Fourier_error=True)
                change = np.max(np.abs(values - u_fewer_modes(*points, order)) / np.abs(values))
                differences[f"{name}, NFourier={NFourier}, tau_derivative_order={order}"] = np.abs(Fourier_error - change)
    assert_small(differences, 1e-9)


def test_NaN_Fourier_error():
    """Is the Fourier error NaN if the intensity has a NaN, and if `NFourier=1`, which says nothing about the convergence?

    Catches: returning the 0 of a skipped mode, which hides that the solution failed.
    If it fails: look for `known_Fourier_error` in `_assemble_intensity_and_fluxes.py` and `subroutines.py`.
    """
    assert np.isnan(solve(NFourier=1)[-1](tau_eval, phi_eval, return_Fourier_error=True)[1])
    for changes in ({}, dict(I0=0)):  # With the beam the last mode is solved for, without it it is skipped
        # NaN at a single azimuth, at which the solver does not evaluate `b_pos`
        u = solve(**changes, b_pos=lambda mu, phi: np.where(phi == phi_eval[0], np.nan, 0.2))[-1]
        assert np.isnan(u(tau_eval, phi_eval, return_Fourier_error=True)[1])
