import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import Gauss_Legendre_quad, _compare_antiderivative
from shared_setup import (
    DERIVATIVE_CASES, assert_small, layer_tops, output_functions, pseudo_spherical, relative_difference, tau_arr,
    tau_derivative,
)
from math import pi
import pytest

# ======================================================================================================
# Test Problem I: Antiderivative / integration functionality (`tau_derivative_order = -1`)
# ======================================================================================================


# ===== Identity tests =====

def test_antiderivative_with_every_source():
    """Do the antiderivatives of the fluxes and intensities give their integrals over each layer, with every source,
    delta-M scaling, NT corrections and a BDRF? The Comprehensive Documentation demonstrates this test.

    Compared against: adaptive quadrature of the same function, which never calls its antiderivative; to 1e-9.
    Catches: an antiderivative of the isotropic source which ignores the delta-M scaling, as in version 1.4.
    """
    # Three identical layers with a linear isotropic source
    tau_arr = np.array([8/3, 16/3, 8])
    NLayers = tau_arr.size
    omega_arr = np.full(NLayers, 0.8)
    NQuad = 16
    Leg_coeffs_all = np.tile(0.75 ** np.arange(32), (NLayers, 1))
    mu0 = 0.6
    I0 = pi / mu0
    phi0 = 0.9 * pi

    phi_arr = np.random.default_rng(0).uniform(0, 2 * pi, 4)  # Seed the RNG

    flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, phi0,
        NQuad,
        b_pos=1,
        b_neg=1,
        f_arr=Leg_coeffs_all[:, NQuad],
        BDRF=[1],
        s_poly_coeffs=np.tile([1, 2], (NLayers, 1)),
        NT_cor=True,
    )[1:]

    for func in (
        flux_up,
        lambda tau, *args: flux_down(tau, *args)[0],
        lambda tau, *args: flux_down(tau, *args)[1],
        u0,
        lambda tau, *args: u(tau, phi_arr, *args),
    ):
        diff, tol = _compare_antiderivative(func, tau_arr)
        assert diff <= tol


@pytest.mark.parametrize("case", DERIVATIVE_CASES)
def test_derivative_of_antiderivative(case):
    """Is the tau-derivative of the antiderivative of every output the output itself? The Comprehensive Documentation
    demonstrates this test.

    Compared against: the output, with the derivative by finite differences. An output which is itself wrong is not noticed.
    Catches: the scale factor of delta-M missing (version 1.4) or of the wrong layer (1.6), and outputs which ignore the
    request for their antiderivative if there is no beam (0.9.4).
    If it fails: `DERIVATIVE_CASES` in `shared_setup.py` says where to look for each test ID.
    """
    changes, tau = DERIVATIVE_CASES[case]
    differences = {}
    for name, func in output_functions(**changes).items():
        differences[name] = relative_difference(tau_derivative(lambda t: func(t, -1), tau), func(tau))
    assert_small(differences, 1e-9)


SLOW_EXPONENTIALS = {
    "thin atmosphere, nearly conservative scattering": dict(tau_arr=0.01 * tau_arr, omega_arr=np.full(3, 1 - 1e-6)),
    # REVIEW (2026-12-29): new case
    # This `mu0` was determined by root-finding: the direct beam is as strong at the bottom of the second layer as at its top, so
    # its cosine there is infinite. With fewer digits it would only be large
    "beam which neither decays nor grows in the second layer": {**pseudo_spherical, "mu0": 0.11974118452679432},
}


@pytest.mark.parametrize("case", SLOW_EXPONENTIALS)
def test_antiderivative_of_slow_exponentials(case):
    """Are the antiderivatives still accurate if an exponential of the solution hardly varies across a layer?

    Compared against: quadrature of the same output over each layer, since finite differences would amplify the round-off.
    Catches: the exponentials divided by their rates (until version 2.0.4) instead of integrated from a boundary of the layer.
    If it fails: look for `expm1` in `_um_at_nodes` in `_assemble_intensity_and_fluxes.py` or, if only the beam fails, at
    `_beam_tau_derivative` in `subroutines.py`. If it fails only with `interpolate_mu`, look for `exprel` in `_IotS.py`. If
    every output fails, look at which layer `_process_tau` in `pydisort.py` takes the boundaries to belong to.
    """
    changes = SLOW_EXPONENTIALS[case]
    bottoms = changes["tau_arr"]
    tops = layer_tops(bottoms)
    nodes, weights = Gauss_Legendre_quad(60)
    tau = tops[:, None] + (bottoms - tops)[:, None] * nodes  # The quadrature nodes in each layer
    differences = {}
    for name, func in output_functions(**changes).items():
        values = func(tau.ravel())
        integrals = values.reshape(*values.shape[:-1], *tau.shape) @ weights * (bottoms - tops)
        differences[name] = relative_difference(func(bottoms, -1) - func(tops, -1), integrals)
    assert_small(differences, 1e-9)
