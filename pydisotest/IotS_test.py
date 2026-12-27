import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import (
    _compare,
    _compare_antiderivative,
    _compare_derivative,
    generate_s_poly_coeffs,
    blackbody_contrib_to_BCs,
    generate_diff_act_flux_funcs,
    generate_emissivity_from_BDRF,
    compute_BC_Fourier_modes,
    compute_BDRF_Fourier_modes,
)
from PythonicDISORT._solve_for_gen_and_part_sols import _solve_for_gen_and_part_sols
from math import pi
import pytest

# ============================================================================================================
# Test Problem IotS: intensities at arbitrary polar angles by the integration of the source function,
# i.e. the intensity functions of `pydisort` when `interpolate_mu=True`
# ============================================================================================================
# This subsumes test problem 10 of Stamnes' DISORT (`disotest.f90`), see `test_IotS_reproduces_quadrature_nodes`

pytestmark = pytest.mark.filterwarnings("ignore:`NT_cor=True` has no effect")

rng = np.random.default_rng(0) # Seed the RNG
NLayers = 5
tau_arr = np.cumsum(rng.uniform(0.1, 2, NLayers))
omega_arr = rng.uniform(0.5, 0.99, NLayers)
omega_arr[2] = 0  # Non-scattering layer (no-scattering shortcut for every Fourier mode)
Leg_coeffs_all = rng.uniform(0.6, 0.9, NLayers)[:, None] ** np.arange(64)[None, :]
Leg_coeffs_all[3, 1:] = 0
Leg_coeffs_all[3, 2] = 0.1  # Rayleigh layer (no-scattering shortcut for Fourier modes >= 3)
NQuad = 16
b_neg = 0.1

# |mu| >= 0.01 since closer to the horizon the finite differences of `test_IotS_derivative` are inaccurate
mu_eval = np.repeat([-1, 1], 3) * rng.uniform(0.01, 1, 6)
tau_eval = np.concatenate([[0], tau_arr, rng.uniform(0, tau_arr[-1], 6)])
phi_eval = rng.uniform(0, 2 * pi, 3)


# The Hapke BDRF of `BDREF.f` times pi, as in test problems 6, 7 and 15
def Hapke(mu, mup, dphi, B0, HH, W):
    cos_alpha = (mu * mup - np.sqrt(1 - mu**2) * np.sqrt(1 - mup**2) * np.cos(dphi)).clip(min=-1, max=1)
    P = 1 + cos_alpha / 2
    B = B0 * HH / (HH + np.tan(np.arccos(cos_alpha) / 2))
    gamma = np.sqrt(1 - W)
    H0 = (1 + 2 * mup) / (1 + 2 * mup * gamma)
    H = (1 + 2 * mu) / (1 + 2 * mu * gamma)
    return W / 4 / (mu + mup) * ((1 + B) * P + H0 * H - 1)


# With the parameters of `disotest.f90`; its hot spot has Fourier modes beyond the `NQuad` solved ones
Hapke_BDRF = lambda mu, mup, dphi: Hapke(mu, mup, dphi, B0=1, HH=0.06, W=0.6)
emissivity = generate_emissivity_from_BDRF(NQuad // 2, Hapke_BDRF)


# BC functions, even about `phi0 = 1` and with Fourier modes beyond the `NQuad` solved ones, which are only transmitted
# directly. `b_pos`: the thermal emission of the Hapke surface (Kirchhoff's law, as in test problems 6 and 7) and its
# reflection of a second collimated source in the plane of `phi0`
def b_pos_function(mu, phi):
    return 0.2 * emissivity(mu) + 0.8 / pi * Hapke_BDRF(mu, 0.8, 1.0 - phi)


def b_neg_function(mu, phi):
    return 0.1 + 0.05 * mu + 0.02 * np.sqrt(1 - mu**2) * (np.cos(phi - 1.0) + np.cos((NQuad + 1) * (phi - 1.0)))



def _pydisort(
    NQuad=NQuad, tau_arr=tau_arr, Leg_coeffs_all=Leg_coeffs_all, mu0=0.45, I0=1.3, b_pos=0.3, b_neg=b_neg, **kwargs
):
    kwargs.setdefault("BDRF", Hapke_BDRF)
    return PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, 1.0,
        NQuad,
        f_arr=Leg_coeffs_all[:, NQuad],
        s_poly_coeffs=np.array([[1.0 + l, 0.3, -0.05] for l in range(NLayers)]),
        b_pos=b_pos,
        b_neg=b_neg,
        **kwargs,
    )


# ===== Accuracy tests =====

def test_IotS_vs_Stamnes_DISORT():
    # Stamnes' DISORT with USRANG = TRUE (single precision), delta-M scaling and NT corrections, at the top and bottom
    # of the atmosphere and random test points (`IotS_test.ipynb`). Stamnes' DISORT applies the IMS correction only
    # within 10 degrees of the polar angle of the beam, whereas PythonicDISORT applies it to every downward direction.
    print()

    # One layer, Lambertian surface, direct beam
    Leg_coeffs = 0.75 ** np.arange(32)
    u = PythonicDISORT.pydisort(
        1.0, 0.9, Leg_coeffs, 0.6, pi, 0.4, 16,
        f_arr=Leg_coeffs[16],
        NT_cor=True,
        BDRF=[0.2],
        interpolate_mu=True,
    )[-1]
    errors, tols = _compare(dict(np.load("Stamnes_results/IotSA_test.npz")), None, None, None, None, u)
    assert all(np.all(errors[name] <= tols[name]) for name in errors)

    # Three layers, thermal emission, direct beam, Lambertian surface
    tau = np.array([0.5, 1.5, 4.0])
    moments = np.array([g ** np.arange(32) for g in (0.2, 0.7, 0.5)])
    u = PythonicDISORT.pydisort(
        tau, np.array([0.3, 0.8, 0.6]), moments, 0.7, 50.0, 0.0, 16,
        f_arr=moments[:, 16],
        NT_cor=True,
        BDRF=[0.1],
        s_poly_coeffs=generate_s_poly_coeffs(tau, np.array([220.0, 250.0, 270.0, 290.0]), 500.0, 700.0),
        b_pos=0.9 * blackbody_contrib_to_BCs(300.0, 500.0, 700.0),
        interpolate_mu=True,
    )[-1]
    errors, tols = _compare(dict(np.load("Stamnes_results/IotSC_test.npz")), None, None, None, None, u)
    assert all(np.all(errors[name] <= tols[name]) for name in errors)


# ===== Consistency tests =====

def test_IotS_reproduces_quadrature_nodes():
    # At the quadrature nodes the integration of the source function reproduces the discrete ordinates solution,
    # and the NT corrections at those `mu` values are those at the quadrature nodes.
    # The same holds for the integral from the top of the layer and the derivative with respect to tau,
    # and the fluxes are unaffected.
    # The second configuration has the features of test problem 10 of Stamnes' DISORT, which compares
    # USRANG = TRUE at the quadrature nodes against USRANG = FALSE: 4 streams, thick layers and a Lambertian surface.
    # The third configuration has no beam source and BC functions with every Fourier mode, which then drive
    # the Fourier modes >= 1, and modes beyond the solved ones.
    print()
    configs = (  # The factor by which the optical depths are multiplied, and the other arguments of `_pydisort`
        (1, {}),
        (5, {"NQuad": 4, "BDRF": [0.5]}),
        (1, {"I0": 0, "b_pos": b_pos_function, "b_neg": b_neg_function}),
    )
    for tau_factor, config in configs:
        # Multiplied like `tau_arr`, the bottom of the atmosphere stays on its bottom
        tau_eval_config = tau_factor * tau_eval
        tau_arr_config = tau_factor * tau_arr
        layer_tops = np.concatenate([[0], np.nextafter(tau_arr_config[:-1], np.inf)])  # Just inside each layer
        tau_top = layer_tops[np.searchsorted(tau_arr_config, tau_eval_config)]  # For the layer of each evaluation point
        for NT_cor in (False, True):
            kwargs = dict(NT_cor=NT_cor, tau_arr=tau_factor * tau_arr, **config)
            mu_arr, flux_up_nodes, flux_down_nodes, u0_nodes, u_nodes = _pydisort(**kwargs)
            _, flux_up, flux_down, u0, u = _pydisort(interpolate_mu=True, **kwargs)
            for tau_derivative_order in (0, -1, 1):
                ref = u_nodes(tau_eval_config, phi_eval, tau_derivative_order)
                res = u(mu_arr, tau_eval_config, phi_eval, tau_derivative_order)
                if tau_derivative_order == -1:
                    ref = ref - u_nodes(tau_top, phi_eval, -1)
                    res = res - u(mu_arr, tau_top, phi_eval, -1)
                assert np.max(np.abs(res - ref)) < 1e-12 * np.max(np.abs(ref))
                ref0 = u0_nodes(tau_eval_config, tau_derivative_order)
                res0 = u0(mu_arr, tau_eval_config, tau_derivative_order)
                if tau_derivative_order == -1:
                    ref0 = ref0 - u0_nodes(tau_top, -1)
                    res0 = res0 - u0(mu_arr, tau_top, -1)
                assert np.max(np.abs(res0 - ref0)) < 1e-12 * np.max(np.abs(ref0))
                assert np.array_equal(
                    flux_up(tau_eval_config, tau_derivative_order),
                    flux_up_nodes(tau_eval_config, tau_derivative_order),
                )
                assert np.array_equal(
                    flux_down(tau_eval_config, tau_derivative_order),
                    flux_down_nodes(tau_eval_config, tau_derivative_order),
                )


def test_IotS_call_patterns():
    # The values do not depend on which other points are evaluated in the same call or in earlier calls
    print()
    for NT_cor in (False, True):
        u = _pydisort(NT_cor=NT_cor, interpolate_mu=True)[-1]
        ref = _pydisort(NT_cor=NT_cor, interpolate_mu=True)[-1](mu_eval, tau_eval, phi_eval)
        scale = np.max(np.abs(ref))
        # One `tau` at a time, the top of the atmosphere first, then one `mu` at a time
        for j in range(tau_eval.size):
            assert np.max(np.abs(u(mu_eval, tau_eval[j], phi_eval) - ref[:, j, :])) < 1e-12 * scale
        for i in range(mu_eval.size):
            assert np.max(np.abs(u(mu_eval[i], tau_eval, phi_eval) - ref[i])) < 1e-12 * scale
        assert np.abs(u(mu_eval[1], tau_eval[2], phi_eval[1]) - ref[1, 2, 1]) < 1e-12 * scale


def test_IotS_u0_and_only_flux():
    # `u0` is the azimuthal average of `u`; with `only_flux=True` it is still returned, and is the same
    print()
    mu_arr, flux_up, flux_down, u0, u = _pydisort(interpolate_mu=True)
    outputs = _pydisort(interpolate_mu=True, only_flux=True)
    assert len(outputs) == 4
    Nphi = 1025  # Many Fourier modes are required to resolve the hot spot of the Hapke BDRF
    phi = 2 * pi * np.arange(Nphi) / Nphi
    for tau_derivative_order in (0, -1, 1):
        ref = u0(mu_eval, tau_eval, tau_derivative_order)
        scale = np.max(np.abs(ref))
        average = np.mean(u(mu_eval, tau_eval, phi, tau_derivative_order), axis=-1)
        assert np.max(np.abs(average - ref)) < 1e-12 * scale
        assert np.max(np.abs(outputs[3](mu_eval, tau_eval, tau_derivative_order) - ref)) < 1e-12 * scale

    # The actinic fluxes are computed from `u0` at the quadrature nodes whether or not `interpolate_mu=True`
    u0_nodes = _pydisort()[3]
    for Fa, Fa_ref in zip(generate_diff_act_flux_funcs(u0), generate_diff_act_flux_funcs(u0_nodes)):
        assert np.array_equal(Fa(tau_eval), Fa_ref(tau_eval))


def test_BDRF_function():
    # A BDRF function gives the solution of its list of Fourier modes, at the quadrature nodes and at arbitrary `mu`:
    # the Hapke BDRF without its hot spot (`B0 = 0`), which has two Fourier modes, also with `NFourier = 1` so that the
    # second singly reflects the direct beam (exactly for a function), and a constant BDRF.
    print()
    W = 0.6
    gamma = np.sqrt(1 - W)
    BDRF = lambda mu, neg_mup, dphi: Hapke(mu, neg_mup, dphi, B0=0, HH=0.06, W=W)
    BDRF_modes = [
        lambda mu, neg_mup: W / 4 / np.add.outer(mu, neg_mup) * (
            np.outer(mu, neg_mup) / 2
            + np.outer((1 + 2 * mu) / (1 + 2 * mu * gamma), (1 + 2 * neg_mup) / (1 + 2 * neg_mup * gamma))
        ),
        lambda mu, neg_mup: -W / 8 / np.add.outer(mu, neg_mup) * np.outer(np.sqrt(1 - mu**2), np.sqrt(1 - neg_mup**2)),
    ]

    for function, modes, NFourier in (
        (BDRF, BDRF_modes, None),
        (BDRF, BDRF_modes, 1),
        (lambda mu, neg_mup, dphi: 0.2, [0.2], None),
    ):
        for NT_cor in (False, True):
            kwargs = dict(NT_cor=NT_cor, NFourier=NFourier)
            _, flux_up_ref, flux_down_ref, u0_ref, u_ref = _pydisort(BDRF=modes, **kwargs)
            _, flux_up, flux_down, u0, u = _pydisort(BDRF=function, **kwargs)
            _, _, _, u0_IotS_ref, u_IotS_ref = _pydisort(interpolate_mu=True, BDRF=modes, **kwargs)
            _, _, _, u0_IotS, u_IotS = _pydisort(interpolate_mu=True, BDRF=function, **kwargs)
            for tau_derivative_order in (0, -1, 1):
                pairs = (
                    (flux_up(tau_eval, tau_derivative_order), flux_up_ref(tau_eval, tau_derivative_order)),
                    (flux_down(tau_eval, tau_derivative_order), flux_down_ref(tau_eval, tau_derivative_order)),
                    (u0(tau_eval, tau_derivative_order), u0_ref(tau_eval, tau_derivative_order)),
                    (u(tau_eval, phi_eval, tau_derivative_order), u_ref(tau_eval, phi_eval, tau_derivative_order)),
                    (u0_IotS(mu_eval, tau_eval, tau_derivative_order), u0_IotS_ref(mu_eval, tau_eval, tau_derivative_order)),
                    (u_IotS(mu_eval, tau_eval, phi_eval, tau_derivative_order),
                     u_IotS_ref(mu_eval, tau_eval, phi_eval, tau_derivative_order)),
                )
                for res_values, ref_values in pairs:
                    assert np.max(np.abs(np.subtract(res_values, ref_values))) < 1e-12 * np.max(np.abs(ref_values))
                    
    mu = np.abs(mu_eval)
    for function, modes in ((BDRF, BDRF_modes), (lambda mu, neg_mup, dphi: 0.2, [0.2])):
        emissivity_from_function = generate_emissivity_from_BDRF(NQuad // 2, function)
        emissivity_from_modes = generate_emissivity_from_BDRF(NQuad // 2, modes)
        res = emissivity_from_function(mu)
        if callable(emissivity_from_modes):
            ref = emissivity_from_modes(mu)
        else:  # It is a float for the constant BDRF
            ref = emissivity_from_modes
        assert np.max(np.abs(res - ref)) < 1e-12 * np.max(np.abs(ref))
    emissivity = generate_emissivity_from_BDRF(NQuad // 2, BDRF)
    assert np.array_equal(emissivity(mu[:, None]), emissivity(mu)[:, None])
    assert generate_emissivity_from_BDRF(NQuad // 2, []) == 1

    mu, neg_mup = np.abs(mu_eval), np.abs(mu_eval[::-1])
    res, ref = compute_BDRF_Fourier_modes(BDRF, mu, neg_mup, 4), compute_BDRF_Fourier_modes(BDRF_modes, mu, neg_mup, 4)
    assert np.max(np.abs(res - ref)) < 1e-12 * np.max(np.abs(ref)) and not np.any(ref[2:])


def test_BC_function():
    # A BC function which does not vary with `phi` gives exactly the solution of the float which it returns, at the
    # quadrature nodes and at arbitrary `mu`, and the Fourier modes of a BC function are those of its definition.
    print()
    for interpolate_mu in (False, True):
        _, flux_up_ref, flux_down_ref, u0_ref, u_ref = _pydisort(interpolate_mu=interpolate_mu)
        _, flux_up, flux_down, u0, u = _pydisort(
            interpolate_mu=interpolate_mu, b_pos=lambda mu, phi: 0.3, b_neg=lambda mu, phi: 0.1
        )
        args = (mu_eval, tau_eval) if interpolate_mu else (tau_eval,)
        for tau_derivative_order in (0, -1, 1):
            assert np.array_equal(flux_up(tau_eval, tau_derivative_order), flux_up_ref(tau_eval, tau_derivative_order))
            assert np.array_equal(flux_down(tau_eval, tau_derivative_order), flux_down_ref(tau_eval, tau_derivative_order))
            assert np.array_equal(u0(*args, tau_derivative_order), u0_ref(*args, tau_derivative_order))
            assert np.array_equal(
                u(*args, phi_eval, tau_derivative_order), u_ref(*args, phi_eval, tau_derivative_order)
            )

    mu = np.abs(mu_eval)
    ref = np.zeros((NQuad + 2, mu.size))
    ref[0] = 0.1 + 0.05 * mu
    ref[1] = ref[NQuad + 1] = 0.02 * np.sqrt(1 - mu**2)
    res = compute_BC_Fourier_modes(b_neg_function, mu, 1.0, NQuad + 2)
    assert np.max(np.abs(res - ref)) < 1e-12 * np.max(np.abs(ref))
    assert np.array_equal(compute_BC_Fourier_modes(0.1, mu, 1.0, 3), [np.full(mu.size, 0.1), np.zeros(mu.size), np.zeros(mu.size)])



def test_azimuths_passed_to_functions():
    # `u` must accept any `phi` but call the BC and BDRF functions only within [0, 2pi] and [0, pi] respectively, on which
    # their Fourier modes are computed, since users may tabulate them there. The functions are NaN outside these intervals.
    print()
    phi = np.array([-7, -0.5, 0, 4, 2 * pi, 7])
    b_neg_principal = lambda mu, phi: np.where((phi >= 0) & (phi <= 2 * pi), b_neg_function(mu, phi), np.nan)
    BDRF_principal = lambda mu, neg_mup, dphi: np.where(
        (dphi >= 0) & (dphi <= pi), Hapke_BDRF(mu, neg_mup, dphi), np.nan
    )
    for interpolate_mu in (False, True):
        args = (mu_eval, tau_eval, phi) if interpolate_mu else (tau_eval, phi)
        ref = _pydisort(interpolate_mu=interpolate_mu, b_neg=b_neg_function)[-1](*args)
        res = _pydisort(interpolate_mu=interpolate_mu, b_neg=b_neg_principal, BDRF=BDRF_principal)[-1](*args)
        assert np.max(np.abs(res - ref)) < 1e-12 * np.max(np.abs(ref))


@pytest.fixture
def NFourier_solved(monkeypatch):
    # Tests that `pydisort` only solves the necessary Fourier modes, which cannot be seen from the intensities
    # since they agree either way. The solver is wrapped to record how many modes each call to `pydisort` solves.
    NFourier_solved = []

    def solve_and_record(NFourier, *args):
        NFourier_solved.append(NFourier)
        return _solve_for_gen_and_part_sols(NFourier, *args)

    monkeypatch.setattr("PythonicDISORT._assemble_intensity_and_fluxes._solve_for_gen_and_part_sols", solve_and_record)
    return NFourier_solved



def test_phi_independent_intensity(NFourier_solved):
    # If there is no beam or it is vertical, and the BCs do not vary with `phi`, then only the zeroth Fourier mode is
    # solved for and the Fourier error is exactly 0. Skipping the other modes must not change the intensity.
    # The references (which solve for every mode) use a negligible beam and a negligibly slanted beam.
    print()
    emission = lambda mu, phi: 0.2 * emissivity(mu)
    for config, near_limit in (
        ({"I0": 0}, {"I0": 1e-20}),
        ({"I0": 0, "b_pos": emission}, {"I0": 1e-20, "b_pos": emission}),
        ({"mu0": 1}, {"mu0": 1 - 1e-14}),
    ):
        for interpolate_mu in (False, True):
            args = (mu_eval, tau_eval, phi_eval) if interpolate_mu else (tau_eval, phi_eval)
            u = _pydisort(NT_cor=True, interpolate_mu=interpolate_mu, **config)[-1]
            u_near_limit = _pydisort(NT_cor=True, interpolate_mu=interpolate_mu, **near_limit)[-1]
            assert NFourier_solved[-2:] == [1, NQuad]
            res, Fourier_error = u(*args, return_Fourier_error=True)
            ref = u_near_limit(*args)
            diff = np.max(np.abs(res - ref)) / np.max(np.abs(ref))
            print(f"Limit in {list(config)}, interpolate_mu={interpolate_mu}: max diff relative to max {diff:.2e}")
            assert diff < 1e-6
            assert Fourier_error == 0

    # Every Fourier mode is solved for if a BC varies with `phi`
    _pydisort(I0=0, b_neg=b_neg_function)
    assert NFourier_solved[-1] == NQuad



def test_unscattered_Fourier_modes(NFourier_solved):
    # The trailing Fourier modes are not solved for if no layer scatters them, and the Fourier error is then 0.
    # Skipping them must not change the intensity. To get the reference, which solves for every mode, we add 1e-9 to
    # the last phase function coefficient so that the last mode is scattered.
    print()
    isotropic = 0.0 ** np.arange(64)
    Rayleigh = isotropic.copy()
    Rayleigh[2] = 0.1
    weakly_peaked = 0.01 ** np.arange(64)  # Its coefficients of degree >= 5 are negligible
    BDRF_modes = [0.2, lambda mu, neg_mup: 0.1 * np.outer(np.sqrt(1 - mu**2), np.sqrt(1 - neg_mup**2))]
    for Leg_coeffs, config, NFourier_needed in (
        (isotropic, {}, 1),
        (Rayleigh, {"b_pos": b_pos_function}, 3),
        (weakly_peaked, {}, 5),
        # The Fourier modes of `b_neg` which the BDRF reflects must be solved for
        (isotropic, {"b_neg": b_neg_function, "BDRF": []}, 1),
        (isotropic, {"b_neg": b_neg_function, "BDRF": BDRF_modes}, 2),
        (isotropic, {"b_neg": b_neg_function}, NQuad),
    ):
        Leg_coeffs_all = np.tile(Leg_coeffs, (NLayers, 1))
        Leg_coeffs_all_perturbed = Leg_coeffs_all.copy()
        Leg_coeffs_all_perturbed[:, NQuad - 1] += 1e-9
        for interpolate_mu in (False, True):
            args = (mu_eval, tau_eval, phi_eval) if interpolate_mu else (tau_eval, phi_eval)
            kwargs = dict(NT_cor=True, interpolate_mu=interpolate_mu, **config)
            u = _pydisort(Leg_coeffs_all=Leg_coeffs_all, **kwargs)[-1]
            u_all_modes = _pydisort(Leg_coeffs_all=Leg_coeffs_all_perturbed, **kwargs)[-1]
            assert NFourier_solved[-2:] == [NFourier_needed, NQuad]
            res, Fourier_error = u(*args, return_Fourier_error=True)
            ref = u_all_modes(*args)
            diff = np.max(np.abs(res - ref)) / np.max(np.abs(ref))
            print(f"{NFourier_needed} modes, interpolate_mu={interpolate_mu}: max diff relative to max {diff:.2e}")
            assert diff < 1e-7
            assert Fourier_error == 0 or NFourier_needed == NQuad


def test_IotS_Fourier_error():
    print()
    u = _pydisort(interpolate_mu=True)[-1]
    for tau_derivative_order in (0, -1, 1):
        vals, Fourier_error = u(mu_eval, tau_eval, phi_eval, tau_derivative_order, True)
        assert np.array_equal(vals, u(mu_eval, tau_eval, phi_eval, tau_derivative_order))
        assert np.isscalar(Fourier_error) and Fourier_error >= 0
    # Fourier modes >= 1 vanish at mu = +-1
    assert u(np.array([1.0, -1.0]), tau_eval, phi_eval, 0, True)[1] < 1e-12
    # Consequently, `NFourier = 1` is exact, 
    # though our convention is to set the Fourier error to `NaN` when `NFourier=1`.
    for NT_cor in (False, True):
        u_ref = _pydisort(interpolate_mu=True, NT_cor=NT_cor)[-1]
        u = _pydisort(interpolate_mu=True, NT_cor=NT_cor, NFourier=1)[-1]
        ref = u_ref(np.array([1.0, -1.0]), tau_eval, phi_eval)
        res, Fourier_error = u(np.array([1.0, -1.0]), tau_eval, phi_eval, 0, True)
        assert np.max(np.abs(res - ref)) < 1e-12 * np.max(np.abs(ref))
        assert np.isnan(Fourier_error)



def test_Fourier_error_is_last_change():
    # The Fourier error is the relative change of the intensity from its last Fourier mode:
    # max |u(NFourier) - u(NFourier - 1)| / |u(NFourier)|, as in `test_NT_Fourier_error`. It thus excludes the BCs which
    # are transmitted and the direct beam which the BDRF reflects, since they are exact whatever `NFourier` is.
    print()
    BDRF_modes = [0.2, lambda mu, neg_mup: 0.1 * np.outer(np.sqrt(1 - mu**2), np.sqrt(1 - neg_mup**2))]
    for config in (
        {"BDRF": BDRF_modes},
        {"b_neg": b_neg_function},
        {"b_pos": b_pos_function},
        {"b_neg": b_neg_function, "NLeg": 1},  # `NFourier > NLeg`
    ):
        for NT_cor in (False, True):
            for interpolate_mu in (False, True):
                # Near the boundaries, where the entering intensity is largest
                args = ([0, tau_arr[-1]], phi_eval)
                if interpolate_mu:
                    args = (mu_eval,) + args
                kwargs = dict(NT_cor=NT_cor, interpolate_mu=interpolate_mu, **config)
                u = _pydisort(NFourier=2, **kwargs)[-1]
                u_prev = _pydisort(NFourier=1, **kwargs)[-1]
                for tau_derivative_order in (0, -1, 1):
                    vals, Fourier_error = u(*args, tau_derivative_order, True)
                    ref = np.max(np.abs(vals - u_prev(*args, tau_derivative_order)) / np.abs(vals))
                    print(f"{list(config)}, order {tau_derivative_order}: error {Fourier_error:.6e}, change {ref:.6e}")
                    assert np.abs(Fourier_error - ref) <= 1e-8 * ref



def test_Fourier_error_NLeg_1():
    # With `NLeg = 1` only the zeroth mode is scattered, so the Fourier error is 0 unless `NFourier = 1` is passed
    print()
    for NT_cor in (False, True):
        for interpolate_mu in (False, True):
            args = (mu_eval, tau_eval, phi_eval) if interpolate_mu else (tau_eval, phi_eval)
            kwargs = dict(NLeg=1, NT_cor=NT_cor, interpolate_mu=interpolate_mu)
            assert _pydisort(**kwargs)[-1](*args, return_Fourier_error=True)[1] == 0
            assert np.isnan(_pydisort(NFourier=1, **kwargs)[-1](*args, return_Fourier_error=True)[1])



def test_small_NLeg():
    # If the phase function has only `NLeg` coefficients, then `NLeg` gives the same solution as `NLeg = NQuad`, even
    # though the BDRF reflects the Fourier modes >= `NLeg` of `b_neg`, most noticeably if the atmosphere is thin
    print()
    b_neg = lambda mu, phi: 0.1 * np.exp(np.sqrt(1 - mu**2) * np.cos(phi - 1.0))  # Has every Fourier mode
    for NLeg in (1, 3):
        kwargs = dict(Leg_coeffs_all=Leg_coeffs_all * (np.arange(64) < NLeg), tau_arr=0.02 * tau_arr, b_neg=b_neg)
        for interpolate_mu in (False, True):
            args = (0.02 * tau_eval, phi_eval)
            if interpolate_mu:
                args = (mu_eval,) + args
            for cache_asso_leg in (None, "no_mu0", "mu0"):
                kwargs.update(interpolate_mu=interpolate_mu, cache_asso_leg=cache_asso_leg)
                ref, Fourier_error_ref = _pydisort(**kwargs)[-1](*args, return_Fourier_error=True)
                res, Fourier_error = _pydisort(NLeg=NLeg, **kwargs)[-1](*args, return_Fourier_error=True)
                assert np.max(np.abs(res - ref)) <= 1e-12 * np.max(np.abs(ref))
                assert np.abs(Fourier_error - Fourier_error_ref) <= 1e-12


def test_NaN_Fourier_error(NFourier_solved):
    # If the intensity has a `NaN`, then the Fourier error should also be `NaN`
    b_pos = lambda mu, phi: np.where(phi == phi_eval[0], np.nan, 0.2 * emissivity(mu))
    for I0, NFourier_needed in ((1.3, NQuad), (0, 1)):
        for NT_cor in (False, True):
            for interpolate_mu in (False, True):
                args = (mu_eval, tau_eval, phi_eval) if interpolate_mu else (tau_eval, phi_eval)
                u = _pydisort(I0=I0, b_pos=b_pos, NT_cor=NT_cor, interpolate_mu=interpolate_mu)[-1]
                assert NFourier_solved[-1] == NFourier_needed
                res, Fourier_error = u(*args, return_Fourier_error=True)
                assert np.any(np.isnan(res)) and not np.all(np.isnan(res))
                assert np.isnan(Fourier_error)


# ===== Identity tests =====

def test_IotS_boundary_conditions():
    # The boundary conditions hold at every `mu`, down to |mu| = 1e-8 (and at every `phi` for BC functions)
    print()
    _, _, _, u0, u = _pydisort(interpolate_mu=True)
    mu_down = -np.concatenate([[1e-8], np.abs(mu_eval)])
    assert np.max(np.abs(u0(mu_down, 0) - b_neg)) <= 1e-12 * b_neg
    assert np.max(np.abs(u(mu_down, 0, phi_eval) - b_neg)) <= 1e-12 * b_neg

    BCs = dict(b_pos=b_pos_function, b_neg=b_neg_function, BDRF=[])
    mu_arr, _, _, _, u_nodes = _pydisort(**BCs)
    _, _, _, u0, u = _pydisort(interpolate_mu=True, **BCs)
    mu_up, N = -mu_down, NQuad // 2
    for res, ref in (
        (u(mu_down, 0, phi_eval), b_neg_function(mu_up[:, None], phi_eval[None, :])),
        (u(mu_up, tau_arr[-1], phi_eval), b_pos_function(mu_up[:, None], phi_eval[None, :])),
        (u_nodes(0, phi_eval)[N:], b_neg_function(-mu_arr[N:, None], phi_eval[None, :])),
        (u_nodes(tau_arr[-1], phi_eval)[:N], b_pos_function(mu_arr[:N, None], phi_eval[None, :])),
        # The zeroth Fourier modes of the BC functions
        (u0(mu_down, 0), 0.1 - 0.05 * mu_down),
        (u0(mu_up, tau_arr[-1]), compute_BC_Fourier_modes(b_pos_function, mu_up, 1.0, 1)[0]),
    ):
        assert np.max(np.abs(res - ref)) <= 1e-12 * np.max(np.abs(ref))

    # The BCs hold even for a narrow (non-beam) source in `b_neg` which the quadrature nodes miss. 
    # The solver sees no `phi` dependence and only solves for the zeroth mode (as intended).
    # The function `u` gets the source directly from `b_neg`.
    narrow_source = lambda mu, phi: 1.0 * ((np.abs(mu - 0.6) < 1e-3) & (np.abs(phi - 1.0) < 1e-3))
    u = _pydisort(interpolate_mu=True, I0=0, b_neg=narrow_source)[-1]
    assert np.abs(u(-0.6, 0, 1.0) - 1) <= 1e-12


def test_IotS_antiderivative():
    # The tau-integral over each layer against adaptive quadrature, at arbitrary mu
    print()
    for NT_cor in (False, True):
        for BCs in ({}, {"b_pos": b_pos_function, "b_neg": b_neg_function}):
            u = _pydisort(NT_cor=NT_cor, interpolate_mu=True, **BCs)[-1]
            diff, tol = _compare_antiderivative(lambda tau, *args: u(mu_eval, tau, phi_eval, *args), tau_arr)
            assert diff <= tol


def test_IotS_derivative():
    # The tau-derivative against central finite differences of the intensity, at arbitrary mu
    print()
    tau_interior = np.random.default_rng(1).uniform(0.01, tau_arr[-1] - 0.01, 12)
    for NT_cor in (False, True):
        for BCs in ({}, {"b_pos": b_pos_function, "b_neg": b_neg_function}):
            _, _, _, u0, u = _pydisort(NT_cor=NT_cor, interpolate_mu=True, **BCs)
            diff, tol = _compare_derivative(lambda tau, *args: u(mu_eval, tau, phi_eval, *args), tau_interior)
            assert diff <= tol
            diff, tol = _compare_derivative(lambda tau, *args: u0(mu_eval, tau, *args), tau_interior)
            assert diff <= tol


# ===== Input-handling tests =====

def test_BDRF_function_input_checks():
    print()
    with pytest.raises(ValueError):
        _pydisort(BDRF=lambda mu, neg_mup, dphi: 0.2, Nphi_BDRF=0)
    # A float is not a list, and a mode function must return the outer product
    with pytest.raises(ValueError):
        _pydisort(BDRF=0.2)
    with pytest.raises(ValueError):
        _pydisort(BDRF=[lambda mu, neg_mup: 0.1 + 0.05 * mu * neg_mup])
    # A mode may be a 0-d array but not a larger one, and changing the list after the solve must not change `u`
    with pytest.raises(TypeError):
        _pydisort(I0=0, BDRF=[np.full((NQuad // 2, NQuad // 2), 0.1)])
    assert generate_emissivity_from_BDRF(NQuad // 2, [np.array(0.1)]) == 0.9
    BDRF = [np.array(0.1)]
    u = _pydisort(interpolate_mu=True, BDRF=BDRF)[-1]
    BDRF[0] = 0.8
    ref = _pydisort(interpolate_mu=True, BDRF=[0.1])[-1](mu_eval, tau_eval, phi_eval)
    assert np.array_equal(u(mu_eval, tau_eval, phi_eval), ref)


def test_BC_function_input_checks():
    print()
    for kwargs in (
        {"b_pos": np.full(NQuad // 2, 0.3)},  # Arrays are no longer accepted
        {"b_neg": [0.1]},
        {"b_pos": b_pos_function, "Nphi_bpos": 0},
        {"b_neg": b_neg_function, "Nphi_bneg": 0},
    ):
        with pytest.raises(ValueError):
            _pydisort(**kwargs)



@pytest.mark.filterwarnings("error:`b_pos` and `b_neg` must be even")
def test_BC_function_evenness(monkeypatch):
    """Functions which are not even about `phi0` (1 here), if only slightly, must cause a warning
    which reports the tested angles, but even functions must not."""
    monkeypatch.setattr(PythonicDISORT.subroutines, "_rng", np.random.default_rng(0))  # Seed the tested angles
    uneven = lambda mu, phi: 2 + 1e-4 * np.sign(np.sin(phi - 1.0))
    for name in ("b_pos", "b_neg"):
        with pytest.warns(UserWarning, match=r"must be even .* `phi = \d\.\d{3}` and `\d\.\d{3}`"):
            _pydisort(**{name: uneven})
    u = _pydisort(b_pos=b_pos_function, b_neg=b_neg_function, interpolate_mu=True)[4]
    u(mu_eval, tau_eval, phi_eval)


def test_IotS_input_checks():
    print()
    u = _pydisort(interpolate_mu=True)[-1]
    with pytest.raises(ValueError):
        u(1.1, 0, 0)
    with pytest.raises(ValueError):
        u(0.5, tau_arr[-1] * 1.1, 0)
    # `mu` values with |mu| < 1e-8 are evaluated at |mu| = 1e-8 (`mu = 0` at 1e-8)
    mu_small = np.array([0.0, -0.0, -1e-9, 1e-9, 1e-300, 0.5])
    mu_snapped = np.array([1e-8, 1e-8, -1e-8, 1e-8, 1e-8, 0.5])
    for NT_cor in (False, True):
        u = _pydisort(NT_cor=NT_cor, interpolate_mu=True)[-1]
        for tau_derivative_order in (0, -1, 1):
            vals = u(mu_small, tau_eval, phi_eval, tau_derivative_order)
            assert np.array_equal(vals, u(mu_snapped, tau_eval, phi_eval, tau_derivative_order))
    # `True` was the antiderivative of the boolean flag which `tau_derivative_order` replaced; it must not be read as 1
    with pytest.raises(ValueError):
        u(0.5, 0.5, 0, True)
    with pytest.raises(ValueError):
        u(0.5, 0.5, 0, 2)
