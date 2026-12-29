from PythonicDISORT.subroutines import (
    _beam_tau_derivative,
    _mathscr_v_coeffs,
    _poly_tau_derivative,
    _Fourier_error,
    _masked_to_nan,
    compute_BC_Fourier_modes,
    compute_BDRF_Fourier_modes,
)
from PythonicDISORT._solve_for_gen_and_part_sols import _solve_for_gen_and_part_sols
from PythonicDISORT._solve_for_coeffs import _solve_for_coeffs
from PythonicDISORT._IotS import _build_IotS

import numpy as np
from math import pi

def _assemble_intensity_and_fluxes(
    scaled_omega_arr,                   # Delta-scaled single-scattering albedos
    tau_arr,                            # Lower boundary of layers
    tau_arr_with_0,                     # Lower boundary of layers with 0 inserted in front
    scaled_tau_arr_with_0,              # Delta-scaled lower boundary of layers with 0 inserted in front
    mu_arr_pos,                         # Upper hemisphere quadrature nodes (cosine polar angles)
    M_inv, W,                           # 1) 1 / `mu_arr_pos`; 2) quadrature weights for each hemisphere
    N, NQuad, NLeg, Nscoeffs,           # Number of 1) upper 2) both hemispheres quadrature nodes; 3) phase function 4) isotropic source coefficients
    NFourier, NLayers, NBDRF,           # Number of 1) intensity Fourier modes requested; 2) layers; 3) BDRF Fourier modes
    weighted_scaled_Leg_coeffs,         # Weighted and delta-scaled Legendre coefficients
    BDRF,                               # BDRF Fourier modes (list) or BDRF (function)
    Nphi_BDRF,                          # Number of quadrature nodes for the Fourier modes of a BDRF function
    mu0, I0, I0_div_4pi, phi0,          # Direct beam parameters
    there_is_beam_source,               # Is there a beam source?
    mu0_arr,                            # Cosine of the direct beam in each layer
    slant_tau_arr_with_0,               # Slant optical depth of the direct beam at each layer boundary
    scaled_mu0_arr,                     # Cosine of the direct beam in each delta-scaled layer
    scaled_slant_tau_arr_with_0,        # Slant optical depth of the direct beam at each delta-scaled layer boundary
    beam_arr_with_0,                    # Transmittance of the direct beam at each delta-scaled layer boundary
    b_pos, b_neg,                       # Dirichlet BCs (floats or functions)
    Nphi_bpos, Nphi_bneg,               # Number of quadrature nodes for the Fourier modes of each BC function
    scaled_s_poly_coeffs,               # Delta-scaled polynomial coefficients of isotropic source
    there_is_iso_source,                # Is there an isotropic source?
    scale_tau,                          # Delta-scale factor for tau
    process_tau,                        # Checks `tau` and `tau_derivative_order`; gives the layer index and delta-scaled `tau`
    only_flux,                          # Only compute fluxes?
    use_banded_solver_NLayers,          # Number of layers above or equal which to use the banded solver
    cache_asso_leg,                     # Associated Legendre table cache mode: None, "no_mu0" or "mu0"
    interpolate_mu,                     # Should the intensity functions take `mu` as an argument?
):
    """Solves for each Fourier mode of the intensity and assembles the solution functions.
    Returns the upward flux `flux_up`, the downward flux `flux_down`, the zeroth Fourier mode of the intensity `u0`
    and, unless `only_flux=True`, the intensity `u`.
    If `interpolate_mu`, `u0` and `u` are those of `_build_IotS`, which take `mu` as their first argument.

    This function is wrapped by the `pydisort` function. It should be called through `pydisort` and never directly.
    It has many seemingly redundant arguments, which are described below, to maximize precomputation in `pydisort`.
    These arguments are passed on to the `_solve_for_gen_and_part_sols`, `_mathscr_v_coeffs`, `_solve_for_coeffs`
    and `_build_IotS` functions which this function wraps.
    See the Jupyter Notebook, especially section 3, for documentation, explanation and derivation.

    Every solution function is a sum of exponentials in `tau` and, if there are isotropic internal sources,
    a polynomial in `tau`.

    Arguments of _assemble_intensity_and_fluxes
    |            Variable            |                 Type / Shape                 |
    | ------------------------------ | -------------------------------------------- |
    | `scaled_omega_arr`             | `NLayers`                                    |
    | `tau_arr`                      | `NLayers`                                    |
    | `tau_arr_with_0`               | `NLayers + 1`                                |
    | `scaled_tau_arr_with_0`        | `NLayers + 1`                                |
    | `mu_arr_pos`                   | `NQuad/2`                                    |
    | `M_inv`                        | `NQuad/2`                                    |
    | `W`                            | `NQuad/2`                                    |
    | `N`                            | scalar                                       |
    | `NQuad`                        | scalar                                       |
    | `NLeg`                         | scalar                                       |
    | `Nscoeffs`                     | scalar                                       |
    | `NFourier`                     | scalar                                       |
    | `NLayers`                      | scalar                                       |
    | `NBDRF`                        | scalar                                       |
    | `weighted_scaled_Leg_coeffs`   | `NLayers x NLeg`                             |
    | `BDRF`                         | `NBDRF` or function                          |
    | `Nphi_BDRF`                    | scalar                                       |
    | `mu0`                          | scalar                                       |
    | `I0`                           | scalar                                       |
    | `I0_div_4pi`                   | scalar                                       |
    | `phi0`                         | scalar                                       |
    | `there_is_beam_source`         | boolean                                      |
    | `mu0_arr`                      | `NLayers` or `None`                          |
    | `slant_tau_arr_with_0`         | `NLayers + 1` or `None`                      |
    | `scaled_mu0_arr`               | `NLayers` or `None`                          |
    | `scaled_slant_tau_arr_with_0`  | `NLayers + 1` or `None`                      |
    | `beam_arr_with_0`              | `NLayers + 1` or `None`                      |
    | `b_pos`                        | scalar or function                           |
    | `b_neg`                        | scalar or function                           |
    | `Nphi_bpos`                    | scalar                                       |
    | `Nphi_bneg`                    | scalar                                       |
    | `scaled_s_poly_coeffs`         | `NLayers x Nscoeffs`                         |
    | `there_is_iso_source`          | boolean                                      |
    | `scale_tau`                    | `NLayers`                                    |
    | `process_tau`                  | function                                     |
    | `only_flux`                    | boolean                                      |
    | `use_banded_solver_NLayers`    | scalar                                       |
    | `cache_asso_leg`               | None, "no_mu0" or "mu0"                      |
    | `interpolate_mu`               | boolean                                      |

    Notable internal variables of _assemble_intensity_and_fluxes
    |      Variable           |             Type / Shape               |
    | ----------------------- | -------------------------------------- |
    | `scattered_mode_counts` | `NLayers`                              | Number of Fourier modes which each layer scatters
    | `Nm_needed`             | scalar                                 | Number of Fourier modes which must be solved; `NFourier` is reduced to it
    | `G_collect`             | `NFourier x NLayers x NQuad x NQuad`   |
    | `K_collect`             | `NFourier x NLayers x NQuad`           |
    | `B_collect`             | `NFourier x NLayers x NQuad` or `None` |
    | `mathscr_v_coeffs`      | `NLayers x NQuad x Nscoeffs` or `None` |
    | `BDRF_at_nodes`         | `min(NFourier, NBDRF) x NQuad/2 x NQuad/2` |
    | `BDRF_at_mu0`           | `NBDRF x NQuad/2 x 1` or `None`        |
    | `reflected_beam`        | scalar or `None`                       | The direct beam which the BDRF reflects, without the BDRF
    | `b_pos_at_nodes`        | `NFourier x NQuad/2`                   | Fourier modes of `b_pos` at the upward quadrature nodes
    | `b_neg_at_nodes`        | `NFourier x NQuad/2`                   | Same of `b_neg` at the downward quadrature nodes
    | `C_collect`             | `NFourier x NLayers x NQuad`           |
    | `GC_collect`            | `NFourier x NLayers x NQuad x NQuad`   |
    | `tau_rates`             | `NFourier x NLayers x NQuad`           | Rate of each exponential with respect to `tau`
    | `scaled_tau_refs`       | `NLayers x NQuad`                      | Delta-scaled optical depth at which each exponential equals 1
    """
    # ==========================================================================================================================
    # Skip the Fourier modes which need not be solved
    # Refer to section 3.1.2 of the Comprehensive Documentation
    # ==========================================================================================================================

    # The Fourier modes of the BCs at the quadrature nodes, upward for `b_pos` and downward for `b_neg`
    b_pos_at_nodes = compute_BC_Fourier_modes(b_pos, mu_arr_pos, phi0, NFourier, Nphi_bpos)
    b_neg_at_nodes = compute_BC_Fourier_modes(b_neg, mu_arr_pos, phi0, NFourier, Nphi_bneg)

    # Scattering kernel coefficients, and the number of Fourier modes which each layer scatters. Mode m involves the
    # degrees >= m, so the latter is one more than the last significant degree
    omega_times_Leg_coeffs = (scaled_omega_arr[:, None] / 2) * weighted_scaled_Leg_coeffs         # (NLayers, NLeg)
    is_significant = np.abs(omega_times_Leg_coeffs) > 1e-8
    scattered_mode_counts = np.max(is_significant * np.arange(1, NLeg + 1), axis=1)               # (NLayers,)

    # Number of Fourier modes which must be solved. Those >= 1 vanish unless a slanted beam or a BC drives them. If driven,
    # they are only attenuated from the boundaries, which `_boundary_beyond` adds exactly, unless
    # 1) a layer scatters them, or 2) the BDRF reflects those of `b_neg`
    beam_is_slanted = there_is_beam_source and mu0 < 1
    b_neg_drives_modes = np.any(b_neg_at_nodes[1:])
    modes_are_driven = beam_is_slanted or b_neg_drives_modes or np.any(b_pos_at_nodes[1:])
    Nm_needed = max(1, modes_are_driven * np.max(scattered_mode_counts), b_neg_drives_modes * NBDRF)

    # The Fourier error, if it is known without evaluating the last mode
    if NFourier == 1:
        known_Fourier_error = np.nan  # The zeroth mode says nothing about convergence
    elif NFourier > Nm_needed:
        known_Fourier_error = 0.0     # The last mode is skipped
    else:
        known_Fourier_error = None
    # From here on, `NFourier` is the number of modes solved, and not necessarily the number passed by the user
    NFourier = min(NFourier, Nm_needed)
    b_pos_at_nodes = b_pos_at_nodes[:NFourier]
    b_neg_at_nodes = b_neg_at_nodes[:NFourier]

    # ==========================================================================================================================
    # Assemble uncorrected intensity and flux functions
    # ==========================================================================================================================

    # Compute all the necessary quantities
    # --------------------------------------------------------------------------------------------------------------------------
    G_collect, K_collect, B_collect, G_inv_mu_inv_0, asso_leg_table, omega_times_Leg_collect = _solve_for_gen_and_part_sols(
        NFourier,
        mu_arr_pos,
        M_inv, W,
        N, NQuad, NLeg,
        NLayers,
        omega_times_Leg_coeffs, scattered_mode_counts,
        mu0, I0_div_4pi,
        there_is_beam_source,
        scaled_mu0_arr,
        there_is_iso_source,
        cache_asso_leg,
    )
    # Particular solution for isotropic internal sources (refer to section 3.5.1 of the Comprehensive Documentation)
    if there_is_iso_source:
        mathscr_v_coeffs = _mathscr_v_coeffs(
            Nscoeffs,
            scaled_s_poly_coeffs,
            G_collect[0],
            K_collect[0],
            G_inv_mu_inv_0,
        )
    else:
        mathscr_v_coeffs = None

    # The modes of a BDRF list from `NFourier` on are only used to reflect a slanted beam, in `_boundary_beyond`
    if callable(BDRF) or only_flux or not beam_is_slanted:
        NBDRF = min(NBDRF, NFourier)
    # The BDRF Fourier modes at the quadrature nodes and, for the direct beam, at `mu0`; all `NBDRF` of the latter, as
    # `_boundary_beyond` reflects the direct beam by those beyond `NFourier`. The direct beam which the BDRF reflects
    # is `mathscr_X_pos` without the BDRF, times the transmittance of the beam
    BDRF_at_nodes = compute_BDRF_Fourier_modes(BDRF, mu_arr_pos, mu_arr_pos, min(NFourier, NBDRF), Nphi_BDRF)
    if there_is_beam_source:
        BDRF_at_mu0 = compute_BDRF_Fourier_modes(BDRF, mu_arr_pos, np.array([mu0]), NBDRF, Nphi_BDRF)
        reflected_beam = 4 * mu0 * I0_div_4pi * beam_arr_with_0[-1]
    else:
        BDRF_at_mu0 = reflected_beam = None
    mu_arr_pos_times_W = mu_arr_pos * W

    C_collect = _solve_for_coeffs(
        NFourier,
        G_collect,
        K_collect,
        B_collect,
        mathscr_v_coeffs,
        scaled_tau_arr_with_0,
        mu_arr_pos_times_W,
        N, NQuad, Nscoeffs,
        NLayers, NBDRF,
        BDRF_at_nodes, BDRF_at_mu0,
        reflected_beam,
        there_is_beam_source,
        beam_arr_with_0,
        b_pos_at_nodes, b_neg_at_nodes,
        there_is_iso_source,
        use_banded_solver_NLayers,
    )

    GC_collect = G_collect * C_collect[:, :, None, :]
    tau_rates = scale_tau[None, :, None] * K_collect
    # Each exponential is measured from the boundary of its layer where it is largest, so it equals 1 there and cannot
    # overflow: the bottom if its eigenvalue is positive, the top if negative. These are Stamnes-Conklin's substitutions
    # (section 3.5.2 of the Comprehensive Documentation). `C_collect` was solved for with them, so it requires these references.
    scaled_tau_refs = np.concatenate(
        [np.tile(scaled_tau_arr_with_0[1:, None], N), np.tile(scaled_tau_arr_with_0[:-1, None], N)], axis=1
    )
    # --------------------------------------------------------------------------------------------------------------------------

    # The intensity which enters the atmosphere beyond the `NFourier` resolved modes
    # Refer to sections 1.6 and 3.1.1 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    # It is that of a BC which is a function, and the direct beam singly reflected by the BDRF. It is exact whatever
    # `NFourier` is, so the Fourier error must exclude what enters in the last mode, hence `>=` below. If the BDRF is
    # a function, then `NBDRF = NFourier` was set above.
    reflects_beam_beyond = beam_is_slanted and NBDRF >= NFourier
    if reflects_beam_beyond or callable(b_pos) or callable(b_neg):

        def _boundary_beyond(mu, b_at_mu, BDRF_at_mu_mu0, l, scaled_tau, phi, cosines, tau_derivative_order):
            """The intensity which enters the atmosphere beyond the `NFourier` solved modes, attenuated from
            the boundary to each `tau`, or its `tau`-derivative or antiderivative.

            Arguments of _boundary_beyond
            |        Variable        |        Shape         |
            | ---------------------- | -------------------- |
            | `mu`                   | `Nmu`                | Cosines of one hemisphere, which determines the boundary
            | `b_at_mu`              | `NFourier x Nmu`     | Fourier modes at `mu` of the BC at that boundary
            | `BDRF_at_mu_mu0`       | `NBDRF x Nmu x 1`    | BDRF Fourier modes at `mu` and `mu0`; not used if `mu` is downward
            | `l`, `scaled_tau`      | `Ntau`               | Layer indices and delta-scaled `tau`, from `process_tau`
            | `phi`                  | `Nphi`               |
            | `cosines`              | `NFourier x Nphi`    | Cosine of each Fourier mode at `phi`
            | `tau_derivative_order` | scalar               |

            Returns that intensity (`Nmu x Ntau x Nphi`) and, without its cosine, that which enters in the last
            solved mode (`Nmu x Ntau`). Both are 0 if the BC is a float and no direct beam is reflected.
            """
            upward = mu[0] > 0
            b = b_pos if upward else b_neg
            if not (callable(b) or (upward and reflects_beam_beyond)):
                return 0, 0
            # Attenuation along `mu` from the boundary to each `tau` in the delta-scaled atmosphere, or its `tau`-derivative
            # or antiderivative. If `tau_derivative_order` is 0, this is exactly the integrating factor in `_IotS.py`.
            from_boundary = scaled_tau_arr_with_0[-1] - scaled_tau if upward else scaled_tau
            path_attenuation = np.exp(-from_boundary[None, :] / np.abs(mu)[:, None]) * (
                scale_tau[l][None, :] / mu[:, None]
            ) ** tau_derivative_order  # (Nmu, Ntau)
            # The intensity entering at the boundary beyond the first `NFourier` modes; (Nmu, Nphi)
            boundary = np.zeros((mu.size, phi.size))
            boundary_last_mode = np.zeros(mu.size)
            # The BC minus its first `NFourier` modes
            if callable(b):
                boundary += _masked_to_nan(b(np.abs(mu)[:, None], np.mod(phi, 2 * pi)[None, :])) - b_at_mu.T @ cosines
                boundary_last_mode += b_at_mu[-1]
            # The BDRF minus its first `NFourier` modes if it is a function, else its listed modes from the
            # `NFourier`-th on; (Nmu, Nphi).
            if upward and reflects_beam_beyond:
                if callable(BDRF):
                    dphi = np.abs(np.mod(phi0 - phi + pi, 2 * pi) - pi)
                    BDRF_beyond = np.broadcast_to(
                        _masked_to_nan(BDRF(mu[:, None, None], np.array([mu0])[None, :, None], dphi[None, None, :])),
                        (mu.size, 1, phi.size),
                    )[:, 0, :] - BDRF_at_mu_mu0[:, :, 0].T @ cosines
                else:
                    BDRF_beyond = BDRF_at_mu_mu0[NFourier:, :, 0].T @ np.cos(
                        np.arange(NFourier, NBDRF)[:, None] * (phi0 - phi)[None, :]
                    )
                boundary += reflected_beam * BDRF_beyond
                boundary_last_mode += reflected_beam * BDRF_at_mu_mu0[NFourier - 1, :, 0]
            # The second output is the part of the last solved mode which comes straight from the boundary (if any).
            # The callers subtract it from that mode, as the Fourier error should only measure what is lost by truncation
            return path_attenuation[:, :, None] * boundary[:, None, :], path_attenuation * boundary_last_mode[:, None]
    else:
        _boundary_beyond = None
    # --------------------------------------------------------------------------------------------------------------------------

    # Fourier modes of the intensity at the quadrature nodes
    # Refer to section 3.6 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    def _um_at_nodes(l, scaled_tau, tau_derivative_order, Nm, nodes):
        """The first `Nm` Fourier modes of the intensity at the quadrature nodes, or their `tau`-derivative
        or antiderivative.

        Arguments of _um_at_nodes
        |        Variable        |  Type / Shape  |
        | ---------------------- | -------------- |
        | `l`, `scaled_tau`      | `Ntau`         | Layer indices and delta-scaled `tau`, from `process_tau`
        | `tau_derivative_order` | scalar         |
        | `Nm`                   | scalar         |
        | `nodes`                | slice          | Which of the `NQuad` quadrature nodes

        Returns an array of shape `Nm x Nnodes x Ntau`.
        """
        # The exponentials in tau of the solution at the quadrature nodes are 
        # differentiated by multiplying each by its rate to the power of `tau_derivative_order`.
        # The exception is the antiderivative of each eigenvalue's exponential which
        # is its integral from the TOP of the layer, for numerical stability.
        if tau_derivative_order == -1:
            K_pos = K_collect[:Nm, l, :N]                                                                         # (Nm, Ntau, N)
            exponentials_neg = np.expm1(K_pos * (scaled_tau_arr_with_0[l] - scaled_tau)[None, :, None])
            exponentials_pos = -exponentials_neg * np.exp(K_pos * (scaled_tau - scaled_tau_arr_with_0[l + 1])[None, :, None])
            exponentials = np.concatenate([exponentials_pos, exponentials_neg], axis=2)
        else:
            exponentials = np.exp(K_collect[:Nm, l, :] * (scaled_tau[:, None] - scaled_tau_refs[l, :])[None, :, :])   # (Nm, Ntau, NQuad)
        um = np.einsum(
            "mtij, mtj -> mit",
            GC_collect[:Nm, l, nodes, :],
            exponentials * tau_rates[:Nm, l, :] ** tau_derivative_order,
        )
        if there_is_beam_source:
            beam_deriv = scale_tau[l] ** tau_derivative_order * _beam_tau_derivative(
                scaled_tau, l, scaled_tau_arr_with_0, scaled_slant_tau_arr_with_0, scaled_mu0_arr, tau_derivative_order
            )
            um += np.swapaxes(B_collect[:Nm, l, nodes], 1, 2) * beam_deriv[None, None, :]
        # Contribution from particular solution for isotropic internal sources
        if there_is_iso_source:
            um[0] += scale_tau[l] ** tau_derivative_order * (
                _poly_tau_derivative(Nscoeffs, mathscr_v_coeffs[l, nodes, :], scaled_tau, tau_derivative_order).T
            )
        return um


    def _direct_beam(tau, l, scaled_tau, tau_derivative_order):
        """The intensity of the direct beam, or its `tau`-derivative or antiderivative, 1) in the atmosphere and
        2) in the delta-scaled atmosphere. Their difference is reclassified as diffuse
        (refer to section 3.8 of the Comprehensive Documentation).

        `l` and `scaled_tau` are the layer indices and delta-scaled `tau`, from `process_tau`.
        Returns two arrays of shape `Ntau`.
        """
        if not there_is_beam_source:
            return 0.0 * tau, 0.0 * tau  # NaN if `tau` is
        direct_beam = I0 * _beam_tau_derivative(
            tau, l, tau_arr_with_0, slant_tau_arr_with_0, mu0_arr, tau_derivative_order
        )
        direct_beam_scaled = I0 * scale_tau[l] ** tau_derivative_order * _beam_tau_derivative(
            scaled_tau, l, scaled_tau_arr_with_0, scaled_slant_tau_arr_with_0, scaled_mu0_arr, tau_derivative_order
        )
        return direct_beam, direct_beam_scaled
    # --------------------------------------------------------------------------------------------------------------------------

    # ==========================================================================================================================
    # Functions to return
    # ==========================================================================================================================

    # Construct the intensity function
    # Refer to section 3.6 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    # Split out of `u` so that `_NT_corrections` gets the last Fourier mode for its Fourier error
    def _u_with_last_mode(tau, phi, tau_derivative_order):
        """Computes `u`, and what its Fourier error requires, at the 1-D arrays `tau` and `phi`.

        Returns the intensity (`NQuad x Ntau x Nphi`), its last Fourier mode (`NQuad x Ntau`)
        without what enters from the boundaries, and the cosine of that mode at `phi` (`Nphi`).
        """
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        um = _um_at_nodes(l, scaled_tau, tau_derivative_order, NFourier, slice(None))
        cosines = np.cos(np.arange(NFourier)[:, None] * (phi0 - phi)[None, :])
        u = (um.reshape(NFourier, -1).T @ cosines).reshape(NQuad, tau.size, phi.size)
        um_last = um[-1]
        if _boundary_beyond is not None:
            beyond, entering_last = _boundary_beyond(
                mu_arr_pos, b_pos_at_nodes, BDRF_at_mu0, l, scaled_tau, phi, cosines, tau_derivative_order
            )
            u[:N] += beyond
            um_last[:N] -= entering_last
            beyond, entering_last = _boundary_beyond(
                -mu_arr_pos, b_neg_at_nodes, None, l, scaled_tau, phi, cosines, tau_derivative_order
            )
            u[N:] += beyond
            um_last[N:] -= entering_last
        return u, um_last, cosines[-1]

    def u(tau, phi, tau_derivative_order=0, return_Fourier_error=False):
        """
        Intensity function with arguments `(tau, phi)` of types `(array or float, array or float)`.
        Returns an ndarray with axes corresponding to variation with `mu, tau, phi` respectively.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        Pass `return_Fourier_error = True` (defaults to `False`) to also return the
        Cauchy / Fourier convergence evaluation (type: float) for the last Fourier term
        (NaN if `NFourier = 1` is passed, 0 if it is skipped), i.e. to return the tuple `(intensity, error)`.
        """
        u, um_last, cos_last = _u_with_last_mode(
            np.array(_masked_to_nan(tau), ndmin=1), np.array(_masked_to_nan(phi), ndmin=1), tau_derivative_order
        )
        shape = (NQuad, *np.shape(tau), *np.shape(phi))
        if return_Fourier_error:
            return u.reshape(shape), _Fourier_error(um_last, cos_last, u, known_Fourier_error)
        else:
            return u.reshape(shape)
    u._with_last_mode = _u_with_last_mode  # Attached for `_NT_corrections`
    # --------------------------------------------------------------------------------------------------------------------------

    # Construct u0
    # --------------------------------------------------------------------------------------------------------------------------
    def u0(tau, tau_derivative_order=0):
        """
        Zeroth Fourier mode of the intensity, without NT corrections, with argument `tau` (type: array or float).
        Returns an ndarray with axes corresponding to variation with `mu` and `tau` respectively.
        This function is useful for calculating actinic fluxes and other quantities of interest,
        but reclassification of delta-scaled flux and other corrections must be done manually
        (for actinic flux `generate_diff_act_flux_funcs` will automatically perform the reclassification).
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        u0 = _um_at_nodes(
            *process_tau(np.array(_masked_to_nan(tau), ndmin=1), tau_derivative_order), tau_derivative_order, 1, slice(None)
        )[0]
        return u0.reshape(NQuad, *np.shape(tau))


    def _act_dscale_reclassification(tau, tau_derivative_order):
        """Reclassification of delta-scaled actinic flux at `tau`; it complements `u0` in
        `subroutines.generate_diff_act_flux_funcs`. Attached to `u0` as an attribute of the same name.
        """
        tau = np.array(_masked_to_nan(tau), ndmin=1)
        direct_beam, direct_beam_scaled = _direct_beam(tau, *process_tau(tau, tau_derivative_order), tau_derivative_order)
        return direct_beam_scaled - direct_beam
    # --------------------------------------------------------------------------------------------------------------------------

    # Construct the flux functions
    # Refer to section 3.8 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    def flux_up(tau, tau_derivative_order=0):
        """
        (Energetic) Flux function with argument `tau` (type: array or float) for positive (upward) `mu` values.
        Returns the diffuse flux magnitudes (same type and size as `tau`).
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        u0_pos = _um_at_nodes(
            *process_tau(np.array(_masked_to_nan(tau), ndmin=1), tau_derivative_order), tau_derivative_order, 1, slice(0, N)
        )[0]
        flux = 2 * pi * mu_arr_pos_times_W @ u0_pos

        return flux.reshape(np.shape(tau))[()]


    def flux_down(tau, tau_derivative_order=0):
        """
        (Energetic) Flux function with argument `tau` (type: array or float) for negative (downward) `mu` values.
        Returns a tuple of the diffuse and direct flux magnitudes respectively where each entry is of the
        same type and size as `tau`.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        shape = np.shape(tau)
        tau = np.array(_masked_to_nan(tau), ndmin=1)
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        u0_neg = _um_at_nodes(l, scaled_tau, tau_derivative_order, 1, slice(N, None))[0]
        direct_beam, direct_beam_scaled = _direct_beam(tau, l, scaled_tau, tau_derivative_order)
        diffuse_flux = 2 * pi * mu_arr_pos_times_W @ u0_neg + mu0 * direct_beam_scaled - mu0 * direct_beam

        return (
            diffuse_flux.reshape(shape)[()],
            (mu0 * direct_beam).reshape(shape)[()],
        )
    # --------------------------------------------------------------------------------------------------------------------------

    # Intensities at arbitrary polar angles by the integration of the source function
    # Refer to section 3.6.1 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    u0._act_dscale_reclassification = _act_dscale_reclassification  # Attach the function
    u0.tau_arr = tau_arr  # Before `u0` is replaced below: `generate_diff_act_flux_funcs` reads it from `u0._at_quad_nodes`
    if interpolate_mu:
        u0_at_nodes = u0
        l_bottom, scaled_tau_bottom = process_tau(tau_arr[-1:], 0)
        um_bottom_neg = _um_at_nodes(l_bottom, scaled_tau_bottom, 0, NFourier, slice(N, None))[:, :, 0]
        u0, u = _build_IotS(
            process_tau,
            _boundary_beyond,
            um_bottom_neg,
            asso_leg_table, omega_times_Leg_collect,
            G_collect, K_collect, B_collect, C_collect, mathscr_v_coeffs,
            scaled_tau_arr_with_0, scaled_tau_refs, scale_tau,
            mu_arr_pos, W, mu_arr_pos_times_W,
            N, NQuad, NLeg, Nscoeffs,
            NFourier, NLayers, NBDRF,
            known_Fourier_error,
            BDRF, Nphi_BDRF,
            mu0, I0_div_4pi, phi0,
            there_is_beam_source,
            scaled_mu0_arr, beam_arr_with_0,
            reflected_beam,
            b_pos, b_neg,
            Nphi_bpos, Nphi_bneg,
            scaled_s_poly_coeffs,
            there_is_iso_source,
        )
        # `subroutines.generate_diff_act_flux_funcs` integrates the zeroth Fourier mode at the quadrature nodes
        u0._at_quad_nodes = u0_at_nodes  # Attach the function
        # Hereafter `_um_at_nodes` serves only the fluxes and `u0_at_nodes`, i.e. the zeroth Fourier mode, so free the rest.
        GC_collect = GC_collect[:1].copy()
    # --------------------------------------------------------------------------------------------------------------------------

    # Attach other useful attributes
    flux_up.tau_arr = flux_down.tau_arr = u0.tau_arr = u.tau_arr = tau_arr
    u0.mu_arr = u.mu_arr = np.concatenate([mu_arr_pos, -mu_arr_pos])
    u._known_Fourier_error = known_Fourier_error  # For `_NT_corrections`

    if only_flux:
        return flux_up, flux_down, u0
    else:
        return flux_up, flux_down, u0, u
