from PythonicDISORT.subroutines import (
    _mathscr_v_coeffs,
    _poly_tau_derivative,
    _Fourier_error,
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
    NFourier, NLayers, NBDRF,           # Number of 1) intensity Fourier modes; 2) layers; 3) BDRF Fourier modes
    is_atmos_multilayered,              # Is the atmosphere multilayered?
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
    """Assembles the solution functions: intensity `u`, its zeroth Fourier mode `u0`, upward flux `flux_up`,
    downward flux `flux_down` from the previously solved eigenpairs and coefficients from the boundary conditions.
    Returns `flux_up`, `flux_down`, `u0` and, unless `only_flux=True`, `u`.
    If `interpolate_mu`, the intensity functions are those of `_build_IotS`, which take `mu` as their first argument.
    This function is wrapped by the `pydisort` function. It should be called through `pydisort` and never directly.
    It has many seemingly redundant arguments, which are described below, to maximize precomputation in `pydisort`.
    These arguments are passed on to the `_solve_for_gen_and_part_sols`, `_mathscr_v_coeffs`, `_solve_for_coeffs`
    and `_build_IotS` functions which this function wraps.
    See the Jupyter Notebook, especially section 3, for documentation, explanation and derivation.

    Every solution function is a sum of exponentials in `tau` and, if there are isotropic internal sources,
    a polynomial in `tau`. Its `tau`-derivative of order `tau_derivative_order` (an antiderivative if -1) therefore
    multiplies each exponential by its rate to the power of that order and differentiates the polynomial.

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
    | `is_atmos_multilayered`        | boolean                                      |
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
    |      Variable      |             Type / Shape               |
    | ------------------ | -------------------------------------- |
    | `G_collect`        | `NFourier x NLayers x NQuad x NQuad`   |
    | `K_collect`        | `NFourier x NLayers x NQuad`           |
    | `B_collect`        | `NFourier x NLayers x NQuad` or `None` |
    | `mathscr_v_coeffs` | `NLayers x NQuad x Nscoeffs` or `None` |
    | `BDRF_at_nodes`    | `min(NFourier, NBDRF) x NQuad/2 x NQuad/2` |
    | `BDRF_at_mu0`      | `NBDRF x NQuad/2 x 1` or `None`        |
    | `reflected_beam`   | scalar or `None`                       | The direct beam which the BDRF reflects, without the BDRF
    | `b_pos_at_nodes`   | `NFourier x NQuad/2`                   | Fourier modes of `b_pos` at the upward quadrature nodes
    | `b_neg_at_nodes`   | `NFourier x NQuad/2`                   | Same of `b_neg` at the downward quadrature nodes
    | `C_collect`        | `NFourier x NLayers x NQuad`           |
    | `GC_collect`       | `NFourier x NLayers x NQuad x NQuad`   |
    | `tau_rates`        | `NFourier x NLayers x NQuad`           | Rate of each exponential with respect to `tau`
    | `scaled_tau_refs`  | `NLayers x NQuad`                      | Delta-scaled optical depth at which each exponential equals 1
    """
    ################################## Assemble uncorrected intensity and flux functions #######################################

    # Compute all the necessary quantities
    # --------------------------------------------------------------------------------------------------------------------------
    G_collect, K_collect, B_collect, G_inv_collect_0, asso_leg_table, omega_times_Leg = _solve_for_gen_and_part_sols(
        NFourier,
        scaled_omega_arr,
        mu_arr_pos,
        M_inv, W,
        N, NQuad, NLeg,
        NLayers,
        weighted_scaled_Leg_coeffs,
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
            G_inv_collect_0 @ np.concatenate([M_inv, -M_inv]),
        )
    else:
        mathscr_v_coeffs = None

    # The BDRF Fourier modes at the quadrature nodes and, for the direct beam, at `mu0`; all `NBDRF` of the latter, as
    # `_boundary_beyond` reflects the direct beam by those beyond `NFourier`. The direct beam which the BDRF reflects
    # is `mathscr_X_pos` without the BDRF, times the transmittance of the beam
    BDRF_at_nodes = compute_BDRF_Fourier_modes(BDRF, mu_arr_pos, mu_arr_pos, min(NFourier, NBDRF), Nphi_BDRF)
    if there_is_beam_source:
        BDRF_at_mu0 = compute_BDRF_Fourier_modes(BDRF, mu_arr_pos, np.array([mu0]), NBDRF, Nphi_BDRF)
        reflected_beam = 4 * mu0 * I0_div_4pi * beam_arr_with_0[-1]
    else:
        BDRF_at_mu0 = reflected_beam = None
    # The Fourier modes of the BCs at the quadrature nodes, upward for `b_pos` and downward for `b_neg`
    b_pos_at_nodes = compute_BC_Fourier_modes(b_pos, mu_arr_pos, phi0, NFourier, Nphi_bpos)
    b_neg_at_nodes = compute_BC_Fourier_modes(b_neg, mu_arr_pos, phi0, NFourier, Nphi_bneg)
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
        is_atmos_multilayered,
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
    # Each exponential equals 1 at the top of its layer if its eigenvalue is negative, and at the bottom if positive,
    # so that none exceeds 1 within its layer
    scaled_tau_refs = np.concatenate(
        [np.tile(scaled_tau_arr_with_0[:-1, None], N), np.tile(scaled_tau_arr_with_0[1:, None], N)], axis=1
    )
    # --------------------------------------------------------------------------------------------------------------------------

    # The intensity which enters the atmosphere beyond the `NFourier` resolved modes: that of a BC which is a
    # function, and the direct beam singly reflected by the BDRF (refer to sections 1.6 and 3.2.1 of the
    # Comprehensive Documentation).
    # --------------------------------------------------------------------------------------------------------------------------
    reflects_beam_beyond = there_is_beam_source and (callable(BDRF) or NBDRF > NFourier)
    if reflects_beam_beyond or callable(b_pos) or callable(b_neg):

        def _boundary_beyond(mu, b_at_mu, BDRF_at_mu_mu0, l, scaled_tau, phi, cosines, tau_derivative_order):
            """`tau`-derivative of order `tau_derivative_order` of the intensity which enters the atmosphere beyond
            the `NFourier` solved modes, at the cosines `mu` (Nmu,) of one hemisphere, the optical depths
            with layer indices `l` and delta-scaled values `scaled_tau` (from `process_tau`) and the azimuthal angles
            `phi`, given the `NFourier` modes `b_at_mu` (NFourier, Nmu) of the BC at `mu`, the cosines
            (NFourier, Nphi) of the modes at `phi` and, if upward, the `NBDRF` BDRF Fourier modes `BDRF_at_mu_mu0` at
            `mu` and `mu0` (NBDRF, Nmu, 1); (Nmu, Ntau, Nphi), or 0 if there is none."""
            upward = mu[0] > 0
            b = b_pos if upward else b_neg
            if not (callable(b) or (upward and reflects_beam_beyond)):
                return 0
            # Attenuated along `mu` from the boundary in the delta-scaled atmosphere
            from_boundary = scaled_tau_arr_with_0[-1] - scaled_tau if upward else scaled_tau
            attenuation = np.exp(-from_boundary[None, :] / np.abs(mu)[:, None]) * (
                scale_tau[l][None, :] / mu[:, None]
            ) ** tau_derivative_order                                                              # (Nmu, Ntau)
            # The intensity entering at the boundary beyond the first `NFourier` modes; (Nmu, Nphi)
            boundary = np.zeros((mu.size, phi.size))
            # The BC minus its first `NFourier` modes
            if callable(b):
                boundary += b(np.abs(mu)[:, None], phi[None, :]) - b_at_mu.T @ cosines
            # The BDRF minus its first `NFourier` modes if it is a function, else its listed modes from the
            # `NFourier`-th on; (Nmu, Nphi).
            if upward and reflects_beam_beyond:
                if callable(BDRF):
                    BDRF_beyond = np.broadcast_to(
                        BDRF(mu[:, None, None], np.array([mu0])[None, :, None], (phi0 - phi)[None, None, :]),
                        (mu.size, 1, phi.size),
                    )[:, 0, :] - BDRF_at_mu_mu0[:, :, 0].T @ cosines
                else:
                    BDRF_beyond = BDRF_at_mu_mu0[NFourier:, :, 0].T @ np.cos(
                        np.arange(NFourier, NBDRF)[:, None] * (phi0 - phi)[None, :]
                    )
                boundary += reflected_beam * BDRF_beyond
            return attenuation[:, :, None] * boundary[:, None, :]
    else:
        _boundary_beyond = None
    # --------------------------------------------------------------------------------------------------------------------------

    # Fourier modes of the intensity at the quadrature nodes (refer to section 3.6 of the Comprehensive Documentation)
    # --------------------------------------------------------------------------------------------------------------------------
    def _um_at_nodes(l, scaled_tau, tau_derivative_order, Nm, nodes):
        """`tau`-derivative of order `tau_derivative_order` of the first `Nm` Fourier modes of the intensity
        at the quadrature `nodes` (a slice of quadrature directions) and the optical depths with layer indices `l`
        and delta-scaled values `scaled_tau` (from `process_tau`); (Nm, number of nodes, Ntau)."""
        exponentials = np.exp(K_collect[:Nm, l, :] * (scaled_tau[:, None] - scaled_tau_refs[l, :])[None, :, :])   # (Nm, Ntau, NQuad)
        um = np.einsum(
            "mtij, mtj -> mit",
            GC_collect[:Nm, l, nodes, :],
            exponentials * tau_rates[:Nm, l, :] ** tau_derivative_order,
        )
        if there_is_beam_source:
            beam = np.exp(
                -(scaled_slant_tau_arr_with_0[l] + (scaled_tau - scaled_tau_arr_with_0[l]) / scaled_mu0_arr[l])
            ) * (-scale_tau[l] / scaled_mu0_arr[l]) ** tau_derivative_order
            um += np.swapaxes(B_collect[:Nm, l, nodes], 1, 2) * beam[None, None, :]
        # Contribution from particular solution for isotropic internal sources
        if there_is_iso_source:
            um[0] += scale_tau[l] ** tau_derivative_order * (
                _poly_tau_derivative(Nscoeffs, mathscr_v_coeffs[l, nodes, :], scaled_tau, tau_derivative_order).T
            )
        return um

    def _direct_beam(tau, l, scaled_tau, tau_derivative_order):
        """`tau`-derivative of order `tau_derivative_order` of the intensity of the direct beam at `tau` and of
        the same in the delta-scaled atmosphere, given the layer indices `l` and delta-scaled `scaled_tau` of `tau`
        (from `process_tau`); each (Ntau,). Their difference is the delta-scaled
        direct beam which is reclassified as diffuse (refer to section 3.8 of the Comprehensive Documentation)."""
        if not there_is_beam_source:
            return np.zeros(tau.size), np.zeros(tau.size)
        direct_beam = I0 * (-1 / mu0_arr[l]) ** tau_derivative_order * np.exp(
            -(slant_tau_arr_with_0[l] + (tau - tau_arr_with_0[l]) / mu0_arr[l])
        )
        direct_beam_scaled = I0 * (-scale_tau[l] / scaled_mu0_arr[l]) ** tau_derivative_order * np.exp(
            -(scaled_slant_tau_arr_with_0[l] + (scaled_tau - scaled_tau_arr_with_0[l]) / scaled_mu0_arr[l])
        )
        return direct_beam, direct_beam_scaled
    # --------------------------------------------------------------------------------------------------------------------------


#################################################### FUNCTIONS TO RETURN ########################################################
#################################################################################################################################


    # Construct the intensity function (refer to section 3.6 of the Comprehensive Documentation)
    # --------------------------------------------------------------------------------------------------------------------------
    # Split out of `u` so that `_NT_corrections` gets the last Fourier mode for its Fourier error
    def _u_with_last_mode(tau, phi, tau_derivative_order):
        """`u` at the 1-D arrays `tau` and `phi`, unsqueezed (NQuad, Ntau, Nphi), with its last Fourier mode
        (NQuad, Ntau) and that mode's cosines at `phi` (Nphi,)."""
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        um = _um_at_nodes(l, scaled_tau, tau_derivative_order, NFourier, slice(None))
        cosines = np.cos(np.arange(NFourier)[:, None] * (phi0 - phi)[None, :])
        u = (um.reshape(NFourier, -1).T @ cosines).reshape(NQuad, tau.size, phi.size)
        if _boundary_beyond is not None:
            u[:N] += _boundary_beyond(
                mu_arr_pos, b_pos_at_nodes, BDRF_at_mu0, l, scaled_tau, phi, cosines, tau_derivative_order
            )
            u[N:] += _boundary_beyond(-mu_arr_pos, b_neg_at_nodes, None, l, scaled_tau, phi, cosines, tau_derivative_order)
        return u, um[-1], cosines[-1]

    def u(tau, phi, tau_derivative_order=0, return_Fourier_error=False):
        """
        Intensity function with arguments `(tau, phi)` of types `(array or float, array or float)`.
        Returns an ndarray with axes corresponding to variation with `mu, tau, phi` respectively.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        Pass `return_Fourier_error = True` (defaults to `False`) to also return the
        Cauchy / Fourier convergence evaluation (type: float) for the last Fourier term,
        i.e. to return the tuple `(intensity, error)`.
        """
        u, um_last, cos_last = _u_with_last_mode(np.atleast_1d(tau), np.atleast_1d(phi), tau_derivative_order)
        if return_Fourier_error:
            return np.squeeze(u), _Fourier_error(um_last, cos_last, u)
        else:
            return np.squeeze(u)
    u._with_last_mode = _u_with_last_mode  # Attached for `_NT_corrections`
    # --------------------------------------------------------------------------------------------------------------------------

    # Construct u0
    # --------------------------------------------------------------------------------------------------------------------------
    def u0(tau, tau_derivative_order=0):
        """
        Zeroth Fourier mode of the intensity with argument `tau` (type: array or float).
        Returns an ndarray with axes corresponding to variation with `mu` and `tau` respectively.
        This function is useful for calculating actinic fluxes and other quantities of interest,
        but reclassification of delta-scaled flux and other corrections must be done manually
        (for actinic flux `generate_diff_act_flux_funcs` will automatically perform the reclassification).
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        return np.squeeze(
            _um_at_nodes(*process_tau(np.atleast_1d(tau), tau_derivative_order), tau_derivative_order, 1, slice(None))[0]
        )


    def _act_dscale_reclassification(tau, tau_derivative_order):
        """Reclassification of delta-scaled actinic flux at `tau`; it complements `u0` in
        `subroutines.generate_diff_act_flux_funcs`. Attached to `u0` as an attribute of the same name.
        """
        tau = np.atleast_1d(tau)
        direct_beam, direct_beam_scaled = _direct_beam(tau, *process_tau(tau, tau_derivative_order), tau_derivative_order)
        return direct_beam_scaled - direct_beam
    # --------------------------------------------------------------------------------------------------------------------------

    # Construct the flux functions (refer to section 3.8 of the Comprehensive Documentation)
    # --------------------------------------------------------------------------------------------------------------------------
    def flux_up(tau, tau_derivative_order=0):
        """
        (Energetic) Flux function with argument `tau` (type: array or float) for positive (upward) `mu` values.
        Returns the diffuse flux magnitudes (same type and size as `tau`).
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        u0_pos = _um_at_nodes(
            *process_tau(np.atleast_1d(tau), tau_derivative_order), tau_derivative_order, 1, slice(0, N)
        )[0]
        flux = 2 * pi * mu_arr_pos_times_W @ u0_pos

        return np.squeeze(flux)[()]


    def flux_down(tau, tau_derivative_order=0):
        """
        (Energetic) Flux function with argument `tau` (type: array or float) for negative (downward) `mu` values.
        Returns a tuple of the diffuse and direct flux magnitudes respectively where each entry is of the
        same type and size as `tau`.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        tau = np.atleast_1d(tau)
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        u0_neg = _um_at_nodes(l, scaled_tau, tau_derivative_order, 1, slice(N, None))[0]
        direct_beam, direct_beam_scaled = _direct_beam(tau, l, scaled_tau, tau_derivative_order)
        diffuse_flux = 2 * pi * mu_arr_pos_times_W @ u0_neg + mu0 * direct_beam_scaled - mu0 * direct_beam

        return (
            np.squeeze(diffuse_flux)[()],
            np.squeeze(mu0 * direct_beam)[()],
        )
    # --------------------------------------------------------------------------------------------------------------------------

    # Intensities at arbitrary polar angles by the integration of the source function (refer to section 3.6.1)
    # --------------------------------------------------------------------------------------------------------------------------
    u0._act_dscale_reclassification = _act_dscale_reclassification  # Attach the function
    u0.tau_arr = tau_arr  # Before `u0` is replaced below: `generate_diff_act_flux_funcs` reads it from `u0._at_quad_nodes`
    if interpolate_mu:
        u0_at_nodes = u0
        u0, u = _build_IotS(
            process_tau,
            _boundary_beyond,
            _um_at_nodes(*process_tau(tau_arr[-1:], 0), 0, NFourier, slice(N, None))[:, :, 0],
            asso_leg_table, omega_times_Leg,
            G_collect, K_collect, B_collect, C_collect, mathscr_v_coeffs,
            scaled_tau_arr_with_0, scaled_tau_refs, scale_tau,
            mu_arr_pos, W, mu_arr_pos_times_W,
            N, NQuad, NLeg, Nscoeffs,
            NFourier, NLayers, NBDRF,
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

    if only_flux:
        return flux_up, flux_down, u0
    else:
        return flux_up, flux_down, u0, u
