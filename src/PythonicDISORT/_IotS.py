from PythonicDISORT.subroutines import (
    _asso_leg_table,
    _poly_tau_derivative,
    _Fourier_error,
    _masked_to_nan,
    _snap_mu,
    compute_BC_Fourier_modes,
    compute_BDRF_Fourier_modes,
)

import numpy as np
import scipy as sc


def _build_IotS(
    process_tau,                        # Checks `tau` and `tau_derivative_order`; gives the layer index and delta-scaled `tau`
    boundary_beyond,                    # Function for the intensity which enters beyond and in the last of the `NFourier` modes, or None
    um_bottom_neg,                      # Fourier modes of the downward intensity at the bottom boundary and quadrature nodes
    asso_leg_table,                     # Normalized associated Legendre table at `mu_arr_pos` (and `-mu0`) from the solver
    omega_times_Leg_collect,            # Scattering kernel coefficients from the solver, zero for its no-scattering shortcut
    G_collect,                          # Eigenvector matrices
    K_collect,                          # Eigenvalues
    B_collect,                          # Coefficient vectors of the direct beam particular solutions
    C_collect,                          # Coefficients of the eigenvectors
    mathscr_v_coeffs,                   # Polynomial coefficients of the particular solution for isotropic internal sources
    scaled_tau_arr_with_0,              # Delta-scaled lower boundary of layers with 0 inserted in front
    scaled_tau_refs,                    # Delta-scaled optical depth at which each exponential of the eigenvectors equals 1
    scale_tau,                          # Delta-scale factor for tau
    mu_arr_pos, W,                      # Upper hemisphere quadrature nodes and weights
    mu_arr_pos_times_W,                 # Their product
    N, NQuad, NLeg, Nscoeffs,           # Number of 1) upper 2) both hemispheres quadrature nodes; 3) phase function 4) isotropic source coefficients
    NFourier, NLayers, NBDRF,           # Number of 1) intensity Fourier modes solved; 2) layers; 3) BDRF Fourier modes
    known_Fourier_error,                # The Fourier error if it is known in advance, or None
    BDRF,                               # BDRF Fourier modes (list) or BDRF (function)
    Nphi_BDRF,                          # Number of quadrature nodes for the Fourier modes of a BDRF function
    mu0, I0_div_4pi, phi0,              # Direct beam parameters
    there_is_beam_source,               # Is there a beam source?
    scaled_mu0_arr,                     # Cosine of the direct beam in each delta-scaled layer
    beam_arr_with_0,                    # Transmittance of the direct beam at each delta-scaled layer boundary
    reflected_beam,                     # The direct beam which the BDRF reflects, without the BDRF
    b_pos, b_neg,                       # Dirichlet BCs (floats or functions)
    Nphi_bpos, Nphi_bneg,               # Number of quadrature nodes for the Fourier modes of each BC function
    scaled_s_poly_coeffs,               # Delta-scaled polynomial coefficients of isotropic source
    there_is_iso_source,                # Is there an isotropic source?
):
    """Builds the intensity functions `u0` (the 0th Fourier mode) and `u` (all Fourier modes) at arbitrary polar angles
    via the integration of the source function (IotS) of Stamnes (1982),
    following the subroutines `TERPEV`, `TERPSO` and `USRINT` of Stamnes' DISORT.
    `pydisort` returns these functions if `interpolate_mu=True`, with the NT corrections added to `u` if they apply.
    Refer to section 3.6.1 of the Comprehensive Documentation.

    The quadrature solution gives the source function at every `mu`, so the RTE for each Fourier mode and `mu`
    is a linear first-order ODE in tau, which `_hemisphere_modes` solves with the integrating factor exp(-tau / mu).
    The solution is the initial value, i.e. the intensity which enters at the boundary (`_boundary_modes`), times the
    integrating factor, plus the integral of the source function times the integrating factor along the path from there
    to tau (`_segment_integrals`). The integrals are over the optical length, which absorbs the 1 / mu of the ODE.
    The integrating factor is always normalized to 1 at the end of the stretch of path in question
    so that its value at the start (the `integrating_factor_*` variables) is the attenuation along that stretch.

    Notable internal variables of _build_IotS
    |              Variable             |               Type / Shape               |
    | --------------------------------- | ---------------------------------------- |
    | `K_with_beam`                     | `NFourier x NLayers x Nexp`              | Rate of each exponential term: the eigenvalues, then that of the direct beam
    | `scaled_tau_refs_with_beam`       | `NLayers x Nexp`                         | Delta-scaled optical depth at which each exponential term equals 1
    | `C_with_beam`                     | `NFourier x NLayers x Nexp`              | Amplitude of each exponential term: `C_collect`, then 1 for the direct beam
    | `C_exp_at_boundaries`             | `NFourier x NLayers x 2 x Nexp`          | Each exponential term, times its amplitude, at the top and bottom of its layer
    | `moments_even`                    | `NFourier x NLayers x NLeg/2 x NQuad/2`  | Legendre moments of even offset (degree minus mode) of the eigenvectors
    | `moments_odd`                     | `NFourier x NLayers x NLeg/2 x NQuad/2`  | Same but of odd offset
    | `beam_moments`                    | `NFourier x NLayers x NLeg`              | Legendre moments of the direct beam term
    | `poly_moments`                    | `NLayers x NLeg x Nscoeffs`              | Legendre moments of the polynomial terms (mode 0)
    | `exp_coeffs`                      | `Nm_src x Nentered x Nmu x Nexp`         | Coefficient, without its amplitude, of each exponential term of the source function; see h_i(mu) and c(mu) in section 3.6.1
    | `q_coeffs`                        | `Nentered x Nmu x Nscoeffs`              | Coefficients of the polynomial terms of the source function (mode 0); see q(tau, mu) in section 3.6.1
    | `integrating_factor_across_layer` | `Ncrossed x Nmu`                         | Integrating factor at the start of each crossed layer, normalized to 1 at its end
    | `integrating_factor_to_tau`       | `Ntau x Nmu`                             | Integrating factor where the path enters the layer of each `tau`, normalized to 1 at `tau`
    | `integrals_across_layer`          | `Nm_src x Ncrossed x Nmu`                | Integral of the source function times the integrating factor over each crossed layer
    | `um_entering`                     | `Nm x Ntau x Nmu`                        | Fourier modes of the intensity where the path enters the layer of each `tau`

    where
    `Nexp` is the number of exponential terms: `NQuad`, plus 1 if there is a beam source;
    `Nm` is the number of Fourier modes to evaluate: 1 for `u0` and `NFourier` for `u`;
    `Nm_src` is the number of the `Nm` modes whose source function does not vanish at the given `mu`;
    `Nentered` is the number of layers which the paths enter and `Ncrossed` of those which
    some path crosses from one boundary to the other.
    """
    Nexp = NQuad + there_is_beam_source
    # The exponentials of the eigenvectors (`_assemble_intensity_and_fluxes` explains `scaled_tau_refs`) and that of the
    # direct beam, which is also measured from the boundary of its layer where it is largest. This is the top unless
    # `scaled_mu0_arr` is negative, which the pseudo-spherical correction can cause in a thin layer below a thick one.
    K_with_beam, C_with_beam, scaled_tau_refs_with_beam = K_collect, C_collect, scaled_tau_refs
    if there_is_beam_source:
        K_with_beam = np.concatenate(
            [K_with_beam, np.broadcast_to(-1 / scaled_mu0_arr[None, :, None], (NFourier, NLayers, 1))], axis=2
        )
        C_with_beam = np.concatenate([C_with_beam, np.ones((NFourier, NLayers, 1))], axis=2)
        beam_ref_boundaries = np.arange(NLayers) + (scaled_mu0_arr < 0)                 # (NLayers,)
        scaled_tau_refs_with_beam = np.concatenate(
            [scaled_tau_refs_with_beam, scaled_tau_arr_with_0[beam_ref_boundaries, None]], axis=1
        )

    # Delta-scaled optical depth at the top and at the bottom of each layer; (NLayers, 2).
    scaled_tau_at_boundaries = np.stack([scaled_tau_arr_with_0[:-1], scaled_tau_arr_with_0[1:]], axis=1)
    # Each exponential term, times its amplitude, at the top and at the bottom of its layer; (NFourier, NLayers, 2, Nexp)
    C_exp_at_boundaries = C_with_beam[:, :, None, :] * np.exp(
        K_with_beam[:, :, None, :] * (
            scaled_tau_at_boundaries[:, :, None] - scaled_tau_refs_with_beam[:, None, :]
        )
    )

    # Legendre moments of the terms of the quadrature solution
    # --------------------------------------------------------------------------------------------------------------------------
    # They are independent of the evaluation points.
    # Their product with the associated Legendre functions at `mu` gives the coefficients of the terms
    # of the source function at `mu`. Row r of the moments of Fourier mode m has degree m + r, and
    # the rows beyond degree NLeg - 1 vanish because the associated Legendre table does.

    # The associated Legendre functions at the downward quadrature nodes are those at the upward nodes,
    # negated for the odd rows. `D_temp_W` is the transpose of `D_temp` of section 3.3.2, times `W`.
    asso_leg = asso_leg_table[:, None, :, :]                                            # (NFourier, 1, NLeg, N or N + 1)
    D_temp_W = omega_times_Leg_collect[:, :, :, None] * (asso_leg[:, :, :, :N] * W)     # (NFourier, NLayers, NLeg, N)
    D_temp_W_even, D_temp_W_odd = D_temp_W[:, :, 0::2, :], D_temp_W[:, :, 1::2, :]

    # Only for the positive eigenvalues: by the symmetry of `G` (section 3.4) the negative eigenvalues have
    # the same even moments and the negated odd moments, which `exp_coeffs` uses.
    G_pp, G_np = G_collect[:, :, :N, :N], G_collect[:, :, N:, :N]
    moments_even = D_temp_W_even @ (G_pp + G_np)
    moments_odd = D_temp_W_odd @ (G_pp - G_np)

    # The direct beam and the isotropic source are themselves terms of the source function
    if there_is_beam_source:
        B_pos, B_neg = B_collect[:, :, :N, None], B_collect[:, :, N:, None]
        beam_moments = (
            2 * I0_div_4pi * (2 - (np.arange(NFourier) == 0))[:, None, None]
            * omega_times_Leg_collect * asso_leg[:, :, :, N]
        )
        beam_moments[:, :, 0::2] += (D_temp_W_even @ (B_pos + B_neg))[:, :, :, 0]
        beam_moments[:, :, 1::2] += (D_temp_W_odd @ (B_pos - B_neg))[:, :, :, 0]
        beam_moments *= beam_arr_with_0[beam_ref_boundaries, None]
    if there_is_iso_source:
        mathscr_v_pos, mathscr_v_neg = mathscr_v_coeffs[:, :N, :], mathscr_v_coeffs[:, N:, :]
        poly_moments = np.empty((NLayers, NLeg, Nscoeffs))
        poly_moments[:, 0::2, :] = D_temp_W_even[0] @ (mathscr_v_pos + mathscr_v_neg)
        poly_moments[:, 1::2, :] = D_temp_W_odd[0] @ (mathscr_v_pos - mathscr_v_neg)
        poly_moments[:, 0, :] += scaled_s_poly_coeffs
    # --------------------------------------------------------------------------------------------------------------------------

    # Intensity at the boundary where the paths start
    # --------------------------------------------------------------------------------------------------------------------------
    # This is the initial value of the ODE in tau along each `mu`. 

    # The cosines of the incident directions at which the BDRF reflects into `mu`: the quadrature nodes and,
    # for the direct beam, `mu0`.
    neg_mup = np.append(mu_arr_pos, mu0) if there_is_beam_source else mu_arr_pos

    def _boundary_modes(upward, Nm, b_at_mu, BDRF_at_mu):
        """The first `Nm` Fourier modes of the intensity which enters the atmosphere along each `mu` of one hemisphere:
        the BC plus, at the bottom boundary, the BDRF's reflection of the downward intensity and of the direct beam.

        Arguments of _boundary_modes
        |   Variable   |             Type / Shape              |
        | ------------ | ------------------------------------- |
        | `upward`     | boolean                               | Is `mu` upward?
        | `Nm`         | scalar                                |
        | `b_at_mu`    | `Nm x Nmu`                            | Fourier modes of the BC at `mu`
        | `BDRF_at_mu` | `Nm_BDRF x Nmu x Nincident` or `None` | BDRF Fourier modes at `mu` and `neg_mup`; `None` if downward

        Returns an array of shape `Nm x Nmu`.
        """
        modes = b_at_mu.copy()
        if upward:
            for m in range(min(Nm, NBDRF)):
                modes[m] += (1 + (m == 0)) * (BDRF_at_mu[m, :, :N] * mu_arr_pos_times_W[None, :]) @ um_bottom_neg[m]
                if there_is_beam_source:
                    modes[m] += reflected_beam * BDRF_at_mu[m, :, N]
        return modes
    # --------------------------------------------------------------------------------------------------------------------------

    # Fourier modes of the intensity at (`mu`, `tau`)
    # --------------------------------------------------------------------------------------------------------------------------
    # The ODE in tau along each `mu` is solved with the integrating factor exp(-tau / mu).

    def _source_function_coeffs(mu, Nm_src, entered_layers):
        """Coefficients at each `mu` of the terms of the source function in each layer which the paths enter;
        see h_i(mu), c(mu) and q(tau, mu) in section 3.6.1.

        Arguments of _source_function_coeffs
        |     Variable     | Type / Shape |
        | ---------------- | ------------ |
        | `mu`             | `Nmu`        |
        | `Nm_src`         | scalar       |
        | `entered_layers` | slice        |

        Outputs of _source_function_coeffs
        |   Variable   |             Type / Shape              |
        | ------------ | ------------------------------------- |
        | `exp_coeffs` | `Nm_src x Nentered x Nmu x Nexp`      | Of the exponential terms, without their amplitudes
        | `q_coeffs`   | `Nentered x Nmu x Nscoeffs` or `None` | Of the polynomial (mode 0); `None` if there is no isotropic source
        """
        asso_leg_at_mu = _asso_leg_table(mu, Nm_src, NLeg)                                 # (Nm_src, NLeg, Nmu)
        asso_leg_even = np.ascontiguousarray(asso_leg_at_mu[:, 0::2].transpose(0, 2, 1))   # (Nm_src, Nmu, NLeg/2)
        asso_leg_odd = np.ascontiguousarray(asso_leg_at_mu[:, 1::2].transpose(0, 2, 1))

        even = asso_leg_even[:, None, :, :] @ moments_even[:Nm_src, entered_layers, :, :]  # (Nm_src, Nentered, Nmu, N)
        odd = asso_leg_odd[:, None, :, :] @ moments_odd[:Nm_src, entered_layers, :, :]
        exp_coeffs = np.empty((*even.shape[:3], Nexp))
        exp_coeffs[:, :, :, :N] = even + odd
        exp_coeffs[:, :, :, N:NQuad] = even - odd
        if there_is_beam_source:
            exp_coeffs[:, :, :, NQuad] = beam_moments[:Nm_src, entered_layers, :] @ asso_leg_at_mu

        q_coeffs = asso_leg_at_mu[0].T @ poly_moments[entered_layers] if there_is_iso_source else None
        return exp_coeffs, q_coeffs


    def _hemisphere_modes(mu, l, scaled_tau, tau_derivative_order, Nm, b_at_mu, BDRF_at_mu):
        """The first `Nm` Fourier modes of the intensity at each `mu` of one hemisphere, or their `tau`-derivative
        or antiderivative, by solving the RTE with the integrating factor exp(-tau / mu).

        Arguments of _hemisphere_modes
        |        Variable         |  Type / Shape  |
        | ----------------------- | -------------- |
        | `mu`                    | `Nmu`          | Either all upward or all downward
        | `l`, `scaled_tau`       | `Ntau`         | Layer indices and delta-scaled `tau`, from `process_tau`
        | `tau_derivative_order`  | scalar         |
        | `Nm`                    | scalar         |
        | `b_at_mu`, `BDRF_at_mu` |                | See `_boundary_modes`

        Returns an array of shape `Nm x Nmu x Ntau`.
        """
        upward = mu[0] > 0
        abs_mu = np.abs(mu)
        # The Fourier modes >= 1 of the source function vanish at mu = +-1
        Nm_src = Nm if np.any(abs_mu < 1) else 1

        # ---------------- Layers on the paths ----------------
        # A path along `mu` to `tau` starts at the bottom of the atmosphere if upward, else at the top. It crosses every layer
        # on the way and then enters the layer of `tau`. `entered_layers` are those which at least one path enters and
        # `crossed_layers` those which at least one path crosses, i.e. all of them except the farthest from the start.
        # `start_offset` and `end_offset` are the boundaries where paths enter and exit a layer: 0 is its top and 1 its bottom.
        if upward:
            farthest_layer = np.min(l, initial=NLayers - 1)  # `initial` is for an empty `tau`
            entered_layers, crossed_layers = slice(farthest_layer, NLayers), slice(farthest_layer + 1, NLayers)
            crossed_among_entered = slice(1, None)
            is_crossed = l[:, None] < np.arange(NLayers)[None, crossed_layers]          # (Ntau, Ncrossed)
            scaled_tau_boundary = scaled_tau_arr_with_0[-1]
            start_offset, end_offset = 1, 0
        else:
            farthest_layer = np.max(l, initial=0)
            entered_layers, crossed_layers = slice(0, farthest_layer + 1), slice(0, farthest_layer)
            crossed_among_entered = slice(0, -1)
            is_crossed = l[:, None] > np.arange(NLayers)[None, crossed_layers]
            scaled_tau_boundary = 0
            start_offset, end_offset = 0, 1

        exp_coeffs, q_coeffs = _source_function_coeffs(mu, Nm_src, entered_layers)

        # ---------------- Integrals of the source function across each crossed layer ----------------
        scaled_tau_start = scaled_tau_at_boundaries[crossed_layers, start_offset]       # (Ncrossed,)
        scaled_tau_end = scaled_tau_at_boundaries[crossed_layers, end_offset]
        path_across_layer = np.abs(scaled_tau_end - scaled_tau_start)[:, None] / abs_mu[None, :]  # (Ncrossed, Nmu)
        integrating_factor_across_layer = np.exp(-path_across_layer)
        integrals_across_layer = _segment_integrals(                                    # (Nm_src, Ncrossed, Nmu)
            exp_coeffs[:, crossed_among_entered, :, :],
            K_with_beam[:Nm_src, crossed_layers, :],
            C_exp_at_boundaries[:Nm_src, crossed_layers, start_offset, :],
            C_exp_at_boundaries[:Nm_src, crossed_layers, end_offset, :],
            path_across_layer, integrating_factor_across_layer, mu,
        )
        if there_is_iso_source:
            # The integral of the polynomial is its particular solution at the end of the segment
            # minus that at the start times the integrating factor
            q_coeffs_crossed = q_coeffs[crossed_among_entered]                          # (Ncrossed, Nmu, Nscoeffs)
            integrals_across_layer[0] += (
                _poly_particular_solution(Nscoeffs, q_coeffs_crossed, mu, scaled_tau_end)
                - integrating_factor_across_layer
                * _poly_particular_solution(Nscoeffs, q_coeffs_crossed, mu, scaled_tau_start)
            )

        # ---------------- Intensity where the path enters the layer of each `tau` ----------------
        # The intensity which enters the atmosphere and the integrals across the layers which the path to that `tau` crosses,
        # each times the integrating factor over the stretch between
        scaled_tau_l_start = scaled_tau_at_boundaries[l, start_offset]                  # (Ntau,)
        integrating_factor_from_boundary = np.exp(                                      # (Ntau, Nmu)
            -np.abs(scaled_tau_l_start - scaled_tau_boundary)[:, None] / abs_mu[None, :]
        )
        integrating_factor_between_layers = is_crossed[:, :, None] * np.exp(            # (Ntau, Ncrossed, Nmu)
            -np.abs(scaled_tau_l_start[:, None] - scaled_tau_end[None, :])[:, :, None] / abs_mu[None, None, :]
        )
        um_entering = _boundary_modes(upward, Nm, b_at_mu, BDRF_at_mu)[:, None, :] * integrating_factor_from_boundary
        um_entering[:Nm_src] += np.einsum("mna, tna -> mta", integrals_across_layer, integrating_factor_between_layers)

        # ---------------- Intensity at `tau` ----------------
        path_to_tau = np.abs(scaled_tau - scaled_tau_l_start)[:, None] / abs_mu[None, :]  # (Ntau, Nmu)
        integrating_factor_to_tau = np.exp(-path_to_tau)
        exp_coeffs_l = exp_coeffs[:, l - entered_layers.start, :, :]                    # (Nm_src, Ntau, Nmu, Nexp)
        K_l, C_l = K_with_beam[:Nm_src, l, :], C_with_beam[:Nm_src, l, :]               # (Nm_src, Ntau, Nexp)
        C_exp_at_tau = C_l * np.exp(K_l * (scaled_tau[:, None] - scaled_tau_refs_with_beam[l, :]))
        um = um_entering * integrating_factor_to_tau                                    # (Nm, Ntau, Nmu)
        um[:Nm_src] += _segment_integrals(
            exp_coeffs_l, K_l, C_exp_at_boundaries[:Nm_src, l, start_offset, :], C_exp_at_tau,
            path_to_tau, integrating_factor_to_tau, mu,
        )
        if there_is_iso_source:
            q_coeffs_l = q_coeffs[l - entered_layers.start]                             # (Ntau, Nmu, Nscoeffs)
            um[0] += (
                _poly_particular_solution(Nscoeffs, q_coeffs_l, mu, scaled_tau)
                - integrating_factor_to_tau * _poly_particular_solution(Nscoeffs, q_coeffs_l, mu, scaled_tau_l_start)
            )

        if tau_derivative_order == 0:
            return um.transpose(0, 2, 1)

        # ---------------- Derivative or antiderivative ----------------
        # The RTE along `mu` gives them from the intensity and `Jm`, the source function at `tau` or its antiderivative
        Jm = np.zeros(um.shape)
        if tau_derivative_order == 1:
            Jm[:Nm_src] = np.einsum("mtak, mtk -> mta", exp_coeffs_l, C_exp_at_tau)
            if there_is_iso_source:
                Jm[0] += _poly_tau_derivative(Nscoeffs, q_coeffs_l, scaled_tau, 0)
            um = (um - Jm) / mu
        else:
            # Integrate from the top of the layer, else the integral loses accuracy for small eigenvalues
            tau_from_top = (scaled_tau - scaled_tau_arr_with_0[l])[:, None]
            # The exponentials with a negative rate equal 1 at the top of the layer, those with a positive rate at the bottom.
            C_exp_antiderivs = np.where(K_l > 0, C_exp_at_tau, C_l) * tau_from_top * sc.special.exprel(-np.abs(K_l) * tau_from_top)
            Jm[:Nm_src] = np.einsum("mtak, mtk -> mta", exp_coeffs_l, C_exp_antiderivs)
            if there_is_iso_source:
                Jm[0] += _poly_tau_derivative(Nscoeffs, q_coeffs_l, scaled_tau, -1)
            um = mu * um + Jm

        return (um * scale_tau[l][:, None] ** tau_derivative_order).transpose(0, 2, 1)


    def _um_at_mu(mu, l, scaled_tau, tau_derivative_order, Nm, Nm_BDRF):
        """The first `Nm` Fourier modes of the intensity, or their `tau`-derivative or antiderivative.
        Also returns the Fourier modes of the BCs and the BDRF at `mu`, which `boundary_beyond` reuses.

        Arguments of _um_at_mu
        |        Variable        | Shape  |
        | ---------------------- | ------ |
        | `mu`                   | `Nmu`  | From `_snap_mu`
        | `l`, `scaled_tau`      | `Ntau` | Layer indices and delta-scaled `tau`, from `process_tau`
        | `tau_derivative_order` | scalar |
        | `Nm`                   | scalar |
        | `Nm_BDRF`              | scalar | Number of BDRF Fourier modes

        Outputs of _um_at_mu
        |   Variable   |               Type / Shape                |
        | ------------ | ----------------------------------------- |
        | `um`         | `Nm x Nmu x Ntau`                         |
        | `b_at_mu`    | `Nm x Nmu`                                | Of `b_pos` where `mu` is upward and of `b_neg` elsewhere
        | `BDRF_at_mu` | `Nm_BDRF x Nmu_pos x Nincident` or `None` | At the upward `mu` and `neg_mup`; `None` if no `mu` is upward
        """
        um = np.empty((Nm, mu.size, l.size))
        b_at_mu = np.empty((Nm, mu.size))
        mask_pos = mu > 0
        BDRF_at_mu = None

        # One evaluation of the BCs and the BDRF for `_boundary_modes` and `boundary_beyond`.
        if np.any(mask_pos):
            b_at_mu[:, mask_pos] = compute_BC_Fourier_modes(b_pos, mu[mask_pos], phi0, Nm, Nphi_bpos)
            BDRF_at_mu = compute_BDRF_Fourier_modes(BDRF, mu[mask_pos], neg_mup, Nm_BDRF, Nphi_BDRF)
            um[:, mask_pos, :] = _hemisphere_modes(
                mu[mask_pos], l, scaled_tau, tau_derivative_order, Nm, b_at_mu[:, mask_pos], BDRF_at_mu
            )
        if not np.all(mask_pos):
            b_at_mu[:, ~mask_pos] = compute_BC_Fourier_modes(b_neg, -mu[~mask_pos], phi0, Nm, Nphi_bneg)
            um[:, ~mask_pos, :] = _hemisphere_modes(
                mu[~mask_pos], l, scaled_tau, tau_derivative_order, Nm, b_at_mu[:, ~mask_pos], None
            )
        return um, b_at_mu, BDRF_at_mu
    # --------------------------------------------------------------------------------------------------------------------------

    # The two intensity functions
    # --------------------------------------------------------------------------------------------------------------------------
    def u0(mu, tau, tau_derivative_order=0):
        """
        Zeroth Fourier mode of the intensity, without NT corrections, with arguments `(mu, tau)` each of type
        array or float.
        Returns an ndarray with axes corresponding to variation with `mu` and `tau` respectively.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        l, scaled_tau = process_tau(np.array(_masked_to_nan(tau), ndmin=1), tau_derivative_order)
        um, _, _ = _um_at_mu(_snap_mu(mu), l, scaled_tau, tau_derivative_order, 1, min(1, NBDRF))
        return um[0].reshape(np.shape(mu) + np.shape(tau))[()]


    # Split out of `u` so that `_NT_corrections` gets the last Fourier mode for its Fourier error
    def _u_with_last_mode(mu, tau, phi, tau_derivative_order):
        """Computes `u`, and what its Fourier error requires, at the 1-D arrays `mu` (from `_snap_mu`), `tau` and `phi`.

        Returns the intensity (`Nmu x Ntau x Nphi`), its last Fourier mode (`Nmu x Ntau`)
        without what enters from the boundaries, and the cosine of that mode at `phi` (`Nphi`).
        """
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        um, b_at_mu, BDRF_at_mu = _um_at_mu(mu, l, scaled_tau, tau_derivative_order, NFourier, NBDRF)
        cosines = np.cos(np.arange(NFourier)[:, None] * (phi0 - phi)[None, :])
        u = (um.reshape(NFourier, -1).T @ cosines).reshape(mu.size, tau.size, phi.size)

        um_last = um[-1]
        mask_pos = mu > 0
        # The Fourier modes of the BCs at `mu` and those of the BDRF at the upward `mu` and `mu0`
        if boundary_beyond is not None and np.any(mask_pos):
            beyond, entering_last = boundary_beyond(
                mu[mask_pos], b_at_mu[:, mask_pos], BDRF_at_mu[:, :, N:], l, scaled_tau, phi, cosines, tau_derivative_order
            )
            u[mask_pos] += beyond
            um_last[mask_pos] -= entering_last
        if boundary_beyond is not None and not np.all(mask_pos):
            beyond, entering_last = boundary_beyond(
                mu[~mask_pos], b_at_mu[:, ~mask_pos], None, l, scaled_tau, phi, cosines, tau_derivative_order
            )
            u[~mask_pos] += beyond
            um_last[~mask_pos] -= entering_last
        return u, um_last, cosines[-1]


    def u(mu, tau, phi, tau_derivative_order=0, return_Fourier_error=False):
        """
        Intensity function with arguments `(mu, tau, phi)` each of type array or float.
        Returns an ndarray with axes corresponding to variation with `mu, tau, phi` respectively.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        Pass `return_Fourier_error = True` (defaults to `False`) to also return the
        Cauchy / Fourier convergence evaluation (type: float) for the last Fourier term
        (NaN if `NFourier = 1` is passed, 0 if it is skipped), i.e. to return the tuple `(intensity, error)`.
        """
        u, um_last, cos_last = _u_with_last_mode(
            _snap_mu(mu), np.array(_masked_to_nan(tau), ndmin=1), np.array(_masked_to_nan(phi), ndmin=1), tau_derivative_order
        )
        shape = np.shape(mu) + np.shape(tau) + np.shape(phi)
        if return_Fourier_error:
            return u.reshape(shape)[()], _Fourier_error(um_last, cos_last, u, known_Fourier_error)
        else:
            return u.reshape(shape)[()]

    u._with_last_mode = _u_with_last_mode  # Attached for `_NT_corrections`
    # --------------------------------------------------------------------------------------------------------------------------

    return u0, u


# ==========================================================================================================================
# IotS helper functions
# ==========================================================================================================================

def _segment_integrals(exp_coeffs, K, C_exp_start, C_exp_end, path, integrating_factor, mu):
    """Integral over path segments of the exponential terms of the source function times the integrating factor,
    which is normalized to 1 at the end of each segment (refer to "Integration along mu" in section 3.6.1).

    Arguments of _segment_integrals
    |         Variable           |            Shape             |
    | -------------------------- | ---------------------------- |
    | `exp_coeffs`               | `Nm_src x Nseg x Nmu x Nexp` | Coefficient, without its amplitude, of each exponential term
    | `K`                        | `Nm_src x Nseg x Nexp`       | Rate of each exponential term
    | `C_exp_start`, `C_exp_end` | `Nm_src x Nseg x Nexp`       | Each exponential term, times its amplitude, at the start and end of the segment
    | `path`                     | `Nseg x Nmu`                 | Optical length of the segment along `mu`
    | `integrating_factor`       | `Nseg x Nmu`                 | Integrating factor at the start of the segment, i.e. exp(-`path`)
    | `mu`                       | `Nmu`                        |

    `Nseg` is the number of segments, i.e. `Ncrossed` or `Ntau`.
    Returns an array of shape `Nm_src x Nseg x Nmu`.
    """
    # The indices m, n, a, k are those of the Fourier modes, segments, `mu` and exponential terms
    denom = 1 - mu[:, None] * K[:, :, None, :]  # (Nm_src, Nseg, Nmu, Nexp)
    # The terms near the removable singularity are left out of the sums and are added afterwards
    m, n, a, k = np.nonzero(np.abs(denom) < 0.01)
    denom_near_singularity = denom[m, n, a, k]
    denom[m, n, a, k] = np.inf
    exp_coeffs_over_denom = exp_coeffs / denom
    integrals = (
        np.einsum("mnak, mnk -> mna", exp_coeffs_over_denom, C_exp_end)
        - integrating_factor * np.einsum("mnak, mnk -> mna", exp_coeffs_over_denom, C_exp_start)
    )
    if m.size > 0:  # Else skipped for speed
        # The integral of these terms is evaluated through `varphi1`, which is exact at the singularity.
        # Back along the path the integrand decays at the rate `denom` per unit optical length, thus by
        # exp(-`exponent_diff`) over the segment; if `exponent_diff` is negative the integrand is largest at the start
        # of the segment and is referenced to there.
        exponent_diff = denom_near_singularity * path[n, a]
        abs_exponent_diff = np.abs(exponent_diff)
        varphi1 = sc.special.exprel(-abs_exponent_diff)  # 1 at 0
        # Not `+=`, because several terms may be near the singularity for the same `mu`
        np.add.at(integrals, (m, n, a), exp_coeffs[m, n, a, k] * (path[n, a] * varphi1) * np.where(
            exponent_diff >= 0, C_exp_end[m, n, k], integrating_factor[n, a] * C_exp_start[m, n, k]
        ))
    return integrals


def _poly_particular_solution(Ncoeffs, coeffs, mu, tau):
    """Particular solution of the RTE along each `mu` for a source function which is a polynomial in tau:
    the sum over k of `mu`^k times the k-th derivative of the polynomial.

    Arguments of _poly_particular_solution
    | Variable  |          Shape           |
    | --------- | ------------------------ |
    | `Ncoeffs` | scalar                   |
    | `coeffs`  | `Ntau x Nmu x Ncoeffs`   | Arranged from lowest order term to highest
    | `mu`      | `Nmu`                    |
    | `tau`     | `Ntau`                   |

    Returns an array of shape `Ntau x Nmu`.
    """
    if Ncoeffs == 1:
        return coeffs[:, :, 0]

    if Ncoeffs == 2:
        return coeffs[:, :, 0] + coeffs[:, :, 1] * (tau[:, None] + mu[None, :])

    else:  # General case, Ncoeffs >= 3 (also works for Ncoeffs = 1 or 2; the unrolled cases are for speed)
        # The powers of `mu` are safe since |mu| <= 1
        return sum(mu**k * _poly_tau_derivative(Ncoeffs, coeffs, tau, k) for k in range(Ncoeffs))
