from PythonicDISORT.subroutines import _poly_tau_derivative

import numpy as np
from numpy.lib.stride_tricks import as_strided
import scipy as sc


def _solve_for_coeffs(
    NFourier,                                 # Number of intensity Fourier modes
    G_collect,                                # Eigenvector matrices
    K_collect,                                # Eigenvalues
    B_collect,                                # Coefficients vectors for particular solutions
    mathscr_v_coeffs,                         # Polynomial coefficients of the particular solution for isotropic internal sources
    scaled_tau_arr_with_0,                    # Delta-scaled lower boundary of layers with 0 inserted in front
    mu_arr_pos_times_W,                       # Upper hemisphere quadrature nodes (cosine polar angles) multiplied by weights
    N, NQuad, Nscoeffs,                       # Number of 1) upper 2) both hemispheres quadrature nodes; 3) isotropic source coefficients
    NLayers, NBDRF,                           # Number of 1) layers; 2) BDRF Fourier modes
    is_atmos_multilayered,                    # Is the atmosphere multilayered?
    BDRF_at_nodes,                            # BDRF Fourier modes at the quadrature nodes
    BDRF_at_mu0,                              # BDRF Fourier modes at the upward quadrature nodes and `mu0`
    reflected_beam,                           # The direct beam which the BDRF reflects, without the BDRF
    there_is_beam_source,                     # Is there a beam source?
    beam_arr_with_0,                          # Transmittance of the direct beam at each delta-scaled layer boundary
    b_pos_at_nodes, b_neg_at_nodes,           # Fourier modes of the Dirichlet BCs at the quadrature nodes
    there_is_iso_source,                      # Is there an isotropic source?
    use_banded_solver_NLayers,                # Number of layers above or equal which to use the banded solver
):
    """
    Uses the boundary conditions to solve for the unknown coefficients 
    of the general solution to the system of ordinary differential equations for each Fourier mode. 
    Returns the coefficients.
    This function is wrapped by the `_assemble_intensity_and_fluxes` function.
    It has many seemingly redundant arguments to maximize precomputation in the `pydisort` function.
    See the Jupyter Notebook, especially section 3, for documentation, explanation and derivation.
    The labels in this file reference labels in the Jupyter Notebook, especially sections 3 and 4.

    Arguments of _solve_for_coeffs
    |            Variable            |                  Type / Shape                |
    | ------------------------------ | -------------------------------------------- |
    | `NFourier`                     | scalar                                       |
    | `G_collect`                    | `NFourier x NLayers x NQuad x NQuad`         |
    | `K_collect`                    | `NFourier x NLayers x NQuad`                 |
    | `B_collect`                    | `NFourier x NLayers x NQuad` or `None`       |
    | `mathscr_v_coeffs`             | `NLayers x NQuad x Nscoeffs` or `None`       |
    | `scaled_tau_arr_with_0`        | `NLayers + 1`                                |
    | `mu_arr_pos_times_W`           | `NQuad/2`                                    |
    | `N`                            | scalar                                       |
    | `NQuad`                        | scalar                                       |
    | `Nscoeffs`                     | scalar                                       |
    | `NLayers`                      | scalar                                       |
    | `NBDRF`                        | scalar                                       |
    | `is_atmos_multilayered`        | boolean                                      |
    | `BDRF_at_nodes`                | `min(NFourier, NBDRF) x NQuad/2 x NQuad/2`   |
    | `BDRF_at_mu0`                  | `NBDRF x NQuad/2 x 1` or `None`              |
    | `reflected_beam`               | scalar or `None`                             |
    | `there_is_beam_source`         | boolean                                      |
    | `beam_arr_with_0`              | `NLayers + 1` or `None`                      |
    | `b_pos_at_nodes`               | `NFourier x NQuad/2`                         |
    | `b_neg_at_nodes`               | `NFourier x NQuad/2`                         |
    | `there_is_iso_source`          | boolean                                      |
    | `use_banded_solver_NLayers`    | scalar                                       |

    Notable internal variables of _solve_for_coeffs
    |      Variable       |             Shape            |
    | ------------------- | ---------------------------- |
    | `C_collect`         | `NFourier x NLayers x NQuad` | Stored as `NFourier x NLayers*NQuad` until it is returned
    | `mathscr_v_top`     | `NLayers x NQuad`            | Particular solution for isotropic internal sources at the top of each layer
    | `mathscr_v_bottom`  | `NLayers x NQuad`            | Same but at the bottom of each layer

    """
    ################################## Solve for coefficients of homogeneous solution ##########################################
    ############# Refer to section 3.5.2 (single-layer) and 4 (multi-layer) of the Comprehensive Documentation #################

    use_banded_solver = (NLayers >= use_banded_solver_NLayers)
    dim = NLayers * NQuad
    C_collect = np.empty((NFourier, dim))
    thickness = np.diff(scaled_tau_arr_with_0)                                                       # (NLayers,)
    if there_is_iso_source:
        mathscr_v_top = _poly_tau_derivative(Nscoeffs, mathscr_v_coeffs, scaled_tau_arr_with_0[:-1], 0)
        mathscr_v_bottom = _poly_tau_derivative(Nscoeffs, mathscr_v_coeffs, scaled_tau_arr_with_0[1:], 0)

    RHS = np.empty(dim)
    i_bot = dim - N # Equals `j_bot_right`
    j_bot_left = dim - NQuad

    # The LHS matrix is written through views of its (nrows, N) blocks anchored at its row `i0` and column `j0`:
    # `_block` for one block and `_blocks_batched` for the (NLayers - 1, nrows, N) interlayer blocks, where layer l
    # advances both anchors by `NQuad` along the diagonal. They use `numpy.lib.stride_tricks.as_strided`
    # (zero-copy but unsafe), see https://numpy.org/devdocs/reference/generated/numpy.lib.stride_tricks.as_strided.html.
    if use_banded_solver:
        Nsupsubdiags = 3 * N - 1
        # Diagonal ordered form with `Nsupsubdiags` extra rows on top, in which LAPACK's banded LU stores its fill-in.
        LHS_dof = np.zeros((9 * N - 2, dim), order="F")
        s0, s1 = LHS_dof.strides
        col_stride = s1 - s0  # Stride when moving +1 col and -1 row

        def _block(i0, j0, nrows):
            """Slanted view into `LHS_dof` of the LHS block anchored at (i0, j0)."""
            r0 = 2 * Nsupsubdiags + i0 - j0
            base = LHS_dof[r0 : r0 + nrows, j0 : j0 + N]
            return as_strided(base, shape=(nrows, N), strides=(s0, col_stride))

        def _blocks_batched(i0, j0, nrows):
            """Slanted view into `LHS_dof` of the interlayer LHS blocks anchored at (i0, j0) for layer 0."""
            r0 = 2 * Nsupsubdiags + i0 - j0
            base = LHS_dof[r0 : r0 + nrows, j0 : j0 + N + (NLayers - 2) * NQuad]
            return as_strided(base, shape=(NLayers - 1, nrows, N),
                              strides=(NQuad * s1, s0, col_stride))

    else:
        LHS = np.zeros((dim, dim), order="F")
        sR, sC = LHS.strides
        # Stacks for a single batched `np.linalg.solve` over all Fourier modes after the
        # assembly loop; this removes the per-mode LAPACK dispatch overhead. The banded
        # path keeps its per-mode loop as LAPACK's banded solver cannot batch-solve.
        LHS_batch = np.empty((NFourier, dim, dim))
        RHS_batch = np.empty((NFourier, dim))

        def _block(i0, j0, nrows):
            """View into `LHS` of its block anchored at (i0, j0)."""
            return LHS[i0 : i0 + nrows, j0 : j0 + N]

        def _blocks_batched(i0, j0, nrows):
            """View into `LHS` of its interlayer blocks anchored at (i0, j0) for layer 0."""
            base = LHS[i0 : i0 + nrows + (NLayers - 2) * NQuad,
                       j0 : j0 + N + (NLayers - 2) * NQuad]
            return as_strided(base, shape=(NLayers - 1, nrows, N),
                              strides=(NQuad * (sR + sC), sR, sC))

    # The views of the LHS blocks, which every Fourier mode rewrites.
    top_left, top_right = _block(0, 0, N), _block(0, N, N)
    bottom_left, bottom_right = _block(i_bot, j_bot_left, N), _block(i_bot, i_bot, N)
    lo_nn, lo_pn, lo_p, hi_n, hi_np, hi_pp = (
        _blocks_batched(i0, j0, nrows)
        for i0, j0, nrows in ((N, 0, N), (2 * N, 0, N), (N, N, NQuad), (N, NQuad, NQuad), (N, 3 * N, N), (2 * N, 3 * N, N))
    )

    # Some kind of loop over `NFourier` must exist since LAPACK's banded solver cannot batch-solve
    for m in range(NFourier):
        m_equals_0 = (m == 0)
        there_is_BDRF_mode = (NBDRF > m) 
        
        G_collect_m = G_collect[m, :, :, :]
        K_collect_m = K_collect[m, :, :]
            
        # Generate mathscr_D (BDRF term)
        # Just for this part, refer to section 3.3.2 of the Comprehensive Documentation
        # --------------------------------------------------------------------------------------------------------------------------
        if there_is_BDRF_mode:
            mathscr_D_neg = (1 + m_equals_0 * 1) * BDRF_at_nodes[m]
            R = mathscr_D_neg * mu_arr_pos_times_W[None, :]

        # --------------------------------------------------------------------------------------------------------------------------
    
    
        # Assemble RHS
        # --------------------------------------------------------------------------------------------------------------------------
        # Top Dirichlet BC
        RHS[:N] = b_neg_at_nodes[m]
        # Bottom Dirichlet BC
        RHS[-N:] = b_pos_at_nodes[m]
        
        # Reset the rest of `RHS` to 0
        RHS[N:-N] = 0
        
        if m_equals_0 and there_is_iso_source:
            # Top boundary
            RHS[:N] -= mathscr_v_top[0, N:]

            if is_atmos_multilayered:
                RHS[N:-N] += (mathscr_v_top[1:, :] - mathscr_v_bottom[:-1, :]).ravel()

            # Bottom boundary
            RHS[-N:] -= mathscr_v_bottom[-1, :N]

            if there_is_BDRF_mode:
                RHS[-N:] += R @ mathscr_v_bottom[-1, N:]

        if there_is_beam_source:
            B_collect_m = B_collect[m, :, :]

            # Top boundary
            RHS[:N] -= B_collect_m[0, N:]

            if is_atmos_multilayered:
                RHS[N:-N] += (
                    (B_collect_m[1:, :] - B_collect_m[:-1, :]) * beam_arr_with_0[1:-1, None]
                ).ravel()

            # Bottom boundary; `reflected_beam` times the BDRF is `mathscr_X_pos` times the transmittance of the beam
            if there_is_BDRF_mode:
                RHS[-N:] += reflected_beam * BDRF_at_mu0[m, :, 0] + (
                    R @ B_collect_m[-1, N:] - B_collect_m[-1, :N]
                ) * beam_arr_with_0[-1]

            else:
                RHS[-N:] -= B_collect_m[-1, :N] * beam_arr_with_0[-1]
            
        # --------------------------------------------------------------------------------------------------------------------------
        
        
        # Assemble LHS and solve (the old version of this code is replicated in section 4 of the Comprehensive Documentation)
        # --------------------------------------------------------------------------------------------------------------------------
        # Per-layer thickness exponentials, computed once per Fourier mode and reused below.
        # If looping over `l in range(NLayers)`, the line below would be `E_pos_full[l] = exp(-thickness[l] * K_pos[l])`.
        # The negative eigenvalues are the negated positive ones, so these are also the exponentials of the former.
        E_pos_full = np.exp(-thickness[:, None] * K_collect_m[:, N:])                                # (NLayers, N)

        # ---------------- Top BC ----------------
        G_0 = G_collect_m[0]
        top_left[:] = G_0[N:, :N]
        top_right[:] = G_0[N:, N:] * E_pos_full[:1]

        # ---------------- Bottom BC ----------------
        G_L = G_collect_m[-1]
        G_L_pn = G_L[:N, :N]
        G_L_pp = G_L[:N, N:]
        if there_is_BDRF_mode:
            bottom_left[:] = (G_L_pn - R @ G_L[N:, :N]) * E_pos_full[-1:]
            bottom_right[:] = G_L_pp - R @ G_L[N:, N:]
        else:
            bottom_left[:] = G_L_pn * E_pos_full[-1:]
            bottom_right[:] = G_L_pp

        # ---------------- Interlayer / continuity BCs (batched across layers) ----------------
        E_lm1l = E_pos_full[:-1, None, :]                                                        # (NLayers-1, 1, N)
        E_llp1 = E_pos_full[1:,  None, :]                                                        # (NLayers-1, 1, N)
        G_lo = G_collect_m[:-1]                                                                  # (NLayers-1, NQuad, NQuad)
        G_hi = G_collect_m[1:]                                                                   # (NLayers-1, NQuad, NQuad)

        lo_nn[:] = G_lo[:, :N, :N] * E_lm1l
        lo_pn[:] = G_lo[:, N:, :N] * E_lm1l
        lo_p[:]  = G_lo[:, :,  N:]
        hi_n[:]  = -G_hi[:, :,  :N]
        hi_np[:] = -G_hi[:, :N, N:] * E_llp1
        hi_pp[:] = -G_hi[:, N:, N:] * E_llp1

        if use_banded_solver:
            # LAPACK's banded solver is called directly instead of `scipy.linalg.solve_banded` which copies the LHS twice.
            _, _, C_collect[m, :], info = sc.linalg.lapack.dgbsv(Nsupsubdiags, Nsupsubdiags, LHS_dof, RHS, overwrite_ab=True)
            if info > 0:
                raise np.linalg.LinAlgError("Singular matrix")  # As `np.linalg.solve` raises on the dense path
            LHS_dof[:] = 0  # It was overwritten by the LU factors
        else:
            # Defer to the single batched solve over all Fourier modes below
            LHS_batch[m] = LHS
            RHS_batch[m] = RHS
        # --------------------------------------------------------------------------------------------------------------------------
        
    if not use_banded_solver:
        # One batched call for all Fourier modes
        C_collect = np.linalg.solve(LHS_batch, RHS_batch[:, :, None])[:, :, 0]

    return C_collect.reshape((NFourier, NLayers, NQuad))
