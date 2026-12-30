from PythonicDISORT.subroutines import _poly_tau_derivative

import numpy as np
from numpy.lib.stride_tricks import as_strided
import scipy as sc


def _solve_for_coeffs(
    NFourier,                                 # Number of intensity Fourier modes to solve
    G_collect,                                # Eigenvector matrices
    K_collect,                                # Eigenvalues
    B_collect,                                # Coefficients vectors for particular solutions
    mathscr_v_coeffs,                         # Polynomial coefficients of the particular solution for isotropic internal sources
    scaled_tau_arr_with_0,                    # Delta-scaled lower boundary of layers with 0 inserted in front
    mu_arr_pos_times_W,                       # Upper hemisphere quadrature nodes (cosine polar angles) multiplied by weights
    N, NQuad, Nscoeffs,                       # Number of 1) upper 2) both hemispheres quadrature nodes; 3) isotropic source coefficients
    NLayers, NBDRF,                           # Number of 1) layers; 2) BDRF Fourier modes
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
    | `solvable_modes`    | `<= NFourier`                | Indices of the Fourier modes with a finite LHS matrix
    | `mathscr_v_top`     | `NLayers x NQuad`            | Particular solution for isotropic internal sources at the top of each layer
    | `mathscr_v_bottom`  | `NLayers x NQuad`            | Same but at the bottom of each layer

    """

    # ==========================================================================================================================
    # Solve for coefficients of homogeneous solution
    # Refer to sections 3.5.2 (single-layer) and 4 (multi-layer) of the Comprehensive Documentation
    # ==========================================================================================================================

    use_banded_solver = (NLayers >= use_banded_solver_NLayers)
    dim = NLayers * NQuad
    
    # LAPACK may mistake NaNs for an exactly singular matrix, so modes with NaNs in the LHS are not solved. NaNs can only come
    # from the BDRF or an unusable eigenvalue, which is NaN or exactly 0
    is_solvable = np.all(K_collect[:, :, :N] > 0, axis=(1, 2))
    is_solvable[:len(BDRF_at_nodes)] &= np.all(np.isfinite(BDRF_at_nodes), axis=(1, 2))
    solvable_modes = np.flatnonzero(is_solvable)
    
    C_collect = np.full((NFourier, dim), np.nan)
    scaled_thickness_arr = np.diff(scaled_tau_arr_with_0)  # (NLayers,)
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

        # Stacks for a single batched `np.linalg.solve` over all solvable Fourier modes after the
        # assembly loop; this removes the per-mode LAPACK dispatch overhead. The banded
        # path keeps its per-mode loop as LAPACK's banded solver cannot batch-solve.
        LHS_batch = np.empty((solvable_modes.size, dim, dim))
        RHS_batch = np.empty((solvable_modes.size, dim))

        def _block(i0, j0, nrows):
            """View into `LHS` of its block anchored at (i0, j0)."""
            return LHS[i0 : i0 + nrows, j0 : j0 + N]

        def _blocks_batched(i0, j0, nrows):
            """View into `LHS` of its interlayer blocks anchored at (i0, j0) for layer 0."""
            base = LHS[i0 : i0 + nrows + (NLayers - 2) * NQuad,
                       j0 : j0 + N + (NLayers - 2) * NQuad]
            return as_strided(base, shape=(NLayers - 1, nrows, N),
                              strides=(NQuad * (sR + sC), sR, sC))

    # The views of the LHS blocks, which every Fourier mode rewrites. The columns (and unknowns) of each layer are in
    # the order negative then positive eigenvalues, the reverse of `K_collect`; section 3.5.2 explains why.
    top_left, top_right = _block(0, 0, N), _block(0, N, N)
    bottom_left, bottom_right = _block(i_bot, j_bot_left, N), _block(i_bot, i_bot, N)
    LHS_l_pn = _blocks_batched(N, 0, N)
    LHS_l_nn = _blocks_batched(2 * N, 0, N)
    LHS_l_ap = _blocks_batched(N, N, NQuad)
    LHS_lp1_an = _blocks_batched(N, NQuad, NQuad)
    LHS_lp1_pp = _blocks_batched(N, 3 * N, N)
    LHS_lp1_np = _blocks_batched(2 * N, 3 * N, N)

    # Some kind of loop over the Fourier modes must exist since LAPACK's banded solver cannot batch-solve
    for i, m in enumerate(solvable_modes):
        m_equals_0 = (m == 0)
        there_is_BDRF_mode = (NBDRF > m) 
        
        G_collect_m = G_collect[m, :, :, :]
        K_collect_m = K_collect[m, :, :]
            
        # Generate mathscr_D (BDRF term)
        # Refer to section 3.3.2 of the Comprehensive Documentation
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

            if NLayers > 1:
                RHS[N:-N] += (mathscr_v_top[1:, :] - mathscr_v_bottom[:-1, :]).ravel()

            # Bottom boundary
            RHS[-N:] -= mathscr_v_bottom[-1, :N]

            if there_is_BDRF_mode:
                RHS[-N:] += R @ mathscr_v_bottom[-1, N:]

        if there_is_beam_source:
            B_collect_m = B_collect[m, :, :]

            # Top boundary
            RHS[:N] -= B_collect_m[0, N:]

            if NLayers > 1:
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

        # Assemble LHS and solve
        # --------------------------------------------------------------------------------------------------------------------------
        # The old version of this code is replicated in section 4 of the Comprehensive Documentation

        # Per-layer thickness exponentials, computed once per Fourier mode and reused below.
        # If looping over `l in range(NLayers)`, the line below would be
        # `E_collect_m[l] = exp(-scaled_thickness_arr[l] * K_pos[l])`.
        # The negative eigenvalues are the negated positive ones, so these are also the exponentials of the former.
        E_collect_m = np.exp(-scaled_thickness_arr[:, None] * K_collect_m[:, :N])                    # (NLayers, N)

        # ---------------- Top BC ----------------
        G_0 = G_collect_m[0]
        top_left[:] = G_0[N:, N:]
        top_right[:] = G_0[N:, :N] * E_collect_m[:1]

        # ---------------- Bottom BC ----------------
        G_L = G_collect_m[-1]
        G_L_pn = G_L[:N, N:]
        G_L_pp = G_L[:N, :N]
        if there_is_BDRF_mode:
            bottom_left[:] = (G_L_pn - R @ G_L[N:, N:]) * E_collect_m[-1:]
            bottom_right[:] = G_L_pp - R @ G_L[N:, :N]
        else:
            bottom_left[:] = G_L_pn * E_collect_m[-1:]
            bottom_right[:] = G_L_pp

        # ---------------- Interlayer / continuity BCs (batched across layers) ----------------
        E_lm1l = E_collect_m[:-1, None, :]                                                       # (NLayers-1, 1, N)
        E_llp1 = E_collect_m[1:,  None, :]                                                       # (NLayers-1, 1, N)
        G_l = G_collect_m[:-1]                                                                   # (NLayers-1, NQuad, NQuad)
        G_lp1 = G_collect_m[1:]                                                                  # (NLayers-1, NQuad, NQuad)

        LHS_l_pn[:] = G_l[:, :N, N:] * E_lm1l
        LHS_l_nn[:] = G_l[:, N:, N:] * E_lm1l
        LHS_l_ap[:] = G_l[:, :, :N]
        LHS_lp1_an[:] = -G_lp1[:, :, N:]
        LHS_lp1_pp[:] = -G_lp1[:, :N, :N] * E_llp1
        LHS_lp1_np[:] = -G_lp1[:, N:, :N] * E_llp1

        if use_banded_solver:
            # LAPACK's banded solver is called directly instead of `scipy.linalg.solve_banded` which copies the LHS twice.
            _, _, C_collect[m, :], info = sc.linalg.lapack.dgbsv(Nsupsubdiags, Nsupsubdiags, LHS_dof, RHS, overwrite_ab=True)
            if info > 0:
                raise np.linalg.LinAlgError("Singular matrix")  # Also raised by `np.linalg.solve` on the dense path
            LHS_dof[:] = 0  # It was overwritten by the LU factors
        else:
            # Defer to the single batched solve over all solvable Fourier modes below
            LHS_batch[i] = LHS
            RHS_batch[i] = RHS
        # --------------------------------------------------------------------------------------------------------------------------
        
    if not use_banded_solver:
        # One batched call for all solvable Fourier modes
        C_collect[solvable_modes] = np.linalg.solve(LHS_batch, RHS_batch[:, :, None])[:, :, 0]

    # Swap the halves of the unknowns of each layer to match the order of `K_collect`
    return np.roll(C_collect.reshape((NFourier, NLayers, NQuad)), N, axis=2)
