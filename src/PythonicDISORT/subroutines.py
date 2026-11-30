import numpy as np
import scipy as sc
from math import pi


def prepend(arr, arr_len, value):
    """Prepend value to array. 
    Faster than ``np.insert(arr, 0, value)``.

    Parameters
    ----------
    arr : array
        The 1D array to which to prepend.
    arr_len : int
        Length of original array (``arr``).
    value : float
        Value to prepend.

    Returns
    -------
    array
        Array of length ``arr_len + 1`` with ``value`` prepended.

    """
    new_arr = np.empty(arr_len + 1)
    new_arr[1:] = arr
    new_arr[0] = value
    return new_arr



def transform_interval(arr, c, d, a, b):
    """Affine transformation of an array from interval [a, b] to [c, d].

    Parameters
    ----------
    arr : array
        The 1D array to transform.
    c : float
        Lower bound of interval [c, d].
    d : float
        Upper bound of interval [c, d].
    a : float
        Lower bound of interval [a, b].
    b : float
        Upper bound of interval [a, b].

    Returns
    -------
    array
        The transformed 1D array.

    """
    return (arr - a) * (d - c) / (b - a) + c



def transform_weights(weights, c, d, a, b):
    """Transforms an array of quadrature weights from interval [a, b] to [c, d].

    Parameters
    ----------
    weights : array
        The weights to transform.
    c : float
        Lower bound of interval [c, d].
    d : float
        Upper bound of interval [c, d].
    a : float
        Lower bound of interval [a, b].
    b : float
        Upper bound of interval [a, b].

    Returns
    -------
    array
        The transformed weights.

    """
    return weights * (d - c) / (b - a)



def calculate_nu(mu, phi, mu_p, phi_p):
    """Calculates the cosine of the scattering angle ``nu`` 
    between incident direction ``(mu_p, phi_p)`` and outgoing direction ``(mu, phi)``.

    Parameters
    ----------
    mu : array
        Cosine of outgoing polar angles.
    phi : array
        Outgoing azimuthal angles.
    mu_p : array
        Cosine of incident polar angles.
    phi_p : array
        Incident azimuthal angles.

    Returns
    -------
    nu : ndarray
        Cosine of scattering angles which axes capture variation with ``mu, phi, mu_p, phi_p`` respectively.

    """
    mu, phi, mu_p, phi_p = np.atleast_1d(mu, phi, mu_p, phi_p)
    nu = mu_p[None, None, :, None] * mu[:, None, None, None] + np.sqrt(1 - mu_p**2)[
        None, None, :, None
    ] * np.sqrt(1 - mu**2)[:, None, None, None] * np.cos(
        phi_p[None, None, None, :] - phi[None, :, None, None]
    )
    return np.squeeze(nu)



def Gauss_Legendre_quad(N, c=0, d=1):
    """Generates Gauss-Legendre quadrature zero points and weights for integration from c to d.

    Parameters
    ----------
    N : int (will be converted to int)
        Number of quadrature nodes.
    c : float, optional
        Lower bound of integration interval.
    d : float, optional
        Upper bound of integration interval.

    Returns
    -------
    array
        Quadrature zero points.
    array
        Quadrature weights.

    """
    mu_arr_pos, W = np.polynomial.legendre.leggauss(int(N))

    return transform_interval(mu_arr_pos, c, d, -1, 1), transform_weights(W, c, d, -1, 1)



def Clenshaw_Curtis_quad(Nphi, c=0, d=(2 * pi)):
    """Generates Clenshaw-Curtis quadrature nodes and weights for integration from c to d.

    Parameters
    ----------
    Nphi : int
        Number of quadrature nodes.
    c : float, optional
        Start of integration interval.
    d : float, optional
        End of integration interval.

    Returns
    -------
    array
        Quadrature nodes.
    array
        Quadrature weights.

    """
    # Ensure that the number of nodes is odd and greater than 2
    if not (Nphi > 2 and Nphi % 2 == 1):
        raise ValueError("The number of quadrature nodes must be odd and greater than 2.")

    Nphi -= 1  # The extra index corresponds to the point 0 which we will add later
    Nphi_pos = Nphi // 2
    phi_arr_pos = np.cos(pi * np.arange(Nphi_pos) / Nphi)
    phi_arr = np.concatenate([-phi_arr_pos, [0], np.flip(phi_arr_pos)])
    diff = prepend(2 / (1 - 4 * np.arange(1, Nphi_pos + 1) ** 2), Nphi_pos, 2)
    weights_phi_pos = sc.fft.idct(diff, type=1)
    weights_phi_pos[0] /= 2
    full_weights_phi = np.hstack((weights_phi_pos, np.flip(weights_phi_pos[:-1])))

    return transform_interval(phi_arr, c, d, -1, 1), transform_weights(full_weights_phi, c, d, -1, 1)



def generate_FD_mat(Ntau, a, b):
    """Generates a sparse first derivative central difference (second-order accuracy) 
    matrix on [a,b] in ``csr`` format with ``Ntau`` grid points.
    Second order forward or backward differences are used at the boundaries.

    Parameters
    ----------
    Ntau : int
        Number of grid nodes.
    a : float
        Start of diffentiation interval.
    b : float
        End of diffentiation interval.

    Returns
    -------
    array
        The differentiation grid.
    sparse 2darray
        The finite difference matrix.

    """
    tau_arr = np.linspace(a, b, Ntau)
    h = tau_arr[1] - tau_arr[0]

    diagonal = np.ones(Ntau) / (2 * h)
    first_deriv = sc.sparse.diags(diagonal[:-1], 1, format="lil")
    first_deriv.setdiag(-diagonal[:-1], -1)

    first_deriv[0, 0] = -3 / (2 * h)
    first_deriv[0, 1] = 2 / h
    first_deriv[0, 2] = -1 / (2 * h)
    first_deriv[-1, -1] = 3 / (2 * h)
    first_deriv[-1, -2] = -2 / h
    first_deriv[-1, -3] = 1 / (2 * h)

    return tau_arr, first_deriv.tocsr()
  


def atleast_2d_append(*arys):
    """View inputs as arrays with at least two dimensions. 
    Dimensions are added as necessary to the back of the shape tuple rather than to the front.
        
        This is exactly NumPy's ``numpy.atleast_2d`` function but altered to add dimensions to the back of the shape tuple rather than to the front.
        View the documentation for ``numpy.atleast_2d`` at https://numpy.org/doc/stable/reference/generated/numpy.atleast_2d.html.

    Parameters
    ----------
    arys1, arys2, ... : array_like
        One or more array-like sequences.  Non-array inputs are converted
        to arrays.  Arrays that already have two or more dimensions are
        preserved.

    Returns
    -------
    res, res2, ... : ndarray
        An array, or list of arrays, each with ``a.ndim >= 2``.
        Copies are avoided where possible, and views with two or more
        dimensions are returned.

    """
    res = []
    for ary in arys:
        ary = np.asanyarray(ary)
        if ary.ndim == 0:
            result = ary.reshape(1, 1)
        elif ary.ndim == 1:
            result = ary[:, np.newaxis]
        else:
            result = ary
        res.append(result)
    if len(res) == 1:
        return res[0]
    else:
        return res
       
       
        
def generate_diff_act_flux_funcs(u0):
    """Generates the up and down diffuse actinic flux functions respectively.
    This is a use case of the ``u0`` function which is an output of ``pydisort``.
    The reclassification of delta-scaled actinic flux is automatically performed.
    The computation of actinic fluxes is similar to that of energetic fluxes
    and the latter is discussed in section 3.8 of the Comprehensive Documentation.

    Parameters
    ----------
    u0 : func
        Zeroth Fourier mode of the intensity.
        See the fourth "return" of the ``pydisort`` function
        (which may have been called with ``interpolate_mu=True``).

    Returns
    -------
    Fp_act(tau) : function
        Actinic flux function with argument ``tau`` (type: array) for positive (upward) ``mu`` values.
        Returns the diffuse flux magnitudes (type: array).
        Pass ``tau_derivative_order = 1`` or ``-1`` (defaults to ``0``)
        to switch to the derivative or an antiderivative of this function with respect to ``tau``.
        Carries ``tau_arr`` as an attribute.
    Fm_act(tau) : function
        Actinic flux function with argument ``tau`` (type: array) for negative (downward) ``mu`` values.
        Returns the diffuse flux magnitudes (type: array).
        Pass ``tau_derivative_order = 1`` or ``-1`` (defaults to ``0``)
        to switch to the derivative or an antiderivative of this function with respect to ``tau``.
        Carries ``tau_arr`` as an attribute.

    """
    # If `u0` has attribute `_at_quad_nodes`, set `u0` to those values; otherwise use u0 as-is.
    u0 = getattr(u0, "_at_quad_nodes", u0)
    N = u0(0).size // 2
    GL_weights = Gauss_Legendre_quad(N)[1]

    # Note that the zeroth axis of the array u0(tau) captures variation with mu
    def flux_act_up(tau, tau_derivative_order=0):
        return np.squeeze(2 * pi * GL_weights @ u0(tau, tau_derivative_order)[:N])[()]

    def flux_act_down_diffuse(tau, tau_derivative_order=0):
        # `u0` is evaluated first and it validates `tau` and `tau_derivative_order` (no need to repeat the validation here)
        result_without_reclassification = 2 * pi * GL_weights @ u0(tau, tau_derivative_order)[N:]
        act_dscale_reclassification = u0._act_dscale_reclassification(tau, tau_derivative_order)
        return np.squeeze(result_without_reclassification + act_dscale_reclassification)[()]

    flux_act_up.tau_arr = flux_act_down_diffuse.tau_arr = u0.tau_arr
    return flux_act_up, flux_act_down_diffuse



def Planck(T, WVNM):
    """The Planck function for intensity leaving a blackbody surface,
    with units W / (m^2 sr cm^-1), i.e. per unit wavenumber. Its integral over wavenumber
    (see ``blackbody_contrib_to_BCs``) has units W / (m^2 sr), which Stamnes' DISORT labels W / m^2.

    Parameters
    ----------
    T : float or array
        Temperatures in kelvin.
    WVNM : float
        Wavenumber with units cm^-1 (matching Stamnes' DISORT convention).

    Returns
    -------
    float or array
        Blackbody intensity per unit wavenumber with units W / (m^2 sr cm^-1).

    """
    T = np.atleast_1d(T)
    not_zeros_ind = T != 0
    
    results = np.zeros(T.size)
    if np.sum(not_zeros_ind) > 0:
        results[~not_zeros_ind] = 0
        
        # Coded in this way to prevent overflow
        expterm = np.exp(-100 * sc.constants.h * sc.constants.c * WVNM / (sc.constants.k * T[not_zeros_ind]))
        results[not_zeros_ind] = (2e8 * sc.constants.h * sc.constants.c**2 * WVNM**3 * expterm) / (1 - expterm)
        
    return np.squeeze(results)[()]
    
    

def blackbody_contrib_to_BCs(T, WVNMLO, WVNMHI, **kwargs):
    """Compute blackbody contribution to each BC (``b_pos`` or ``b_neg``),
    i.e. the blackbody emission of that boundary, with units W / (m^2 sr).
    This convenience function is provided to help match the inputs for Stamnes' DISORT to those for PythonicDISORT.
    Users will have to manually adjust emissivities but ``PythonicDISORT.subroutines.generate_emissivity_from_BDRF``
    can help with that.

    Parameters
    ----------
    T : float or array
        Temperatures in kelvin.
    WVNMLO : float
        Lower bound of wavenumber interval with units cm^-1. This variable is identically named in Stamnes' DISORT.
    WVNMHI : float
        Upper bound of wavenumber interval with units cm^-1. This variable is identically named in Stamnes' DISORT.
    **kwargs
        Keyword arguments to pass to ``scipy.integrate.quad_vec``.

    Returns
    -------
    float or array
        The blackbody emission of each boundary with units W / (m^2 sr).
    """
    return np.squeeze(sc.integrate.quad_vec(lambda WVNM: Planck(T, WVNM), WVNMLO, WVNMHI, **kwargs)[0])



def linear_spline_coefficients(x, y, check_inputs=True):
    """Compute the coefficients of a linear spline interpolation.

    Parameters
    ----------
    x : ndarray
        Array of `x` data points.
    y : ndarray
        Array of `y` data points.
    check_inputs : optional, bool
        Check that there are at least 2 points, as many `x` as `y` points, and that `x` is strictly increasing?

    Returns
    -------
    2darray
        The coefficients with axes (segment, ascending polynomial order) which is required by ``pydisort``.

    """
    # Input checks
    if check_inputs:
        if not np.size(x) > 1:
            raise ValueError("At least 2 points are required.")
        if not np.size(x) == np.size(y):
            raise ValueError("The number of x and y points must be equal.")
        if not np.all(np.diff(x) > 0):
            raise ValueError("The x values must be sorted in ascending order.")
    
    slopes = (y[1:] - y[:-1]) / (x[1:] - x[:-1])
    intercepts = y[:-1] - slopes * x[:-1]
    
    return np.array((intercepts, slopes)).T



def generate_s_poly_coeffs(tau_arr, TEMPER, WVNMLO, WVNMHI, **kwargs):
    """Generate DISORT-equivalent ``s_poly_coeffs`` for input into ``pydisort``.
    This convenience function is provided to help match the inputs for Stamnes' DISORT to those for PythonicDISORT.
    Note that the coefficients will be multiplied by emissivity factors equal to ``1 - omega_arr`` inside
    `pydisort`, i.e. Kirchhoff's law of thermal radiation is enforced, just like in Stamnes' DISORT.

    Parameters
    ----------
    tau_arr : array or float
        Optical depth of the lower boundary of each atmospheric layer.
    TEMPER : array
        Temperature in kelvin at each boundary / interface from top to bottom.
        This variable is identically named in Stamnes' DISORT.
    WVNMLO : float
        Lower bound of wavenumber interval with units cm^-1. This variable is identically named in Stamnes' DISORT.
    WVNMHI : float
        Upper bound of wavenumber interval with units cm^-1. This variable is identically named in Stamnes' DISORT.
    **kwargs
        Keyword arguments to pass to ``scipy.integrate.quad_vec``.
        
    Returns
    -------
    s_poly_coeffs : 2darray
        Polynomial coefficients of isotropic internal sources.
        Each row pertains to an atmospheric layer (from top to bottom).
        The coefficients are arranged from lowest order term to highest.

    """
    tau_arr = np.atleast_1d(tau_arr)
    if not np.size(TEMPER) == tau_arr.size + 1:
        raise ValueError(
            "Missing temperature specification at some boundaries / interfaces."
        )

    tau_arr_with_0 = prepend(tau_arr, tau_arr.size, 0)
    blackbody_emission_at_each_boundary = sc.integrate.quad_vec(
        lambda WVNM: Planck(TEMPER, WVNM), WVNMLO, WVNMHI, **kwargs
    )[0]

    return linear_spline_coefficients(
        tau_arr_with_0, blackbody_emission_at_each_boundary, check_inputs=False
    )




def generate_emissivity_from_BDRF(N, zeroth_BDRF_Fourier_mode):
    """Use Kirchhoff's law of thermal radiation to determine the (directional) emissivity
    of the surface given the zeroth Fourier mode of the Bi-Directional Reflectance Function (BDRF).
    This computation is automatic and internal to Stamnes' DISORT.
    This function supplements ``PythonicDISORT.subroutines.blackbody_contrib_to_BCs``.
    
    Parameters
    ----------
    N : int
        Number of upper hemisphere quadrature nodes. Equal to ``NQuad // 2``.
    zeroth_BDRF_Fourier_mode : function or float
        Zeroth BDRF Fourier mode with arguments ``mu, -mu_p`` of type array
        and which output has the same dimensions as the outer product of the two arrays.
        A scalar input represents a constant function and in that case the output 
        is simply one minus the scalar input.

    Returns
    -------
    array or float
        Emissivity for the blackbody contribution to the bottom-boundary source ``b_pos``.
    """
    if np.isscalar(zeroth_BDRF_Fourier_mode):
        return 1 - zeroth_BDRF_Fourier_mode
    else:
        mu_arr_pos, W = Gauss_Legendre_quad(N)
        return (
            1 - 2 * zeroth_BDRF_Fourier_mode(mu_arr_pos, mu_arr_pos) * mu_arr_pos[None, :] @ W
        )



def cache_BDRF_Fourier_modes(N, BDRF_Fourier_modes, mu0=None):
    """If the same BDRF and number of streams will be used repeatedly,
    consider using this function to cache ``BDRF_Fourier_modes`` and pass
    ``cached_BDRF_Fourier_modes`` to ``pydisort``. It is also possible
    to cache ``BDRF_Fourier_modes`` with respect to a fixed ``mu0``.
    The cache is of the values at the quadrature nodes, which is all that ``pydisort`` requires
    unless ``interpolate_mu=True``; the cached modes evaluate ``BDRF_Fourier_modes`` at any other ``mu``.
    The modes from the ``2 * N``-th on, which ``pydisort`` never solves for but which singly reflect the direct beam,
    are cached only with respect to ``mu0``. REVIEW (2026-11-30): the last sentence is new.

    Parameters
    ----------
    N : int
        Number of upper hemisphere quadrature nodes. Equal to ``NQuad // 2``.
    BDRF_Fourier_modes : list of functions and scalars
        BDRF Fourier modes, each a scalar representing a constant function, 
        or a function with arguments ``mu, -mu_p`` of type array
        which output has the same dimensions as the outer product of the two arrays.
    mu0 : optional, float
        Cosine of polar angle of the incident beam, in (0, 1].
        The default ``None`` means no caching with respect to ``mu0``.
        REVIEW (2026-11-30): was ``0`` by default, and values outside (0, 1] gave a warning instead of an error.

    Returns
    -------
    cached_BDRF_Fourier_modes : list of functions and scalars
        Cached BDRF Fourier modes, each a scalar (if the Fourier mode was a scalar)
        or a function with arguments ``mu, -mu_p`` of type array
        which output has the same dimensions as the outer product of the two arrays.
        The cached values are returned as read-only arrays.
    """
    if mu0 is not None and not 0 < mu0 <= 1:
        raise ValueError("`mu0` must be in (0, 1], or None for no caching with respect to `mu0`.")
    mu_arr_pos = Gauss_Legendre_quad(N)[0]
    cache_mu0 = mu0 is not None

    def cache(m, BDRF_Fourier_mode):
        if np.isscalar(BDRF_Fourier_mode):
            return BDRF_Fourier_mode
        # `pydisort` solves for at most `NQuad = 2 * N` Fourier modes; it uses the modes beyond only at `mu0`
        # (refer to section 3.2.1 of the Comprehensive Documentation)
        solvable = m < 2 * N
        # Read-only copies, so that the cache is shared safely and cannot be altered through what it returns
        if solvable:
            at_nodes = np.array(BDRF_Fourier_mode(mu_arr_pos, mu_arr_pos))
            at_nodes.setflags(write=False)
        if cache_mu0:
            at_mu0 = np.array(BDRF_Fourier_mode(mu_arr_pos, np.array([mu0])))
            at_mu0.setflags(write=False)

        def cached_BDRF_Fourier_mode(mu, neg_mup):
            # The cached values if the arguments are those which were cached, else evaluate the mode
            if np.array_equal(mu, mu_arr_pos):
                if solvable and np.array_equal(neg_mup, mu_arr_pos):
                    return at_nodes
                if cache_mu0 and np.array_equal(neg_mup, [mu0]):
                    return at_mu0
            return BDRF_Fourier_mode(mu, neg_mup)

        return cached_BDRF_Fourier_mode

    return [cache(m, BDRF_Fourier_mode) for m, BDRF_Fourier_mode in enumerate(BDRF_Fourier_modes)]



def affine_transform_poly_coeffs(poly_coeffs, a_arr, b_arr):
    """Given a polynomial C_0 + C_1 x + ... C_n x^n and the affine transformation
    y -> ax + b, determine the coefficients of the polynomial D_0 + D_1 y + ... D_n y^n.

    Parameters
    ----------
    poly_coeffs : 2darray
        Array with columns [C_0, C_1, ..., C_n]. 
        The rows correspond to different affine transformations.
    a_arr : array
        Scale factors.
    b_arr : array
        Translations.

    Returns
    -------
    transformed_poly_coeffs : 2darray
        Array with columns [D_0, D_1, ..., D_n]. 
        The rows correspond to different affine transformations.
    """
    if np.any(a_arr == 0):
        raise ValueError("The scale factors must be non-zero.")
    
    Ntransformations, Ncoeffs = np.shape(poly_coeffs)
    if Ncoeffs == 1:
        return poly_coeffs

    if Ncoeffs == 2:
        a_inv = 1 / a_arr
        return np.stack(
            [poly_coeffs[:, 0] + (a_inv * -b_arr) * poly_coeffs[:, 1], a_inv * poly_coeffs[:, 1]], axis=1
        )

    else:  # General case, Ncoeffs >= 3 (also works for Ncoeffs = 1 or 2; the unrolled cases are for speed)
        Ncoeffs_arange = np.arange(Ncoeffs)
        pascal = sc.linalg.pascal(Ncoeffs, kind="upper")
        pow_for_shifts = np.triu(Ncoeffs_arange[None, :] - Ncoeffs_arange[:, None])

        T = (
            pascal[None, :, :]
            * (1 / a_arr)[:, None, None] ** (Ncoeffs_arange[None, None, :])
            * (-b_arr[:, None, None]) ** pow_for_shifts[None, :, :]
        )  # Transformation matrix for the polynomial coefficients

        return np.einsum("lij, lj -> li", T, poly_coeffs)



def to_diag_ordered_form(A, Nsuperdiags, Nsubdiags):
    """
    Convert some matrix A to the diagonal ordered form required by ``scipy.linalg.solve_banded``.

    Parameters
    ----------
    A : 2darray
        The square matrix to be converted.
    Nsuperdiags : int
        The number of super-diagonals.
    Nsubdiags : int
        The number of sub-diagonals.

    Returns
    -------
    2darray
        The diagonal ordered form matrix as required by ``scipy.linalg.solve_banded``.
    """
    n = A.shape[0]
    indices = np.arange(n)

    return np.concatenate(
        [
            A[
                indices - np.arange(Nsuperdiags, -1, -1)[:, None],
                indices[None, :],
            ],
            A[
                indices - np.arange(n - 1, n - Nsubdiags - 1, -1)[:, None],
                indices[None, :],
            ],
        ],
        axis=0,
    )



def compute_Chapman_factors(mu0, radii_arr):
    """Compute Chapman factors of the direct beam in a spherical atmosphere, for the pseudo-spherical correction.
    Refer to section 4.2 of the Comprehensive Documentation.
    
    Parameters
    ----------
    mu0 : float
        Cosine of polar angle of the incident beam.
    radii_arr : array
        Distance of each layer boundary from the centre of the planet, from the top boundary to the
        bottom boundary (``NLayers + 1`` values), in any unit of length for pseudo-spherical correction.

    Returns
    -------
    2darray
        Chapman factors. Entry [i, j] is the ratio of the slant path to the vertical path across layer j for the beam which
        reaches the bottom of layer i at the polar angle arccos(``mu0``); it is zero if layer j is below layer i.
    """
    NLayers = np.shape(radii_arr)[0] - 1  # This relationship with `NLayers` is verified in `pydisort`
    # The Chapman factors do not depend on the unit of length, so the radii are scaled by the top (largest) radius
    # to lie in (0, 1], which prevents overflow when they are squared or summed below
    radii_arr = radii_arr / radii_arr[0]
    # The beam which reaches the bottom of layer i is closest to the centre of the planet at the distance `closest[i]`,
    # and it crosses the boundary of radius r at the distance sqrt(r^2 - closest[i]^2) along the beam from that point
    closest = np.sqrt(1 - mu0 * mu0) * radii_arr[1:]    # (NLayers,)
    along_beam = np.sqrt(                            # (NLayers, NLayers + 1)
        np.maximum(
            (radii_arr[None, :] - closest[:, None])
            * (radii_arr[None, :] + closest[:, None]),
            0,
        )
    )
    # The slant path across a layer is the difference of `along_beam` between its boundaries and the vertical path
    # is the difference of their radii; the ratio is written as below to avoid subtracting nearly equal numbers
    return np.divide(
        (radii_arr[:-1] + radii_arr[1:])[None, :],
        along_beam[:, :-1] + along_beam[:, 1:],
        out=np.zeros((NLayers, NLayers)),
        where=np.tri(NLayers, dtype=bool),
    )



def _poly_tau_derivative(Ncoeffs, coeffs, tau, order):
    """The ``order``-th derivative (an antiderivative if ``order`` is -1) of polynomials in tau, each evaluated
    at its own value of tau. The exponentials in tau of the solution are instead differentiated by
    multiplying each by its rate to the power of ``order``.

    Arguments of _poly_tau_derivative
    |    Variable    |              Shape              |
    | -------------- | ------------------------------- |
    | ``Ncoeffs``    | scalar                          |
    | ``coeffs``     | ``Ntau x Nrows x Ncoeffs``      | Arranged from lowest order term to highest
    | ``tau``        | ``Ntau``                        |
    | ``order``      | scalar                          |

    Returns an array of shape ``Ntau x Nrows``.
    """
    p = np.arange(Ncoeffs)  # Unrolling the Ncoeffs=1 and 2 cases will result in verboseness for minimal speed gain
    # The derivative of tau^p is p! / (p - order)! * tau^(p - order), which is zero if order > p
    monomials = (
        sc.special.gamma(p + 1) * sc.special.rgamma(p + 1 - order) * tau[:, None] ** np.maximum(p - order, 0)
    )
    return (coeffs @ monomials[:, :, None])[:, :, 0]



def _mathscr_v_coeffs(Nscoeffs, s_poly_coeffs, G, K, G_inv_mu_inv):
    """Polynomial coefficients of the particular solution for isotropic internal sources,
    arranged from lowest order term to highest. Refer to section 3.6.1 of the Comprehensive Documentation.
    The polynomials are in the same (delta-scaled) tau as ``s_poly_coeffs``
    and are evaluated by ``_poly_tau_derivative``.

    Arguments of _mathscr_v_coeffs
    |      Variable       |            Shape            |
    | ------------------- | --------------------------- |
    | ``Nscoeffs``        | scalar                      |
    | ``s_poly_coeffs``   | ``NLayers x Nscoeffs``      |
    | ``G``               | ``NLayers x NQuad x NQuad`` |
    | ``K``               | ``NLayers x NQuad``         |
    | ``G_inv_mu_inv``    | ``NLayers x NQuad``         | Inverse of eigenvector matrix @ (1 / ``mu_arr``)

    Returns an array of shape ``NLayers x NQuad x Nscoeffs``.
    """
    if Nscoeffs == 1:
        s0 = s_poly_coeffs[:, 0:1]  # (NLayers, 1), broadcasts along NQuad
        return G @ (G_inv_mu_inv * (s0 / K))[:, :, None]

    if Nscoeffs == 2:
        s0 = s_poly_coeffs[:, 0:1]  # (NLayers, 1)
        s1 = s_poly_coeffs[:, 1:2]  # (NLayers, 1)
        K_inv = 1 / K
        B = np.stack([G_inv_mu_inv * K_inv * (s0 + s1 * K_inv), G_inv_mu_inv * (s1 * K_inv)], axis=-1)
        return G @ B

    else:  # General case, Nscoeffs >= 3 (also works for Nscoeffs = 1 or 2; the unrolled cases are for speed)
        p = np.arange(Nscoeffs)[:, None]
        q = np.arange(Nscoeffs)[None, :]
        factorials = sc.special.factorial(np.arange(2 * Nscoeffs))
        source_derivs = np.pad(s_poly_coeffs, ((0, 0), (0, Nscoeffs)))[:, p + q] * (factorials[p + q] / factorials[q])

        K_inv_powers = (1 / K)[:, :, None] ** (np.arange(Nscoeffs) + 1)                 # (NLayers, NQuad, p)
        return G @ (G_inv_mu_inv[:, :, None] * (K_inv_powers @ source_derivs))



def _Fourier_error(um_last, cos_last, u):
    """Cauchy / Fourier convergence evaluation for the last Fourier term of the intensity ``u``:
    the largest ratio of that term to the intensity, over the points where the intensity is not negligible.

    Arguments of _Fourier_error
    |    Variable    |         Shape          |
    | -------------- | ---------------------- |
    | ``um_last``    | ``Nmu x Ntau``         | Last Fourier mode of the intensity
    | ``cos_last``   | ``Nphi``               | Cosine of that mode at each azimuthal angle
    | ``u``          | ``Nmu x Ntau x Nphi``  |
    """
    u_abs = np.abs(u)
    return np.max(
        np.divide(
            np.abs(um_last[:, :, None] * cos_last[None, None, :]),
            u_abs,
            out=np.zeros_like(u_abs),
            where=u_abs > 1e-8 * np.max(u_abs),
        )
    )



def _add_random_test_points(umu, phi, utau, tau_BoA, case):
    """Adds the top and bottom (``tau_BoA``) of the atmosphere, 8 random polar angles, 4 random azimuthal angles and
    4 random optical depths to the test points (``umu``, ``phi``, ``utau``) at which our ``*_test`` Jupyter Notebooks
    compare PythonicDISORT against Stamnes' DISORT. The random numbers are seeded by the name of the test ``case``.
    Returns the three arrays, with ``umu`` and ``utau`` in increasing order as Stamnes' DISORT requires.
    REVIEW (test restyle 2026-11-30): new. REVIEW (2026-11-30, evaluation inputs): adds the top and bottom of the
    atmosphere; 8, 4 and 4 random points instead of 4, 2 and 2.

    """
    rng = np.random.default_rng(list(case.encode()))
    utau = np.concatenate([utau, [0, tau_BoA], rng.uniform(0, tau_BoA, 4)])
    # Stamnes' DISORT moves optical depths within 1e-4 of the bottom of the atmosphere to the bottom
    utau[tau_BoA - utau <= 1e-4] = tau_BoA
    return (
        np.sort(np.concatenate([umu, rng.uniform(-1, 1, 8)])),
        np.concatenate([phi, rng.uniform(0, 2 * pi, 4)]),
        np.unique(utau),
    )



def _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu):
    """Pointwise comparisons of PythonicDISORT against Stamnes' DISORT, whose results are in the dictionary
    ``results`` (keys ``utau``, ``phi``, ``umu``, ``flup``, ``rfldn``, ``rfldir``, ``dfdt``, ``uu_nodes`` and ``uu``).
    Used in our PyTests and ``*_test`` Jupyter Notebooks. Pass ``None`` for ``flux_up`` and ``flux_down``,
    ``u`` or ``u_at_mu`` (``interpolate_mu=True``) to skip the fluxes and their tau-derivative, the intensities
    at the quadrature nodes or the intensities at the polar angles ``umu``. The tau-derivative is skipped if
    ``results`` has no ``dfdt``. NaN values of Stamnes' DISORT mark excluded points, which are skipped and counted.
    At each point the tolerance is the larger of ``1e-3`` (fluxes) or ``1e-2`` (the tau-derivative of the net flux,
    as in the tests of Stamnes' DISORT, and intensities) times the value of Stamnes' DISORT and ``min(1e-3, 1e-4 * S)``,
    where ``S`` is the largest absolute value of Stamnes' DISORT among the fluxes (also for their tau-derivative),
    or among the intensities of that set.
    Prints and returns the largest difference divided by the tolerance for each output; the test passes if none exceeds 1.
    REVIEW (test restyle 2026-11-30): replaces the former ``_compare``; see section 6.4 of the Comprehensive Documentation.
    REVIEW (2026-11-30, evaluation inputs): compares the tau-derivative of the net flux (``dfdt``) too.

    """
    groups = []  # Each with its S and {output: (relative tolerance, PythonicDISORT, Stamnes' DISORT)}
    utau = results["utau"]
    if flux_up is not None:
        fluxes = (results["flup"], results["rfldn"], results["rfldir"])
        group = {
            "upward flux": (1e-3, flux_up(utau), results["flup"]),
            "diffuse downward flux": (1e-3, flux_down(utau)[0], results["rfldn"]),
            "direct flux": (1e-3, flux_down(utau)[1], results["rfldir"]),
        }
        if "dfdt" in results:
            # The net flux of Stamnes' DISORT includes the direct beam and is upward minus downward
            group["net flux derivative"] = (1e-2, flux_up(utau, 1) - np.sum(flux_down(utau, 1), axis=0), results["dfdt"])
        groups.append((max(np.max(np.abs(flux)) for flux in fluxes), group))
    if u is not None:
        # Stamnes' DISORT orders the quadrature nodes from smallest to largest
        uu_nodes = results["uu_nodes"]
        groups.append((np.nanmax(np.abs(uu_nodes)), {
            "intensity at the quadrature nodes": (1e-2, u(utau, results["phi"])[np.argsort(mu_arr)], uu_nodes),
        }))
    if u_at_mu is not None:
        uu = results["uu"]
        groups.append((np.nanmax(np.abs(uu)), {
            "intensity at other polar angles": (1e-2, np.reshape(u_at_mu(results["umu"], utau, results["phi"]), uu.shape), uu),
        }))

    diffs = {}
    for S, group in groups:
        threshold = min(1e-3, 1e-4 * S)
        for name, (rtol, ours, theirs) in group.items():
            diff = np.abs(ours - theirs)
            tol = np.maximum(rtol * np.abs(theirs), threshold)
            # The tolerance is zero only where Stamnes' DISORT is zero throughout the group
            ratio = np.divide(diff, tol, out=np.where(diff > 0, np.inf, 0.0), where=tol > 0)
            excluded = np.isnan(theirs)
            diffs[name] = np.max(np.where(excluded, 0, ratio))
            print(f"{name}: max difference / tolerance = {diffs[name]:.2e}"
                  + (f" ({np.count_nonzero(excluded)} values excluded)" if np.any(excluded) else ""))
    return diffs



def _compare_antiderivative(func, tau_arr):
    """The integral of ``func`` over each layer (``tau_arr``: the optical depths of the layer bottoms) from its
    antiderivative (``tau_derivative_order=-1``) against adaptive quadrature with relative accuracy ``1e-12``.
    ``func`` takes ``tau`` and optionally ``tau_derivative_order``. Used in our PyTests.
    Returns the largest difference divided by the tolerance, ``1e-10`` times the largest integral;
    the test passes if it does not exceed 1.
    REVIEW (test restyle 2026-11-30): new.

    """
    tau_arr = np.atleast_1d(tau_arr)
    tops = np.concatenate([[0], np.nextafter(tau_arr[:-1], np.inf)])  # Just inside each layer
    integrals = np.array([func(bottom, -1) - func(top, -1) for top, bottom in zip(tops, tau_arr)])
    refs = np.array([sc.integrate.quad_vec(func, top, bottom, epsabs=0, epsrel=1e-12)[0] for top, bottom in zip(tops, tau_arr)])
    diff, tol = np.max(np.abs(integrals - refs)), 1e-10 * np.max(np.abs(refs))
    return diff / tol if tol > 0 else np.inf if diff > 0 else 0.0  # The tolerance is zero only if every integral is



def _compare_derivative(func, tau):
    """The derivative of ``func`` (``tau_derivative_order=1``) at ``tau`` against fourth-order central finite
    differences with step ``1e-4``, which must not cross a layer boundary.
    ``func`` takes ``tau`` and optionally ``tau_derivative_order``. Used in our PyTests.
    Returns the largest difference divided by the tolerance, ``1e-9`` times the largest derivative;
    the test passes if it does not exceed 1.
    REVIEW (test restyle 2026-11-30): new, from the former ``finite_difference`` of ``D_test.py``.

    """
    h = 1e-4
    finite_difference = (-func(tau + 2 * h) + 8 * func(tau + h) - 8 * func(tau - h) + func(tau - 2 * h)) / (12 * h)
    derivative = func(tau, 1)
    diff, tol = np.max(np.abs(derivative - finite_difference)), 1e-9 * np.max(np.abs(derivative))
    return diff / tol if tol > 0 else np.inf if diff > 0 else 0.0  # The tolerance is zero only if every derivative is



def _plot_TOA_upward_intensity(u_at_mu, mu0, phi0, title):
    """Polar plot of the upward intensity at the top of the atmosphere, from the intensity function ``u_at_mu``
    of ``pydisort`` with ``interpolate_mu=True``, marking ``(phi0, mu0)`` if ``mu0 > 0``.
    Used in our ``*_test`` Jupyter Notebooks.
    REVIEW (test restyle 2026-11-30): new.

    """
    import matplotlib.pyplot as plt  # matplotlib is a dependency of the notebooks only

    mu_plot = np.linspace(0.02, 1, 50)
    phi_plot = np.linspace(0, 2 * pi, 73)
    PHI, MU = np.meshgrid(phi_plot, mu_plot)
    fig, ax = plt.subplots(figsize=(9, 6), subplot_kw={"projection": "polar"})
    _cf = ax.contourf(PHI, MU, u_at_mu(mu_plot, 0, phi_plot), levels=20)
    if mu0 > 0:
        ax.plot(phi0, mu0, "o", color="red", label=r"$(\phi_0, \mu_0)$")
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    ax.set_rlim(1.0, 0.0)
    ax.set_xlabel(r"$\phi$")
    ax.text(1, 0.75, r"$\mu$", transform=ax.transAxes, rotation=0, ha="center", va="center")
    fig.colorbar(_cf, ax=ax, pad=0.10)
    ax.set_title(title)
    plt.show()



def _plot_intensity_against_mu(u_at_mu, tau, phi, umu, uu, title):
    """The intensity at the optical depth ``tau`` against the polar angle, at each azimuthal angle of ``phi``,
    from the intensity function ``u_at_mu`` of ``pydisort`` with ``interpolate_mu=True``, and that of
    Stamnes' DISORT ``uu`` (axes: ``umu``, ``phi``) at the polar angles ``umu``.
    Used in our ``*_test`` Jupyter Notebooks.
    REVIEW (test restyle 2026-11-30): new, from the former ``plot_intensity`` of ``IotS_test.ipynb``.

    """
    import matplotlib.pyplot as plt  # matplotlib is a dependency of the notebooks only

    mu_plot = np.concatenate([-np.linspace(1, 0.01, 100), np.linspace(0.01, 1, 100)])
    values = u_at_mu(mu_plot, tau, phi)
    fig, ax = plt.subplots(figsize=(9, 5))
    for j in range(phi.size):
        ax.plot(mu_plot, values[:, j], color=f"C{j}", label=rf"$\phi = {phi[j]:.3g}$")
        ax.plot(umu, uu[:, j], "o", color=f"C{j}", fillstyle="none")
    ax.plot([], [], "ko", fillstyle="none", label="Stamnes' DISORT")
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel("Intensity")
    ax.set_title(title + rf" at $\tau = {tau:.3g}$")
    ax.legend()
    plt.show()
