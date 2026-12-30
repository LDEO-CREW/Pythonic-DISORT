[![Run PyTests](https://github.com/LDEO-CREW/Pythonic-DISORT/actions/workflows/continuous_integration.yml/badge.svg)](https://github.com/LDEO-CREW/Pythonic-DISORT/actions/workflows/continuous_integration.yml)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.06442/status.svg)](https://doi.org/10.21105/joss.06442)

**Version 2 changelog:** https://github.com/LDEO-CREW/Pythonic-DISORT/releases/tag/v2.0.1

# Introduction
The PythonicDISORT package is a Discrete Ordinates Solver for the (1D) Radiative Transfer Equation 
in a plane-parallel, horizontally homogeneous atmosphere, with optional pseudo-spherical correction for a low sun.
It is coded entirely in Python 3 and is a re-implementation rather than a wrapper.

**As of v2.0, PythonicDISORT computes intensities at one-third to two-thirds the speed of FORTRAN DISORT
for typical problems (16 to 32 streams, 10 to 50 layers) while being NumPy and SciPy only**.
PythonicDISORT is intended to be easier to install, use, and modify than FORTRAN-based Discrete Ordinates Solvers.

PythonicDISORT is based on Stamnes' FORTRAN DISORT (see References, in particular [2, 3, 8]),
and as of v2.0, PythonicDISORT has every feature except for delta-M+ (omitted in favor of NT corrections).
In addition, we added a subroutine to compute actinic fluxes to satisfy a user request, added plotting functions,
added analytic differentiation and integration with respect to optical depth, and improved on FORTRAN DISORT's handling of singularities.
Further feature requests as well as feedback are welcome.

You may contact me, Dion, through dh3065@columbia.edu.

The **GitHub repository** is https://github.com/LDEO-CREW/Pythonic-DISORT.

Accompanying Journal of Open Source Software paper: https://joss.theoj.org/papers/10.21105/joss.06442. **Please cite this paper if you use PythonicDISORT**.

# Documentation
https://pythonic-disort.readthedocs.io/en/latest/

Also see the accompanying Jupyter Notebook `Pythonic-DISORT.ipynb` in the `docs` directory
of our GitHub repository.
This Jupyter Notebook provides comprehensive documentation, suggested inputs, explanations, 
mathematical derivations and verification tests.

It is highly recommended that new users read the non-optional parts of sections 1 and 2. *Usage warning:* although `f_arr`, `NT_cor` and `radii_arr` are operationally important, they are disabled by default, and enabling them results in counter-intuitive behavior like the integral of the intensity not exactly equaling the flux.

## PyTest and examples of how to use PythonicDISORT

Not only are there verification tests in `Pythonic-DISORT.ipynb`, 
most of the test problems in Stamnes' `disotest.f90` (download DISORT 4.0.99 from http://www.rtatmocn.com/disort/) have been recreated and even enhanced.
In these tests, the solutions from PythonicDISORT are compared against solutions 
from a F2PY-wrapped Stamnes' DISORT (version 4.0.99; wrapper inspired by https://github.com/kconnour/pyRT_DISORT). With PyTest installed, execute the console command `pytest` 
in the `pydisotest` directory to run these tests. The `pydisotest` directory also contains Jupyter Notebooks to show the implementation of each test.
These notebooks double up as examples of how to use PythonicDISORT. The tests which have been implemented are:

* Test Problem 1: Isotropic Scattering
* Test Problem 2: Rayleigh Scattering, Beam Source
* Test Problem 3: Henyey-Greenstein Scattering
* Test Problem 4: Haze-L Scattering, Beam Source
* Test Problem 5: Cloud C.1 Scattering, Beam Source
* Test Problem 6: No Scattering, Increasingly Complex Sources (relevant for modeling longwave radiation)
* Test Problem 7: Absorption + Scattering + All Possible Sources, Lambertian and Hapke Surface Reflectivities (one layer)
* Test Problem 8: Absorbing / Isotropic-Scattering Medium (multiple layers)
* Test Problem 9: General Emitting / Absorbing / Scattering Medium (multiple layers)
* Test Problem 15: Multi-Layers and BDRFs
* Test Problem PS: Pseudo-spherical correction
* Test Problem IotS: Intensity at arbitrary polar angles

(no corresponding Jupyter Notebook)
* Test Problem 11: Single-Layer vs. Multiple Layers
* Test Problem I: Antiderivative / integration functionality
* Test Problem D: Derivative functionality
* Test Problem NT: NT corrections, at the quadrature nodes and at arbitrary polar angles
* Whether the outputs solve the radiative transfer equation with its boundary conditions
* Fourier modes, input handling and subroutines

# Installation

* From PyPI: `pip install PythonicDISORT`
* From Conda-Forge: `conda install -c conda-forge pythonicdisort` or `mamba install -c conda-forge pythonicdisort`
* By cloning repository: `pip install .` in the `Pythonic-DISORT` directory; `pip install -r all_optional_dependencies.txt` to install all optional dependencies (see *Requirements to run PythonicDISORT*)

## Requirements to run PythonicDISORT
* Python 3.10+
* `numpy >= 1.24.4`
* `scipy >= 1.15.0`
* (OPTIONAL) `pytest >= 6.2.5` (Required to use the command `pytest`, see *PyTest and examples of how to use PythonicDISORT*)
* (OPTIONAL) `matplotlib >= 3.6.0` (Required to use the plotting functions `plot_heating_rate`, `plot_intensity_against_mu` and `plot_TOA_upward_intensity` in `PythonicDISORT.subroutines`)

## (OPTIONAL) Additional requirements to run the Jupyter Notebook
* `jupyter > 1.0.0`
* `notebook > 6.5.2`
* `matplotlib >= 3.6.0`

In addition, a F2PY-wrapped Stamnes' DISORT or equivalent (https://github.com/kconnour/pyRT_DISORT may work) 
is required to properly run the last section (section 6).

## Compatibility

The PythonicDISORT package should be system agnostic given its minimal dependencies and pure Python code.
Everything in the repository was built and tested on Windows 11. It is written and tuned for double-precision.

**Known issue:** if SciPy uses Intel MKL 2024.2.x (check with `conda list mkl`), Python may crash
when `NQuad >= 44` and `NLayers >= use_banded_solver_NLayers` (default 5).
This is a bug in MKL's banded solver `dgbsv`, which PythonicDISORT calls through SciPy, and we observed it on Windows 11 with an AMD CPU.
To avoid it, either set the environment variable `MKL_CBWR=COMPATIBLE` before starting Python
(for a conda environment: `conda env config vars set MKL_CBWR=COMPATIBLE`, then reactivate),
or install an unaffected MKL version (2024.1.0 and 2025.3.0 worked in our tests) or OpenBLAS.

# Acknowledgements

I acknowledge funding from NSF through the Learning the Earth with Artificial intelligence and Physics (LEAP) 
Science and Technology Center (STC) (Award #2019625) under which this package was initially created.

# References
1) S. Chandrasekhar. 1960. *Radiative Transfer.*

2) Knut Stamnes and S-Chee Tsay and Warren Wiscombe and Kolf Jayaweera. 1988. *Numerically stable algorithm for discrete-ordinate-method radiative transfer in multiple scattering and emitting layered media.* http://opg.optica.org/ao/abstract.cfm?URI=ao-27-12-2502.

3) Stamnes, S.. 1999. *LLLab disort website.* http://www.rtatmocn.com/disort/.

4) Knut Stamnes and Paul Conklin. 1984. *A new multi-layer discrete ordinate approach to radiative transfer in vertically inhomogeneous atmospheres.* https://www.sciencedirect.com/science/article/pii/0022407384900311.

5) W. J. Wiscombe. 1977. *The Delta–M Method: Rapid Yet Accurate Radiative Flux Calculations for Strongly Asymmetric Phase Functions.* https://journals.ametsoc.org/view/journals/atsc/34/9/1520-0469_1977_034_1408_tdmrya_2_0_co_2.xml.

6) J. H. Joseph and W. J. Wiscombe and J. A. Weinman. 1976. *The Delta-Eddington Approximation for Radiative Flux Transfer.* https://journals.ametsoc.org/view/journals/atsc/33/12/1520-0469_1976_033_2452_tdeafr_2_0_co_2.xml.

7) Sykes, J. B.. 1951. *Approximate Integration of the Equation of Transfer.* https://doi.org/10.1093/mnras/111.4.377.

8) Stamnes, Knut and Tsay, Si-Chee and Wiscombe, Warren and Laszlo, Istvan and Einaudi, Franco. 2000. *General Purpose Fortran Program for Discrete-Ordinate-Method Radiative Transfer in Scattering and Emitting Layered Media: An Update of DISORT.*

9) Z. Lin and S. Stamnes and Z. Jin and I. Laszlo and S.-C. Tsay and W.J. Wiscombe and K. Stamnes. 2015. *Improved discrete ordinate solutions in the presence of an anisotropically reflecting lower boundary: Upgrades of the DISORT computational tool.* https://www.sciencedirect.com/science/article/pii/S0022407315000679.

10) Knut Stamnes. 1982. *On the computation of angular distributions of radiation in planetary atmospheres.* https://www.sciencedirect.com/science/article/pii/0022407382900966.

11) T. Nakajima and M. Tanaka. 1988. *Algorithms for radiative intensity calculations in moderately thick atmospheres using a truncation approximation.* https://www.sciencedirect.com/science/article/pii/0022407388900313.

12) Connour, Kyle and Wolff, Michael. 2020. *pyRT_DISORT: A pre-processing front-end to help make DISORT simulations easier in Python.* https://github.com/kconnour/pyRT_DISORT.

13) Arne Dahlback and Knut Stamnes. 1991. *A new spherical model for computing the radiation field available for photolysis and heating at twilight.* https://doi.org/10.1016/0032-0633(91)90061-E.

14) Xianqiang He and Knut Stamnes and Yan Bai and Wei Li and Difeng Wang. 2018. *Effects of Earth curvature on atmospheric correction for ocean color remote sensing.* https://doi.org/10.1016/j.rse.2018.02.042.

15) Trefethen, L. N.. 1996. *Finite difference and spectral methods for ordinary and partial differential equations.* https://people.maths.ox.ac.uk/trefethen/pdetext.html.

