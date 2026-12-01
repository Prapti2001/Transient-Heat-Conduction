# 1D Transient Heat Conduction

Numerical and analytical study of one-dimensional transient heat conduction in a semi-infinite solid using explicit, implicit and Crank–Nicolson finite difference schemes.

## Problem Description

The problem considers transient heat conduction in a semi-infinite solid initially at a uniform temperature, subjected to a sudden change in surface temperature.

The governing equation is:

\[
\frac{\partial T}{\partial t}
=
\alpha \frac{\partial^2 T}{\partial x^2}
\]

The analytical solution is obtained using the error function.

## Numerical Methods

Three finite difference schemes were implemented:

- FTCS (Explicit)
- BTCS (Fully Implicit)
- Crank–Nicolson

## Analysis and Validation

- Computational domain selection based on a temperature tolerance
- Stability analysis of the FTCS scheme
- Comparison of numerical solutions with the analytical solution
- Accuracy analysis for different time-step sizes
- Error comparison at multiple time instants
- Computational cost comparison of all three schemes
- Implementation of a non-uniform spatial grid
- Early-time accuracy comparison between uniform and non-uniform grids

## Results

Temperature profiles at different time instants are plotted using the analytical solution.

## Tools and Libraries

Python, NumPy, Matplotlib, SciPy


![Temperature Profiles](TemperatureProfiles.png)
