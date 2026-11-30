# 1D Transient Heat Conduction in a Semi-Infinite Solid

## Overview
This project studies one-dimensional transient heat conduction in a semi-infinite solid subjected to a sudden change in surface temperature.

The analytical solution is used to calculate and visualize temperature distributions at different time instants.

## Problem Description
The solid is initially at a uniform temperature. At time t = 0, its surface temperature is suddenly increased and maintained at a constant value.

## Physical Parameters
- Thermal diffusivity: alpha = 1.0 × 10⁻⁵ m²/s
- Initial temperature: Ti = 20°C
- Surface temperature: T∞ = 200°C

## Analytical Solution

The temperature distribution is calculated using the error-function solution:

T(x,t) = T∞ + (Ti - T∞) × erf[x / (2√(alpha × t))]

## Results

Temperature profiles are plotted at:
- t = 0.1 s
- t = 0.5 s
- t = 1.0 s
- t = 2.0 s

The plots illustrate how thermal penetration into the solid increases with time.

## Tools Used
- Python
- NumPy
- Matplotlib
- SciPy

![Temperature Profiles](TemperatureProfiles.png)
