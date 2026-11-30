#!/usr/bin/env python
# coding: utf-8

# In[3]:


import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

# -----------------------------
# Physical parameters
# -----------------------------
alpha = 1e-5       # thermal diffusivity, m^2/s
Ti = 20.0          # initial temperature, deg C
Tinf = 200.0       # surface temperature, deg C



# -----------------------------
# Find suitable x_max
# -----------------------------

t_max = 2.0
tolerance = 0.5       # percentage

x_values = np.linspace(0.001, 0.05, 10000)

T_values = Tinf + (Ti - Tinf) * erf(
    x_values / (2 * np.sqrt(alpha * t_max))
)

error_percent = np.abs(T_values - Ti) / Ti * 100

# Find first x where error is below tolerance
index = np.where(error_percent < tolerance)[0][0]

x_max = x_values[index]

print("Chosen x_max =", x_max, "m")
print("Temperature at x_max =", T_values[index], "deg C")
print("Percentage difference =", error_percent[index], "%")


# In[4]:


import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

# -----------------------------
# Physical parameters
# -----------------------------
alpha = 1e-5       # thermal diffusivity, m^2/s
Ti = 20.0          # initial temperature, deg C
Tinf = 200.0       # surface temperature, deg C

# -----------------------------
# Computational domain
# -----------------------------
t_max = 2.0        # maximum time, s
x_max = 0.022      # domain length, m
dx = 0.0001        # grid spacing, m

# Grid
x = np.arange(0, x_max + dx, dx)
Nx = len(x)

print("Number of grid points =", Nx)
print("dx =", dx, "m")
print("x_max =", x_max, "m")


# -----------------------------
# Analytical solution
# -----------------------------
def analytical_solution(x, t):
    T = Tinf + (Ti - Tinf) * erf(
        x / (2 * np.sqrt(alpha * t))
    )
    return T


T_at_xmax = analytical_solution(x_max, t_max)

print("Temperature at x_max at t_max =",
      T_at_xmax, "deg C")


# Temperature at required locations at t = 2 s
locations = np.array([0.0005, 0.001, 0.002, 0.004])

T_exact = analytical_solution(locations, 2.0)

for i in range(len(locations)):
    print(locations[i] * 1000, "mm :",
          T_exact[i], "deg C")


# -----------------------------
# FTCS solver
# -----------------------------
def ftcs(dt):

    Fo = alpha * dt / dx**2

    T = np.ones(Nx) * Ti
    T[0] = Tinf

    Nt = round(t_max / dt)

    # Adjust dt so that final time is exactly 2 s
    dt = t_max / Nt
    Fo = alpha * dt / dx**2

    for n in range(Nt):

        T_new = T.copy()

        for i in range(1, Nx - 1):

            T_new[i] = T[i] + Fo * (
                T[i+1] - 2*T[i] + T[i-1]
            )

        # Boundary conditions
        T_new[0] = Tinf
        T_new[-1] = Ti

        T = T_new

    return T, Fo


# -----------------------------
# Test FTCS
# -----------------------------
Fo_test = 0.49
dt_test = Fo_test * dx**2 / alpha

T_ftcs, Fo_actual = ftcs(dt_test)

print("\nFTCS")
print("Fourier number =", Fo_actual)
print("Time step =", dt_test, "s")


# -----------------------------
# Compare FTCS with analytical solution
# -----------------------------
T_exact = analytical_solution(locations, t_max)

indices = (locations / dx).astype(int)

T_num = T_ftcs[indices]

error = np.abs(T_num - T_exact)

percentage_error = (
    error / np.abs(T_exact - Ti) * 100
)

print("\nFTCS vs Analytical at t =", t_max, "s")
print("x (mm)    Exact (C)    FTCS (C)    Error (C)    Error (%)")

for i in range(len(locations)):
    print(f"{locations[i]*1000:5.1f}     "
          f"{T_exact[i]:12.8f}   "
          f"{T_num[i]:12.8f}   "
          f"{error[i]:12.8f}   "
          f"{percentage_error[i]:12.8f}")


# -----------------------------
# FTCS stability test
# -----------------------------
Fo_values = [0.49, 0.50, 0.51]

for Fo_test in Fo_values:

    dt_test = Fo_test * dx**2 / alpha

    T_test, Fo_actual = ftcs(dt_test)

    print("\nFo =", Fo_actual)
    print("dt =", dt_test, "s")
    print("Minimum temperature =",
          np.min(T_test), "deg C")
    print("Maximum temperature =",
          np.max(T_test), "deg C")


# -----------------------------
# BTCS solver
# -----------------------------
def btcs(dt):

    Fo = alpha * dt / dx**2

    T = np.ones(Nx) * Ti
    T[0] = Tinf

    Nt = round(t_max / dt)

    # Adjust dt so that final time is exactly 2 s
    dt = t_max / Nt
    Fo = alpha * dt / dx**2

    N = Nx - 2

    A = np.zeros((N, N))

    for i in range(N):

        A[i, i] = 1 + 2*Fo

        if i > 0:
            A[i, i-1] = -Fo

        if i < N-1:
            A[i, i+1] = -Fo

    for n in range(Nt):

        b = T[1:-1].copy()

        b[0] += Fo * Tinf
        b[-1] += Fo * Ti

        T[1:-1] = np.linalg.solve(A, b)

        T[0] = Tinf
        T[-1] = Ti

    return T, Fo


# -----------------------------
# Test BTCS
# -----------------------------
Fo_test = 0.49
dt_test = Fo_test * dx**2 / alpha

T_btcs, Fo_btcs = btcs(dt_test)

print("\nBTCS")
print("Fourier number =", Fo_btcs)
print("Time step =", dt_test, "s")
print("Minimum temperature =",
      np.min(T_btcs), "deg C")
print("Maximum temperature =",
      np.max(T_btcs), "deg C")


# -----------------------------
# BTCS vs analytical solution
# -----------------------------
T_exact = analytical_solution(locations, t_max)

T_num = T_btcs[indices]

error = np.abs(T_num - T_exact)

percentage_error = (
    error / np.abs(T_exact - Ti) * 100
)

print("\nBTCS vs Analytical at t =", t_max, "s")
print("x (mm)    Exact (C)    BTCS (C)    Error (C)    Error (%)")

for i in range(len(locations)):
    print(f"{locations[i]*1000:5.1f}     "
          f"{T_exact[i]:12.8f}   "
          f"{T_num[i]:12.8f}   "
          f"{error[i]:12.8f}   "
          f"{percentage_error[i]:12.8f}")


# -----------------------------
# Crank-Nicolson solver
# -----------------------------
def crank_nicolson(dt):

    Fo = alpha * dt / dx**2

    T = np.ones(Nx) * Ti
    T[0] = Tinf

    Nt = round(t_max / dt)

    # Adjust dt so that final time is exactly 2 s
    dt = t_max / Nt
    Fo = alpha * dt / dx**2

    N = Nx - 2

    A = np.zeros((N, N))
    B = np.zeros((N, N))

    for i in range(N):

        A[i, i] = 1 + Fo
        B[i, i] = 1 - Fo

        if i > 0:
            A[i, i-1] = -Fo / 2
            B[i, i-1] = Fo / 2

        if i < N-1:
            A[i, i+1] = -Fo / 2
            B[i, i+1] = Fo / 2

    for n in range(Nt):

        b = B @ T[1:-1]

        b[0] += Fo * Tinf
        b[-1] += Fo * Ti

        T[1:-1] = np.linalg.solve(A, b)

        T[0] = Tinf
        T[-1] = Ti

    return T, Fo


# -----------------------------
# Test Crank-Nicolson
# -----------------------------
Fo_test = 0.49
dt_test = Fo_test * dx**2 / alpha

T_cn, Fo_cn = crank_nicolson(dt_test)

print("\nCrank-Nicolson")
print("Fourier number =", Fo_cn)
print("Time step =", dt_test, "s")
print("Minimum temperature =",
      np.min(T_cn), "deg C")
print("Maximum temperature =",
      np.max(T_cn), "deg C")


# -----------------------------
# CN vs analytical solution
# -----------------------------
T_exact = analytical_solution(locations, t_max)

T_num = T_cn[indices]

error = np.abs(T_num - T_exact)

percentage_error = (
    error / np.abs(T_exact - Ti) * 100
)

print("\nCrank-Nicolson vs Analytical at t =", t_max, "s")
print("x (mm)    Exact (C)    CN (C)    Error (C)    Error (%)")

for i in range(len(locations)):
    print(f"{locations[i]*1000:5.1f}     "
          f"{T_exact[i]:12.8f}   "
          f"{T_num[i]:12.8f}   "
          f"{error[i]:12.8f}   "
          f"{percentage_error[i]:12.8f}")


# In[9]:


# -----------------------------
# Accuracy vs time-step size
# -----------------------------

Fo_values = [0.40, 0.20, 0.10, 0.05]

# Arrays to store results
dt_values = []
FTCS_errors = []
BTCS_errors = []
CN_errors = []

print("\nAccuracy study")
print("Fo       dt (s)       FTCS error    BTCS error    CN error")

for Fo_test in Fo_values:

    # Calculate time step from Fourier number
    dt_test = Fo_test * dx**2 / alpha

    # Run all three schemes
    T_ftcs, Fo_ftcs = ftcs(dt_test)
    T_btcs, Fo_btcs = btcs(dt_test)
    T_cn, Fo_cn = crank_nicolson(dt_test)

    # Analytical solution at t = 2 s
    T_exact = analytical_solution(locations, t_max)

    # Numerical temperatures at x = 0.5, 1, 2 and 4 mm
    FTCS_values = T_ftcs[indices]
    BTCS_values = T_btcs[indices]
    CN_values = T_cn[indices]

    # Maximum absolute error
    error_ftcs = np.max(np.abs(FTCS_values - T_exact))
    error_btcs = np.max(np.abs(BTCS_values - T_exact))
    error_cn = np.max(np.abs(CN_values - T_exact))

    # Store values for plotting
    dt_values.append(dt_test)
    FTCS_errors.append(error_ftcs)
    BTCS_errors.append(error_btcs)
    CN_errors.append(error_cn)

    print(f"{Fo_ftcs:.3f}    {dt_test:.6f}    "
          f"{error_ftcs:.8f}    "
          f"{error_btcs:.8f}    "
          f"{error_cn:.8f}")


# Convert lists to arrays
dt_values = np.array(dt_values)
FTCS_errors = np.array(FTCS_errors)
BTCS_errors = np.array(BTCS_errors)
CN_errors = np.array(CN_errors)


# -----------------------------
# Error vs time step plot
# -----------------------------

plt.figure()

plt.loglog(dt_values, FTCS_errors, 'o-', label='FTCS')
plt.loglog(dt_values, BTCS_errors, 's-', label='BTCS')
plt.loglog(dt_values, CN_errors, '^-', label='Crank-Nicolson')

plt.xlabel("Time step, Δt (s)")
plt.ylabel("Maximum absolute error (°C)")
plt.title("Error vs Time Step")

plt.grid(True, which="both")
plt.legend()

plt.show()


# In[10]:


# ============================================================
# MULTI-TIME ERROR COMPARISON
# ============================================================

times = [0.25, 0.5, 1.0, 2.0]

Fo_test = 0.4
dt_test = Fo_test * dx**2 / alpha

print("\nMulti-time error comparison")
print("Fo =", Fo_test)
print("dt =", dt_test, "s")

print("\nTime (s)    FTCS error    BTCS error    CN error")

for time in times:

    # Temporarily use the required final time
    t_original = t_max
    t_max = time

    # Run all three schemes
    T_ftcs, Fo_ftcs = ftcs(dt_test)
    T_btcs, Fo_btcs = btcs(dt_test)
    T_cn, Fo_cn = crank_nicolson(dt_test)

    # Analytical solution
    T_exact_time = analytical_solution(locations, time)

    # Numerical values
    FTCS_values = T_ftcs[indices]
    BTCS_values = T_btcs[indices]
    CN_values = T_cn[indices]

    # Maximum absolute error
    error_ftcs = np.max(np.abs(FTCS_values - T_exact_time))
    error_btcs = np.max(np.abs(BTCS_values - T_exact_time))
    error_cn = np.max(np.abs(CN_values - T_exact_time))

    print(f"{time:7.2f}     "
          f"{error_ftcs:12.8f}   "
          f"{error_btcs:12.8f}   "
          f"{error_cn:12.8f}")

    # Restore original final time
    t_max = t_original


# In[6]:


# ============================================================
# COMPUTATIONAL COST COMPARISON
# ============================================================

import time

Fo_cost = 0.4
dt_cost = Fo_cost * dx**2 / alpha

print("\nComputational cost comparison")
print("Target time =", t_max, "s")
print("Fourier number =", Fo_cost)
print("Time step =", dt_cost, "s")

# FTCS
start = time.perf_counter()
T_ftcs, Fo_ftcs = ftcs(dt_cost)
time_ftcs = time.perf_counter() - start

# BTCS
start = time.perf_counter()
T_btcs, Fo_btcs = btcs(dt_cost)
time_btcs = time.perf_counter() - start

# Crank-Nicolson
start = time.perf_counter()
T_cn, Fo_cn = crank_nicolson(dt_cost)
time_cn = time.perf_counter() - start

# Number of time steps
Nt = round(t_max / dt_cost)

print("\nScheme          Time steps     Wall-clock time (s)")

print(f"FTCS            {Nt:8d}       {time_ftcs:.6f}")
print(f"BTCS            {Nt:8d}       {time_btcs:.6f}")
print(f"Crank-Nicolson  {Nt:8d}       {time_cn:.6f}")


# In[15]:


# ============================================================
# NON-UNIFORM GRID
# ============================================================

N_nonuniform = Nx

p = 1.25

x_nu = x_max * (
    np.arange(N_nonuniform) / (N_nonuniform - 1)
)**p

dx_nu = np.diff(x_nu)

print("\nRevised non-uniform grid")
print("Number of grid points =", N_nonuniform)
print("x_max =", x_max, "m")
print("Clustering parameter p =", p)

print("Minimum dx =", np.min(dx_nu), "m")
print("Maximum dx =", np.max(dx_nu), "m")

print("\nFirst 5 grid spacings:")
print(dx_nu[:5])

print("\nLast 5 grid spacings:")
print(dx_nu[-5:])


# In[12]:


# ============================================================
# FTCS ON REVISED NON-UNIFORM GRID
# ============================================================

def ftcs_nonuniform(dt):

    T = np.ones(N_nonuniform) * Ti
    T[0] = Tinf
    T[-1] = Ti

    Nt = round(t_max / dt)

    # Adjust dt so final time is exactly t_max
    dt = t_max / Nt

    for n in range(Nt):

        T_new = T.copy()

        for i in range(1, N_nonuniform - 1):

            dx_w = x_nu[i] - x_nu[i-1]
            dx_e = x_nu[i+1] - x_nu[i]

            T_new[i] = T[i] + (
                2 * alpha * dt / (dx_w + dx_e)
            ) * (
                (T[i+1] - T[i]) / dx_e
                -
                (T[i] - T[i-1]) / dx_w
            )

        T_new[0] = Tinf
        T_new[-1] = Ti

        T = T_new

    return T, dt


# -----------------------------
# Test
# -----------------------------

Fo_test = 0.4

dx_min = np.min(np.diff(x_nu))

dt_test = Fo_test * dx_min**2 / alpha

T_nu_ftcs, dt_nu_ftcs = ftcs_nonuniform(dt_test)

print("\nNon-uniform FTCS")
print("Minimum dx =", dx_min, "m")
print("Time step =", dt_nu_ftcs, "s")
print("Number of time steps =", round(t_max / dt_nu_ftcs))
print("Minimum temperature =", np.min(T_nu_ftcs), "deg C")
print("Maximum temperature =", np.max(T_nu_ftcs), "deg C")


# In[7]:


# ============================================================
# NON-UNIFORM FTCS vs ANALYTICAL SOLUTION
# ============================================================

# Required locations
locations_nu = np.array([0.0005, 0.001, 0.002, 0.004])

# Analytical solution
T_exact_nu = analytical_solution(locations_nu, t_max)

# Interpolate numerical solution because locations
# do not necessarily lie exactly on the non-uniform grid
T_num_nu = np.interp(locations_nu, x_nu, T_nu_ftcs)

# Absolute error
error_nu = np.abs(T_num_nu - T_exact_nu)

print("\nNon-uniform FTCS vs Analytical")
print("x (mm)    Exact (C)    FTCS (C)    Error (C)")

for i in range(len(locations_nu)):
    print(f"{locations_nu[i]*1000:5.1f}     "
          f"{T_exact_nu[i]:12.8f}   "
          f"{T_num_nu[i]:12.8f}   "
          f"{error_nu[i]:12.8f}")

print("\nMaximum error =", np.max(error_nu), "deg C")


# In[13]:


# ============================================================
# PART (d): EARLY-TIME ACCURACY COMPARISON
# ============================================================

t_early = 0.1  # early time, s

locations_early = np.array([0.0005, 0.001, 0.002, 0.004])

# ------------------------------------------------------------
# Analytical solution
# ------------------------------------------------------------

T_exact_early = analytical_solution(
    locations_early,
    t_early
)


# ------------------------------------------------------------
# Uniform-grid FTCS at early time
# ------------------------------------------------------------

def ftcs_uniform_early(dt, final_time):

    Fo = alpha * dt / dx**2

    T = np.ones(Nx) * Ti
    T[0] = Tinf
    T[-1] = Ti

    Nt = round(final_time / dt)

    dt = final_time / Nt
    Fo = alpha * dt / dx**2

    for n in range(Nt):

        T_new = T.copy()

        T_new[1:-1] = T[1:-1] + Fo * (
            T[2:] - 2*T[1:-1] + T[:-2]
        )

        T_new[0] = Tinf
        T_new[-1] = Ti

        T = T_new

    return T


Fo_early = 0.4

dt_uniform_early = (
    Fo_early * dx**2 / alpha
)

T_uniform_early = ftcs_uniform_early(
    dt_uniform_early,
    t_early
)

T_uniform_values = np.interp(
    locations_early,
    x,
    T_uniform_early
)

error_uniform = np.abs(
    T_uniform_values - T_exact_early
)


# ------------------------------------------------------------
# Non-uniform FTCS at early time
# ------------------------------------------------------------

def ftcs_nonuniform_early(dt, final_time):

    T = np.ones(N_nonuniform) * Ti
    T[0] = Tinf
    T[-1] = Ti

    Nt = round(final_time / dt)

    dt = final_time / Nt

    for n in range(Nt):

        T_new = T.copy()

        for i in range(1, N_nonuniform - 1):

            dx_w = x_nu[i] - x_nu[i-1]
            dx_e = x_nu[i+1] - x_nu[i]

            T_new[i] = T[i] + (
                2 * alpha * dt / (dx_w + dx_e)
            ) * (
                (T[i+1] - T[i]) / dx_e
                -
                (T[i] - T[i-1]) / dx_w
            )

        T_new[0] = Tinf
        T_new[-1] = Ti

        T = T_new

    return T, dt


dx_min = np.min(np.diff(x_nu))

dt_nu_early = (
    Fo_early * dx_min**2 / alpha
)

T_nu_early, dt_nu_actual = ftcs_nonuniform_early(
    dt_nu_early,
    t_early
)

T_nu_values = np.interp(
    locations_early,
    x_nu,
    T_nu_early
)

error_nu = np.abs(
    T_nu_values - T_exact_early
)


# ------------------------------------------------------------
# Improvement
# ------------------------------------------------------------

improvement = (
    (error_uniform - error_nu)
    / error_uniform
) * 100


# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

print("\nEarly-time accuracy comparison")
print("t =", t_early, "s")
print("Uniform-grid dt =", dt_uniform_early, "s")
print("Non-uniform-grid dt =", dt_nu_actual, "s")

print("\nx(mm)   Exact(C)   Uniform Error   Non-uniform Error   Improvement(%)")

for i in range(len(locations_early)):

    print(
        f"{locations_early[i]*1000:4.1f}    "
        f"{T_exact_early[i]:10.6f}    "
        f"{error_uniform[i]:12.8f}    "
        f"{error_nu[i]:15.8f}    "
        f"{improvement[i]:12.2f}"
    )

print("\nMaximum uniform-grid error =",
      np.max(error_uniform), "deg C")

print("Maximum non-uniform-grid error =",
      np.max(error_nu), "deg C")

print("Average improvement =",
      np.mean(improvement), "%")


# In[5]:


# ============================================================
# TEMPERATURE PROFILES AT DIFFERENT TIMES
# ============================================================

times = [0.1, 0.5, 1.0, 2.0]

x_plot = np.linspace(0, x_max, 300)

plt.figure()

for t in times:
    T_plot = analytical_solution(x_plot, t)
    plt.plot(x_plot * 1000, T_plot, label=f"t = {t} s")

plt.xlabel("Distance from surface, x (mm)")
plt.ylabel("Temperature (°C)")
plt.title("Temperature profiles at different times")

plt.grid(True)
plt.legend()

plt.show()

