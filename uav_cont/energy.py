"""Rotary-wing speed-dependent propulsion power model calibrated to M4E/M3E specs.

Based on Zeng, Xu & Zhang (IEEE TWC 2019) rotary-wing propulsion power:
    P(v) = P0 * (1 + 3*v^2 / U_tip^2)
         + Pi * (sqrt(1 + v^4 / (4*v0^4)) - v^2 / (2*v0^2))^(1/2)
         + 0.5 * d0 * rho * s * A * v^3

We fix physical aerodynamic shape parameters (U_tip, v0, P0/Pi split) and calibrate
the parasite drag coefficient c_drag per DroneSpec so that:
    - P(0)  == spec.hover_power_w
    - P(20) == spec.cruise_power_20ms_w
guaranteeing exact endpoint compatibility with Week 1 (uav92) frozen parameters.
"""
import math
from functools import lru_cache
import numpy as np
from .config import DT_S, V_MAX_MS, BASE_LAND_RADIUS_M

# Standard rotary-wing aerodynamic shape constants
_U_TIP = 120.0   # Rotor blade tip speed (m/s)
_V0 = 4.03       # Mean rotor induced velocity in hover (m/s)
_P0_RATIO = 0.45 # Blade profile power fraction of hover power (P0 + Pi = P_hover)


@lru_cache(maxsize=8)
def _calibrated_params(hover_w: float, cruise20_w: float):
    p0 = hover_w * _P0_RATIO
    pi = hover_w * (1.0 - _P0_RATIO)
    v = 20.0
    p_profile_20 = p0 * (1.0 + 3.0 * (v * v) / (_U_TIP * _U_TIP))
    p_induced_20 = pi * math.sqrt(math.sqrt(1.0 + (v ** 4) / (4.0 * (_V0 ** 4))) - (v * v) / (2.0 * _V0 * _V0))
    c_drag = max(0.0, (cruise20_w - p_profile_20 - p_induced_20) / (v ** 3))
    return p0, pi, c_drag


def flight_power_w(spec, speed_ms: float) -> float:
    """Instantaneous propulsion power (W) at horizontal speed v (m/s)."""
    v = max(0.0, float(speed_ms))
    p0, pi, c_drag = _calibrated_params(spec.hover_power_w, spec.cruise_power_20ms_w)
    p_profile = p0 * (1.0 + 3.0 * (v * v) / (_U_TIP * _U_TIP))
    p_induced = pi * math.sqrt(math.sqrt(1.0 + (v ** 4) / (4.0 * (_V0 ** 4))) - (v * v) / (2.0 * _V0 * _V0))
    p_parasite = c_drag * (v ** 3)
    return float(p_profile + p_induced + p_parasite)


@lru_cache(maxsize=8)
def optimal_cruise_energy_per_m(hover_w: float, cruise20_w: float, v_max: float = V_MAX_MS):
    """Minimum propulsion energy per metre (J/m) and corresponding optimal speed (m/s)."""
    vs = np.linspace(1.0, float(v_max), 191)
    p0, pi, c_drag = _calibrated_params(hover_w, cruise20_w)
    p_prof = p0 * (1.0 + 3.0 * (vs ** 2) / (_U_TIP ** 2))
    p_ind = pi * np.sqrt(np.sqrt(1.0 + (vs ** 4) / (4.0 * (_V0 ** 4))) - (vs ** 2) / (2.0 * (_V0 ** 2)))
    p_par = c_drag * (vs ** 3)
    e_per_m = (p_prof + p_ind + p_par) / vs
    best = int(np.argmin(e_per_m))
    return float(e_per_m[best]), float(vs[best])


def initial_energy(spec) -> float:
    return float(spec.task_available_energy_j - spec.takeoff_energy_j)


def flight_cost(spec, speeds, durations):
    """Midpoint quadrature of the calibrated steady-speed power, including hover."""
    p0, pi, drag = _calibrated_params(spec.hover_power_w, spec.cruise_power_20ms_w)
    v2 = speeds**2
    x = v2 / (2 * _V0**2)
    power = p0*(1 + 3*v2/_U_TIP**2) + pi*np.sqrt(np.sqrt(1+x*x)-x) + drag*speeds**3
    return float(power @ durations)


def return_cost(spec, pos) -> float:
    """Minimum estimated energy (J) to reach the base landing zone and land."""
    dist_m = max(0.0, float(np.hypot(pos[0], pos[1])) - BASE_LAND_RADIUS_M)
    e_per_m, _ = optimal_cruise_energy_per_m(spec.hover_power_w, spec.cruise_power_20ms_w, V_MAX_MS)
    return dist_m * e_per_m + float(spec.landing_energy_j)
