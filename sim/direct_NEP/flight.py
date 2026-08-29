"""
Архитектура 6A: прямой NEP.

Starship (проградный разгон с НОО) → отделение зонда → проградный NEP
до исчерпания топлива или 10 лет срока ЯЭУ → баллистика до 650 а.е.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Позволяет запускать как python sim/direct_NEP/flight.py
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.params.common import (
    AU_METERS,
    DT_ACTIVE_S,
    DT_COAST_S,
    FOCAL_DISTANCE_AU,
    GM_SUN,
    MAX_MISSION_YEARS,
    MAX_STEPS,
    REACTOR_LIFE_YEARS,
    SECONDS_PER_YEAR,
    ProbeConfig,
    earth_state,
)
from sim.params.starship import departure_v_inf_m_s


def unit(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    if n <= 0:
        return np.array([1.0, 0.0])
    return vec / n


def initial_probe_state(v_inf_m_s: float) -> tuple[np.ndarray, np.ndarray]:
    r_e, v_e = earth_state(0.0)
    v_dep = v_inf_m_s * unit(v_e)
    return r_e.copy(), v_e + v_dep


def acceleration(
    pos: np.ndarray,
    vel: np.ndarray,
    mass: float,
    thrust_n: float,
) -> np.ndarray:
    r = np.linalg.norm(pos)
    a_sun = np.zeros(2)
    if r > 0:
        a_sun = -GM_SUN / r**3 * pos

    a_thrust = np.zeros(2)
    if thrust_n > 0 and mass > 0:
        speed = np.linalg.norm(vel)
        if speed > 0:
            a_thrust = (thrust_n / mass) * (vel / speed)

    return a_sun + a_thrust


def rk4_step(
    pos: np.ndarray,
    vel: np.ndarray,
    dt: float,
    mass: float,
    thrust_n: float,
) -> tuple[np.ndarray, np.ndarray]:
    def deriv(p: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return v, acceleration(p, v, mass, thrust_n)

    k1_v, k1_a = deriv(pos, vel)
    k2_v, k2_a = deriv(pos + 0.5 * dt * k1_v, vel + 0.5 * dt * k1_a)
    k3_v, k3_a = deriv(pos + 0.5 * dt * k2_v, vel + 0.5 * dt * k2_a)
    k4_v, k4_a = deriv(pos + dt * k3_v, vel + dt * k3_a)

    vel_new = vel + (dt / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)
    pos_new = pos + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    return pos_new, vel_new


def simulate(
    config: ProbeConfig,
    *,
    record_history: bool = True,
    record_boost_years: float = 10.0,
) -> dict:
    """
    Полный полёт одной конфигурации.

    record_boost_years — сколько лет позиции писать в hist['pos'] для GIF.
    """
    if not config.is_valid():
        raise ValueError(
            f"Невалидная конфигурация: fuel={config.fuel_mass_kg}, "
            f"P={config.reactor_electric_w}, N={config.n_thrusters}, "
            f"wet={config.wet_mass_kg}"
        )

    start_fuel = config.fuel_mass_kg
    fuel_mass = start_fuel
    dry_mass = config.dry_mass_kg
    mass = dry_mass + fuel_mass
    m_dot_nom = config.mass_flow_kg_s
    thrust_nom = config.total_thrust_n

    dep = departure_v_inf_m_s(mass)
    v_inf = dep["v_inf_m_s"]
    pos, vel = initial_probe_state(v_inf)

    time = 0.0
    max_time = MAX_MISSION_YEARS * SECONDS_PER_YEAR
    reactor_life_s = REACTOR_LIFE_YEARS * SECONDS_PER_YEAR
    boost_cutoff_s = record_boost_years * SECONDS_PER_YEAR

    hist: dict[str, list] = {
        "t": [],
        "pos": [],
        "vel": [],
        "mass": [],
        "r_sun_au": [],
        "v_km_s": [],
        "m_dot": [],
        "thrusting": [],
    }

    t_fuel_out = float("nan")
    t_reactor_off = float("nan")
    reached_focus = False
    focus_arrival_t = float("nan")

    steps = 0
    while time < max_time and steps < MAX_STEPS:
        steps += 1

        reactor_ok = time < reactor_life_s
        fuel_ok = fuel_mass > 0
        thrusting = reactor_ok and fuel_ok and m_dot_nom > 0

        if thrusting:
            dt = DT_ACTIVE_S
            fuel_used = min(m_dot_nom * dt, fuel_mass)
            m_dot = fuel_used / dt
            thrust = thrust_nom * (m_dot / m_dot_nom) if m_dot_nom > 0 else 0.0
            fuel_mass -= fuel_used
            mass -= fuel_used
            if fuel_mass <= 1e-9 and math.isnan(t_fuel_out):
                fuel_mass = 0.0
                t_fuel_out = time + dt
        else:
            dt = DT_COAST_S
            m_dot = 0.0
            thrust = 0.0
            if not reactor_ok and math.isnan(t_reactor_off):
                t_reactor_off = reactor_life_s
            if not fuel_ok and math.isnan(t_fuel_out):
                t_fuel_out = time

        pos, vel = rk4_step(pos, vel, dt, mass, thrust)
        time += dt

        r_sun_au = float(np.linalg.norm(pos) / AU_METERS)
        v_km_s = float(np.linalg.norm(vel) / 1000.0)

        if record_history:
            hist["t"].append(time)
            hist["vel"].append(vel.copy())
            hist["mass"].append(mass)
            hist["r_sun_au"].append(r_sun_au)
            hist["v_km_s"].append(v_km_s)
            hist["m_dot"].append(m_dot)
            hist["thrusting"].append(1.0 if thrusting else 0.0)
            if time <= boost_cutoff_s:
                hist["pos"].append(pos.copy())

        if r_sun_au >= FOCAL_DISTANCE_AU:
            reached_focus = True
            focus_arrival_t = time
            break

    if math.isnan(t_reactor_off) and time >= reactor_life_s:
        t_reactor_off = reactor_life_s
    if math.isnan(t_fuel_out) and fuel_mass <= 0:
        t_fuel_out = time

    return {
        "config": config,
        "departure": dep,
        "history": {k: np.array(v) for k, v in hist.items()},
        "reached_focus": reached_focus,
        "focus_arrival_years": (
            focus_arrival_t / SECONDS_PER_YEAR if reached_focus else float("nan")
        ),
        "fuel_out_years": (
            t_fuel_out / SECONDS_PER_YEAR if not math.isnan(t_fuel_out) else float("nan")
        ),
        "reactor_off_years": (
            t_reactor_off / SECONDS_PER_YEAR
            if not math.isnan(t_reactor_off)
            else float("nan")
        ),
        "final_v_km_s": float(np.linalg.norm(vel) / 1000.0),
        "final_r_au": float(np.linalg.norm(pos) / AU_METERS),
        "sim_years": time / SECONDS_PER_YEAR,
        "steps": steps,
        "n_thrusters": config.n_thrusters,
        "dry_mass_kg": dry_mass,
        "wet_mass_kg": dry_mass + start_fuel,
        "v_inf_km_s": v_inf / 1000.0,
    }


def flight_time_years(config: ProbeConfig) -> float:
    """Быстрый прогон без истории — для перебора."""
    r = simulate(config, record_history=False)
    if r["reached_focus"]:
        return float(r["focus_arrival_years"])
    return float("inf")


if __name__ == "__main__":
    cfg = ProbeConfig(fuel_mass_kg=70_000.0, reactor_electric_w=1.0e6)
    print(
        f"Конфиг: fuel={cfg.fuel_mass_kg/1000:.1f} т, "
        f"P={cfg.reactor_electric_kw:.2f} кВт, N={cfg.n_thrusters}, "
        f"wet={cfg.wet_mass_kg/1000:.2f} т, valid={cfg.is_valid()}"
    )
    res = simulate(cfg, record_history=False)
    print(
        f"v∞={res['v_inf_km_s']:.2f} км/с | "
        f"t_650={res['focus_arrival_years']:.2f} лет | "
        f"t_fuel={res['fuel_out_years']:.2f} лет | "
        f"r_f={res['final_r_au']:.1f} а.е. | v_f={res['final_v_km_s']:.1f} км/с"
    )
