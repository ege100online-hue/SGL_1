"""
Архитектура 6B: NEP + гравитационный манёвр у Юпитера.

Starship (проградный разгон с НОО) → отделение зонда → проградный NEP
→ GA у Юпитера (пролёт сзади, разгон) → продолжение NEP до исчерпания
топлива / срока ЯЭУ → баллистика до 650 а.е.

Принцип GA и подбора фазы — как в sgl_flight_2d / sgl_fuel_study_2d.
Параметры зонда — как в 6A (ProbeConfig, NEXT, ЯЭУ α=8.8).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.params.common import (
    AU_METERS,
    DT_ACTIVE_S,
    DT_COAST_S,
    EARTH_ORBIT_AU,
    FOCAL_DISTANCE_AU,
    GM_SUN,
    MAX_MISSION_YEARS,
    MAX_STEPS,
    OMEGA_EARTH,
    ProbeConfig,
    REACTOR_LIFE_YEARS,
    SECONDS_PER_DAY,
    SECONDS_PER_YEAR,
    earth_state,
)
from sim.params.planets import (
    GM_JUPITER,
    JUPITER_APPROACH_AU,
    JUPITER_FORBIDDEN_AU,
    JUPITER_ORBIT_AU,
    JUPITER_PERIOD_YEARS,
    JUPITER_RADIUS_M,
    OMEGA_JUPITER,
)
from sim.params.starship import departure_v_inf_m_s

# Начальная фаза (рад); подбирается tune_jupiter_phase
JUPITER_PHASE0_RAD = math.radians(93.68)

# Численные пороги GA (статья: гравитация с JUPITER_APPROACH_AU, запрет < FORBIDDEN)
JUPITER_CLOSE_FLYBY_AU = 0.25  # диагностика «тесный пролёт» (не из табл. 2)
JUPITER_MIN_FLYBY_AU = JUPITER_FORBIDDEN_AU
JUPITER_COAST_AU = 0.05  # баллистика у перицентра (численный приём)
JUPITER_PERIJOVE_TARGET_AU = 0.004
MIN_GA_BOOST_KM_S = 0.05
TRAJECTORY_AFTER_FLYBY_YEARS = 1.0

# Адаптивные шаги у Юпитера
DT_FAR_S = DT_ACTIVE_S  # вдали от Юпитера при тяге
DT_APPROACH_JUPITER_S = 0.05 * SECONDS_PER_DAY
DT_NEAR_JUPITER_S = 0.005 * SECONDS_PER_DAY
DT_VERY_NEAR_JUPITER_S = 0.001 * SECONDS_PER_DAY
DT_CRUISE_S = 5.0 * SECONDS_PER_DAY


def unit(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    if n <= 0:
        return np.array([1.0, 0.0])
    return vec / n


def jupiter_state(t: float) -> tuple[np.ndarray, np.ndarray]:
    ang = OMEGA_JUPITER * t + JUPITER_PHASE0_RAD
    r = JUPITER_ORBIT_AU * AU_METERS * np.array([math.cos(ang), math.sin(ang)])
    v = OMEGA_JUPITER * JUPITER_ORBIT_AU * AU_METERS * np.array(
        [-math.sin(ang), math.cos(ang)]
    )
    return r, v


def initial_probe_state(v_inf_m_s: float) -> tuple[np.ndarray, np.ndarray]:
    r_e, v_e = earth_state(0.0)
    v_dep = v_inf_m_s * unit(v_e)
    return r_e.copy(), v_e + v_dep


def jupiter_distance(pos: np.ndarray, t: float) -> float:
    r_j, _ = jupiter_state(t)
    return float(np.linalg.norm(pos - r_j))


def flyby_is_behind_jupiter(pos: np.ndarray, t: float) -> bool:
    r_j, v_j = jupiter_state(t)
    return float(np.dot(pos - r_j, v_j)) < 0.0


def integration_dt(d_jup_m: float, cruise: bool, thrusting: bool) -> float:
    if cruise:
        return DT_CRUISE_S
    d_au = d_jup_m / AU_METERS
    if d_au < 0.01:
        return DT_VERY_NEAR_JUPITER_S
    if d_au < 0.5:
        return DT_NEAR_JUPITER_S
    if d_au < 2.0:
        return DT_APPROACH_JUPITER_S
    if thrusting:
        return DT_FAR_S
    return DT_COAST_S


def acceleration(
    pos: np.ndarray,
    vel: np.ndarray,
    t: float,
    mass: float,
    thrust_n: float,
    include_jupiter: bool,
) -> np.ndarray:
    r = np.linalg.norm(pos)
    a_sun = np.zeros(2)
    if r > 0:
        a_sun = -GM_SUN / r**3 * pos

    a_jup = np.zeros(2)
    if include_jupiter:
        r_j, _ = jupiter_state(t)
        r_rel = pos - r_j
        d_j = np.linalg.norm(r_rel)
        if d_j > JUPITER_RADIUS_M:
            a_jup = -GM_JUPITER / d_j**3 * r_rel

    a_thrust = np.zeros(2)
    if thrust_n > 0 and mass > 0:
        speed = np.linalg.norm(vel)
        if speed > 0:
            a_thrust = (thrust_n / mass) * (vel / speed)

    return a_sun + a_jup + a_thrust


def rk4_step(
    pos: np.ndarray,
    vel: np.ndarray,
    t: float,
    dt: float,
    mass: float,
    thrust_n: float,
    include_jupiter: bool,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, float]]]:
    def deriv(p: np.ndarray, v: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        return v, acceleration(p, v, time, mass, thrust_n, include_jupiter)

    k1_v, k1_a = deriv(pos, vel, t)
    k2_v, k2_a = deriv(pos + 0.5 * dt * k1_v, vel + 0.5 * dt * k1_a, t + 0.5 * dt)
    k3_v, k3_a = deriv(pos + 0.5 * dt * k2_v, vel + 0.5 * dt * k2_a, t + 0.5 * dt)
    k4_v, k4_a = deriv(pos + dt * k3_v, vel + dt * k3_a, t + dt)

    vel_new = vel + (dt / 6.0) * (k1_a + 2.0 * k2_a + 2.0 * k3_a + k4_a)
    pos_new = pos + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)

    checkpoints = [
        (pos.copy(), vel.copy(), t),
        (pos + 0.5 * dt * k1_v, vel + 0.5 * dt * k1_a, t + 0.5 * dt),
        (pos + 0.5 * dt * k2_v, vel + 0.5 * dt * k2_a, t + 0.5 * dt),
        (pos + dt * k3_v, vel + dt * k3_a, t + dt),
        (pos_new.copy(), vel_new.copy(), t + dt),
    ]
    return pos_new, vel_new, checkpoints


def apply_tune_integration() -> None:
    """Грубые шаги только для подбора фазы GA."""
    global DT_FAR_S, DT_APPROACH_JUPITER_S, DT_NEAR_JUPITER_S
    global DT_VERY_NEAR_JUPITER_S, DT_CRUISE_S
    d = SECONDS_PER_DAY
    DT_FAR_S = 1.0 * d
    DT_APPROACH_JUPITER_S = 0.1 * d
    DT_NEAR_JUPITER_S = 0.01 * d
    DT_VERY_NEAR_JUPITER_S = 0.002 * d
    DT_CRUISE_S = 1.0 * d


def apply_fast_integration() -> None:
    """Шаги для полного полёта до фокуса."""
    global DT_FAR_S, DT_APPROACH_JUPITER_S, DT_NEAR_JUPITER_S
    global DT_VERY_NEAR_JUPITER_S, DT_CRUISE_S
    d = SECONDS_PER_DAY
    DT_FAR_S = DT_ACTIVE_S
    DT_APPROACH_JUPITER_S = 0.05 * d
    DT_NEAR_JUPITER_S = 0.005 * d
    DT_VERY_NEAR_JUPITER_S = 0.001 * d
    DT_CRUISE_S = 5.0 * d


def simulate(
    config: ProbeConfig,
    *,
    record_history: bool = True,
    record_boost_years: float = 10.0,
    full_mission: bool = True,
    stop_after_trajectory: bool = False,
) -> dict:
    """
    Полный полёт одной конфигурации с GA у Юпитера.

    full_mission=False — остановиться вскоре после пролёта (для подбора фазы).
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
        "d_jup_au": [],
        "m_dot": [],
        "thrusting": [],
        "traj_t": [],
    }

    t_fuel_out = float("nan")
    t_reactor_off = float("nan")
    reached_focus = False
    focus_arrival_t = float("nan")

    min_d_jup = float("inf")
    min_d_jup_t = 0.0
    flyby_done = False
    flyby_passed = False
    v_after_flyby_km_s = float("nan")
    v_before_flyby_km_s = float("nan")
    v_at_min_flyby = float("nan")
    pos_at_min_d_jup = None
    traj_cutoff_t = float("inf")
    r_sun_au_prev = float(np.linalg.norm(pos) / AU_METERS)

    steps = 0
    while time < max_time and steps < MAX_STEPS:
        steps += 1

        d_jup = jupiter_distance(pos, time)
        cruise = (
            flyby_passed
            and time >= min_d_jup_t + TRAJECTORY_AFTER_FLYBY_YEARS * SECONDS_PER_YEAR
        )
        include_jupiter = d_jup / AU_METERS < JUPITER_APPROACH_AU and not cruise

        reactor_ok = time < reactor_life_s
        fuel_ok = fuel_mass > 0
        near_ga_coast = d_jup < JUPITER_COAST_AU * AU_METERS and not cruise
        thrusting = (
            reactor_ok and fuel_ok and m_dot_nom > 0 and not near_ga_coast
        )

        dt = integration_dt(d_jup, cruise, thrusting)
        vel_at_step_start = vel.copy()
        time_prev = time

        if thrusting:
            fuel_used = min(m_dot_nom * dt, fuel_mass)
            m_dot = fuel_used / dt
            thrust = thrust_nom * (m_dot / m_dot_nom) if m_dot_nom > 0 else 0.0
            fuel_mass -= fuel_used
            mass -= fuel_used
            if fuel_mass <= 1e-9 and math.isnan(t_fuel_out):
                fuel_mass = 0.0
                t_fuel_out = time + dt
        else:
            m_dot = 0.0
            thrust = 0.0
            if not reactor_ok and math.isnan(t_reactor_off):
                t_reactor_off = reactor_life_s
            if not fuel_ok and math.isnan(t_fuel_out):
                t_fuel_out = time

        pos, vel, checkpoints = rk4_step(
            pos, vel, time, dt, mass, thrust, include_jupiter,
        )

        for cp_pos, cp_vel, cp_t in checkpoints:
            cp_d = jupiter_distance(cp_pos, cp_t)
            if cp_d < min_d_jup:
                if math.isfinite(min_d_jup):
                    v_before_flyby_km_s = float(np.linalg.norm(vel_at_step_start) / 1000.0)
                min_d_jup = cp_d
                min_d_jup_t = cp_t
                pos_at_min_d_jup = cp_pos.copy()
                v_at_min_flyby = float(np.linalg.norm(cp_vel) / 1000.0)
                traj_cutoff_t = (
                    min_d_jup_t + TRAJECTORY_AFTER_FLYBY_YEARS * SECONDS_PER_YEAR
                )

        time += dt

        d_jup = jupiter_distance(pos, time)
        if (
            not flyby_passed
            and math.isfinite(min_d_jup)
            and time > min_d_jup_t + 20 * SECONDS_PER_DAY
            and d_jup > min_d_jup * 1.05
        ):
            flyby_passed = True
            v_after_flyby_km_s = float(np.linalg.norm(vel) / 1000.0)

        if d_jup / AU_METERS < JUPITER_CLOSE_FLYBY_AU and time > 0.5 * SECONDS_PER_YEAR:
            flyby_done = True

        if not full_mission and not stop_after_trajectory and flyby_passed and (
            time > min_d_jup_t + 30 * SECONDS_PER_DAY
        ):
            break

        r_sun_au = float(np.linalg.norm(pos) / AU_METERS)
        v_km_s = float(np.linalg.norm(vel) / 1000.0)

        if record_history:
            hist["t"].append(time)
            hist["vel"].append(vel.copy())
            hist["mass"].append(mass)
            hist["r_sun_au"].append(r_sun_au)
            hist["v_km_s"].append(v_km_s)
            hist["d_jup_au"].append(d_jup / AU_METERS)
            hist["m_dot"].append(m_dot)
            hist["thrusting"].append(1.0 if thrusting else 0.0)
            # Траектория для GIF: первые record_boost_years (охват GA)
            if time <= boost_cutoff_s:
                hist["pos"].append(pos.copy())
                hist["traj_t"].append(time)

        if full_mission and r_sun_au >= FOCAL_DISTANCE_AU:
            reached_focus = True
            # Линейная интерполяция пересечения 650 а.е. (круизный шаг ~5 сут)
            if r_sun_au > r_sun_au_prev and r_sun_au_prev < FOCAL_DISTANCE_AU:
                frac = (FOCAL_DISTANCE_AU - r_sun_au_prev) / (r_sun_au - r_sun_au_prev)
                focus_arrival_t = time_prev + frac * dt
            else:
                focus_arrival_t = time
            break

        r_sun_au_prev = r_sun_au

        if (
            stop_after_trajectory
            and math.isfinite(traj_cutoff_t)
            and time >= traj_cutoff_t
        ):
            break

    if math.isnan(t_reactor_off) and time >= reactor_life_s:
        t_reactor_off = reactor_life_s
    if math.isnan(t_fuel_out) and fuel_mass <= 0:
        t_fuel_out = time

    flyby_behind = (
        pos_at_min_d_jup is not None
        and flyby_is_behind_jupiter(pos_at_min_d_jup, min_d_jup_t)
    )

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
        "jupiter_phase_deg": math.degrees(JUPITER_PHASE0_RAD),
        "flyby_done": flyby_done,
        "flyby_passed": flyby_passed,
        "flyby_behind": flyby_behind,
        "min_d_jup_au": min_d_jup / AU_METERS if math.isfinite(min_d_jup) else float("nan"),
        "min_d_jup_t_years": min_d_jup_t / SECONDS_PER_YEAR,
        "v_at_flyby_km_s": v_at_min_flyby,
        "v_before_flyby_km_s": v_before_flyby_km_s,
        "v_after_flyby_km_s": v_after_flyby_km_s,
        "ga_delta_v_km_s": (
            v_after_flyby_km_s - v_before_flyby_km_s
            if not math.isnan(v_after_flyby_km_s) and not math.isnan(v_before_flyby_km_s)
            else float("nan")
        ),
    }


def _phase_score(r: dict) -> float | None:
    """
    Оценка пролёта: сзади Юпитера, periapsis в допустимом окне.
    Меньше — лучше (ближе к целевому перицентру).
    При высокой v∞ гелиоцентрический Δ|v| часто < 0 из‑за геометрии
    измерения; критерий — сторона пролёта и дистанция, как у Voyager.
    """
    d = r["min_d_jup_au"]
    if not r["flyby_passed"] or not math.isfinite(d):
        return None
    if d < JUPITER_MIN_FLYBY_AU or d > JUPITER_CLOSE_FLYBY_AU:
        return None
    if not r["flyby_behind"]:
        return None
    return abs(d - JUPITER_PERIJOVE_TARGET_AU)


def tune_jupiter_phase(
    config: ProbeConfig,
    phase_center_deg: float | None = None,
    phase_window_deg: float = 1.0,
    step_deg: float = 0.1,
    refine: bool = False,
    full_circle: bool = False,
) -> float:
    """
    Подбор фазы Юпитера: близкий пролёт сзади планеты (разгон).
    full_circle=True — грубый обзор 0…360° перед локальным окном.
    """
    global JUPITER_PHASE0_RAD

    if phase_center_deg is None:
        phase_center_deg = math.degrees(JUPITER_PHASE0_RAD)

    def eval_phase(phase_deg: float) -> tuple[float, dict] | None:
        global JUPITER_PHASE0_RAD
        JUPITER_PHASE0_RAD = math.radians(phase_deg)
        r = simulate(config, record_history=False, full_mission=False)
        score = _phase_score(r)
        if score is None:
            return None
        return score, r

    best_phase = phase_center_deg
    best_score = float("inf")

    if full_circle:
        for phase in np.arange(0.0, 360.0, max(step_deg, 1.0)):
            hit = eval_phase(float(phase))
            if hit is not None and hit[0] < best_score:
                best_score = hit[0]
                best_phase = float(phase)
        phase_center_deg = best_phase

    phase_min_deg = phase_center_deg - phase_window_deg
    phase_max_deg = phase_center_deg + phase_window_deg
    phase = phase_min_deg
    while phase <= phase_max_deg + 1e-9:
        hit = eval_phase(float(phase))
        if hit is not None and hit[0] < best_score:
            best_score = hit[0]
            best_phase = float(phase)
        phase += step_deg

    if refine and math.isfinite(best_score):
        for p in np.arange(best_phase - 0.15, best_phase + 0.1501, 0.02):
            hit = eval_phase(float(p))
            if hit is not None and hit[0] < best_score:
                best_score = hit[0]
                best_phase = float(p)

    JUPITER_PHASE0_RAD = math.radians(best_phase)
    return best_phase


def flight_time_years(
    config: ProbeConfig,
    jupiter_phase_deg: float | None = None,
) -> float:
    global JUPITER_PHASE0_RAD
    if jupiter_phase_deg is not None:
        JUPITER_PHASE0_RAD = math.radians(jupiter_phase_deg)
    r = simulate(config, record_history=False, full_mission=True)
    if (
        r["reached_focus"]
        and r["flyby_behind"]
        and JUPITER_MIN_FLYBY_AU < r["min_d_jup_au"] <= JUPITER_CLOSE_FLYBY_AU
    ):
        return float(r["focus_arrival_years"])
    return float("inf")


if __name__ == "__main__":
    from sim.params.common import config_from_n_thrusters

    cfg = config_from_n_thrusters(25_000.0, 22)
    print(
        f"Конфиг: fuel={cfg.fuel_mass_kg/1000:.1f} т, "
        f"P={cfg.reactor_electric_kw:.1f} кВтэ, N={cfg.n_thrusters}, "
        f"wet={cfg.wet_mass_kg/1000:.2f} т"
    )
    apply_tune_integration()
    print("Подбор фазы Юпитера…")
    phase = tune_jupiter_phase(
        cfg, phase_center_deg=93.0, phase_window_deg=3.0, step_deg=0.1,
        refine=True, full_circle=True,
    )
    apply_fast_integration()
    JUPITER_PHASE0_RAD = math.radians(phase)
    res = simulate(cfg, record_history=False, full_mission=True)
    print(
        f"φ={phase:.2f}° | v∞={res['v_inf_km_s']:.2f} км/с | "
        f"GA Δ|v|={res['ga_delta_v_km_s']:+.2f} км/с @ {res['min_d_jup_t_years']:.2f} лет "
        f"(d={res['min_d_jup_au']:.4f} а.е., {'сзади' if res['flyby_behind'] else 'спереди'}) | "
        f"t_650={res['focus_arrival_years']:.2f} лет | "
        f"v_f={res['final_v_km_s']:.1f} км/с"
    )
