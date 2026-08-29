"""
Архитектура 6C: Венера + NEP (Solar Oberth после торможения Starship).

Starship (ретроградный отлёт с НОО) → отделение зонда → оценка перигелия.
Если перигелий ниже орбиты Венеры — GA у Венеры спереди (торможение) →
низкий перигелий (≥ 0.2 а.е.) → проградный NEP (эффект Оберта) → SGL.

Схема: Starship → Venus GA → Low Perihelion → NEP → SGL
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
    MIN_SUN_DISTANCE_AU,
    ProbeConfig,
    REACTOR_LIFE_YEARS,
    SECONDS_PER_DAY,
    SECONDS_PER_YEAR,
    earth_state,
)
from sim.params.planets import (
    GM_VENUS,
    OMEGA_VENUS,
    VENUS_APPROACH_AU,
    VENUS_FORBIDDEN_AU,
    VENUS_ORBIT_AU,
    VENUS_RADIUS_M,
)
from sim.params.starship import departure_v_inf_m_s

# Начальная фаза Венеры (рад); подбирается tune_venus_phase
VENUS_PHASE0_RAD = math.radians(0.0)

# Численные пороги GA
VENUS_CLOSE_FLYBY_AU = 0.05
VENUS_MIN_FLYBY_AU = VENUS_FORBIDDEN_AU  # 2 R_Venus
# Цель: тесный пролёт, но с запасом до запрета 2 R (~5–8 R типично)
VENUS_PERIAPSIS_TARGET_AU = 6.0 * VENUS_FORBIDDEN_AU / 2.0  # ~6 R_Venus
VENUS_MAX_PREFERRED_AU = 15.0 * VENUS_FORBIDDEN_AU / 2.0   # до ~15 R при подборе
VENUS_COAST_AU = 0.01
MIN_GA_BRAKE_KM_S = 0.02  # |Δ|v|| при торможении (спереди)
TRAJECTORY_AFTER_FLYBY_YEARS = 0.5

# Адаптивные шаги (мельче у Венеры — для тесных пролётов)
DT_FAR_S = DT_ACTIVE_S
DT_APPROACH_VENUS_S = 0.01 * SECONDS_PER_DAY
DT_NEAR_VENUS_S = 0.001 * SECONDS_PER_DAY
DT_VERY_NEAR_VENUS_S = 0.00005 * SECONDS_PER_DAY
DT_NEAR_SUN_S = 0.01 * SECONDS_PER_DAY
DT_CRUISE_S = 5.0 * SECONDS_PER_DAY


def unit(vec: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(vec)
    if n <= 0:
        return np.array([1.0, 0.0])
    return vec / n


def venus_state(t: float) -> tuple[np.ndarray, np.ndarray]:
    ang = OMEGA_VENUS * t + VENUS_PHASE0_RAD
    r = VENUS_ORBIT_AU * AU_METERS * np.array([math.cos(ang), math.sin(ang)])
    v = OMEGA_VENUS * VENUS_ORBIT_AU * AU_METERS * np.array(
        [-math.sin(ang), math.cos(ang)]
    )
    return r, v


def initial_probe_state(v_inf_m_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Ретроградный гелиоцентрический отлёт: v∞ против скорости Земли."""
    r_e, v_e = earth_state(0.0)
    v_dep = -v_inf_m_s * unit(v_e)
    return r_e.copy(), v_e + v_dep


def ballistic_perihelion_au(pos: np.ndarray, vel: np.ndarray) -> float:
    """Перигелий эллипса по текущему состоянию (без тяги/планет)."""
    r = float(np.linalg.norm(pos))
    v = float(np.linalg.norm(vel))
    if r <= 0 or v <= 0:
        return float("nan")
    inv_a = 2.0 / r - (v * v) / GM_SUN
    if inv_a <= 0:
        return float("nan")
    a = 1.0 / inv_a
    # h = |r × v| в 2D
    h = abs(pos[0] * vel[1] - pos[1] * vel[0])
    e_sq = 1.0 - (h * h) / (GM_SUN * a)
    e = math.sqrt(max(0.0, e_sq))
    return float(a * (1.0 - e) / AU_METERS)


def venus_distance(pos: np.ndarray, t: float) -> float:
    r_v, _ = venus_state(t)
    return float(np.linalg.norm(pos - r_v))


def flyby_is_behind_venus(pos: np.ndarray, t: float) -> bool:
    """Сзади планеты (по её скорости) — разгон; спереди — торможение."""
    r_v, v_v = venus_state(t)
    return float(np.dot(pos - r_v, v_v)) < 0.0


def integration_dt(d_ven_m: float, r_sun_m: float, cruise: bool, thrusting: bool) -> float:
    if cruise:
        return DT_CRUISE_S
    d_au = d_ven_m / AU_METERS
    r_au = r_sun_m / AU_METERS
    if d_au < 0.005:
        return DT_VERY_NEAR_VENUS_S
    if d_au < 0.05:
        return DT_NEAR_VENUS_S
    if d_au < VENUS_APPROACH_AU:
        return DT_APPROACH_VENUS_S
    if r_au < 0.5:
        return DT_NEAR_SUN_S
    if thrusting:
        return DT_FAR_S
    return DT_COAST_S


def acceleration(
    pos: np.ndarray,
    vel: np.ndarray,
    t: float,
    mass: float,
    thrust_n: float,
    include_venus: bool,
) -> np.ndarray:
    r = np.linalg.norm(pos)
    a_sun = np.zeros(2)
    if r > 0:
        a_sun = -GM_SUN / r**3 * pos

    a_ven = np.zeros(2)
    if include_venus:
        r_v, _ = venus_state(t)
        r_rel = pos - r_v
        d_v = np.linalg.norm(r_rel)
        if d_v > VENUS_RADIUS_M:
            a_ven = -GM_VENUS / d_v**3 * r_rel

    a_thrust = np.zeros(2)
    if thrust_n > 0 and mass > 0:
        speed = np.linalg.norm(vel)
        if speed > 0:
            a_thrust = (thrust_n / mass) * (vel / speed)

    return a_sun + a_ven + a_thrust


def rk4_step(
    pos: np.ndarray,
    vel: np.ndarray,
    t: float,
    dt: float,
    mass: float,
    thrust_n: float,
    include_venus: bool,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray, float]]]:
    def deriv(p: np.ndarray, v: np.ndarray, time: float) -> tuple[np.ndarray, np.ndarray]:
        return v, acceleration(p, v, time, mass, thrust_n, include_venus)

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
    global DT_FAR_S, DT_APPROACH_VENUS_S, DT_NEAR_VENUS_S
    global DT_VERY_NEAR_VENUS_S, DT_NEAR_SUN_S, DT_CRUISE_S
    d = SECONDS_PER_DAY
    DT_FAR_S = 0.5 * d
    DT_APPROACH_VENUS_S = 0.02 * d
    DT_NEAR_VENUS_S = 0.002 * d
    DT_VERY_NEAR_VENUS_S = 0.0002 * d
    DT_NEAR_SUN_S = 0.02 * d
    DT_CRUISE_S = 1.0 * d


def apply_fast_integration() -> None:
    global DT_FAR_S, DT_APPROACH_VENUS_S, DT_NEAR_VENUS_S
    global DT_VERY_NEAR_VENUS_S, DT_NEAR_SUN_S, DT_CRUISE_S
    d = SECONDS_PER_DAY
    DT_FAR_S = DT_ACTIVE_S
    DT_APPROACH_VENUS_S = 0.01 * d
    DT_NEAR_VENUS_S = 0.001 * d
    DT_VERY_NEAR_VENUS_S = 0.00005 * d
    DT_NEAR_SUN_S = 0.01 * d
    DT_CRUISE_S = 5.0 * d


def simulate(
    config: ProbeConfig,
    *,
    record_history: bool = True,
    record_boost_years: float = 3.0,
    full_mission: bool = True,
    stop_after_trajectory: bool = False,
    use_venus_ga: bool | None = None,
) -> dict:
    """
    Полёт 6C: торможение Starship → (опц.) Venus GA → перигелий → NEP → 650 а.е.

    use_venus_ga=None — включить GA, если баллистический перигелий < орбиты Венеры.
    ЯЭУ и тяга включаются около перигелия (или при r=0.2 а.е. на подлёте).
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

    dep = departure_v_inf_m_s(mass, braking=True)
    v_inf = dep["v_inf_m_s"]
    pos, vel = initial_probe_state(v_inf)
    rp_ballistic = ballistic_perihelion_au(pos, vel)
    if use_venus_ga is None:
        use_venus_ga = bool(math.isfinite(rp_ballistic) and rp_ballistic < VENUS_ORBIT_AU)

    time = 0.0
    max_time = MAX_MISSION_YEARS * SECONDS_PER_YEAR
    boost_cutoff_s = record_boost_years * SECONDS_PER_YEAR

    # Срок ЯЭУ отсчитывается с момента включения тяги у перигелия
    reactor_start_t = float("nan")
    nep_enabled = False
    perihelion_passed = False
    min_r_sun = float(np.linalg.norm(pos))
    min_r_sun_t = 0.0
    r_decreasing = True

    hist: dict[str, list] = {
        "t": [],
        "pos": [],
        "vel": [],
        "mass": [],
        "r_sun_au": [],
        "v_km_s": [],
        "d_ven_au": [],
        "m_dot": [],
        "thrusting": [],
        "traj_t": [],
    }

    t_fuel_out = float("nan")
    t_reactor_off = float("nan")
    reached_focus = False
    focus_arrival_t = float("nan")

    min_d_ven = float("inf")
    min_d_ven_t = 0.0
    flyby_done = False
    flyby_passed = False
    v_after_flyby_km_s = float("nan")
    v_before_flyby_km_s = float("nan")
    v_at_min_flyby = float("nan")
    pos_at_min_d_ven = None
    traj_cutoff_t = float("inf")
    r_sun_au_prev = float(np.linalg.norm(pos) / AU_METERS)
    rp_after_ga = float("nan")

    steps = 0
    while time < max_time and steps < MAX_STEPS:
        steps += 1

        d_ven = venus_distance(pos, time) if use_venus_ga else float("inf")
        r_sun = float(np.linalg.norm(pos))
        r_sun_au = r_sun / AU_METERS

        cruise = (
            perihelion_passed
            and nep_enabled
            and fuel_mass <= 0
            and time >= min_r_sun_t + 0.5 * SECONDS_PER_YEAR
        )
        include_venus = (
            use_venus_ga
            and not flyby_passed
            and d_ven / AU_METERS < VENUS_APPROACH_AU
            and not cruise
        )

        # NEP после Venus GA (если есть), у перигелия / на полу 0.2 а.е.
        if not nep_enabled and r_decreasing:
            after_ga_ok = (not use_venus_ga) or flyby_passed
            # Если GA не случился до орбиты Венеры — не ждать вечно
            missed_ga = (
                use_venus_ga
                and not flyby_passed
                and r_sun_au < VENUS_ORBIT_AU - 0.05
                and time > 0.35 * SECONDS_PER_YEAR
            )
            rp_ref = rp_ballistic if math.isfinite(rp_ballistic) else MIN_SUN_DISTANCE_AU
            # Ранний старт, если баллистический перигелий < 0.2 а.е.
            if rp_ref < MIN_SUN_DISTANCE_AU:
                start_r = 0.35
            else:
                start_r = max(MIN_SUN_DISTANCE_AU, min(0.5, rp_ref * 1.12))
            hit = r_sun_au <= start_r + 1e-9
            if (after_ga_ok or missed_ga) and (hit or perihelion_passed):
                nep_enabled = True
                reactor_start_t = time

        reactor_life_s = (
            reactor_start_t + REACTOR_LIFE_YEARS * SECONDS_PER_YEAR
            if nep_enabled
            else float("inf")
        )
        reactor_ok = nep_enabled and time < reactor_life_s
        fuel_ok = fuel_mass > 0
        near_ga_coast = (
            use_venus_ga
            and d_ven < VENUS_COAST_AU * AU_METERS
            and not flyby_passed
            and not cruise
        )
        thrusting = (
            nep_enabled and reactor_ok and fuel_ok and m_dot_nom > 0 and not near_ga_coast
        )

        dt = integration_dt(d_ven, r_sun, cruise, thrusting)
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
            if nep_enabled and time >= reactor_life_s and math.isnan(t_reactor_off):
                t_reactor_off = reactor_life_s
            if not fuel_ok and nep_enabled and math.isnan(t_fuel_out):
                t_fuel_out = time

        pos, vel, checkpoints = rk4_step(
            pos, vel, time, dt, mass, thrust, include_venus,
        )

        if use_venus_ga and not flyby_passed:
            for cp_pos, cp_vel, cp_t in checkpoints:
                cp_d = venus_distance(cp_pos, cp_t)
                if cp_d < min_d_ven:
                    if math.isfinite(min_d_ven):
                        v_before_flyby_km_s = float(
                            np.linalg.norm(vel_at_step_start) / 1000.0
                        )
                    min_d_ven = cp_d
                    min_d_ven_t = cp_t
                    pos_at_min_d_ven = cp_pos.copy()
                    v_at_min_flyby = float(np.linalg.norm(cp_vel) / 1000.0)
                    traj_cutoff_t = (
                        min_d_ven_t + TRAJECTORY_AFTER_FLYBY_YEARS * SECONDS_PER_YEAR
                    )

        for cp_pos, _cp_vel, cp_t in checkpoints:
            cp_r = float(np.linalg.norm(cp_pos))
            if cp_r < min_r_sun:
                min_r_sun = cp_r
                min_r_sun_t = cp_t

        time += dt
        r_sun = float(np.linalg.norm(pos))
        r_sun_au = r_sun / AU_METERS
        r_decreasing = r_sun_au < r_sun_au_prev - 1e-12

        if use_venus_ga:
            d_ven = venus_distance(pos, time)
            if (
                not flyby_passed
                and math.isfinite(min_d_ven)
                and time > min_d_ven_t + 5 * SECONDS_PER_DAY
                and d_ven > min_d_ven * 1.05
            ):
                flyby_passed = True
                v_after_flyby_km_s = float(np.linalg.norm(vel) / 1000.0)
                rp_after_ga = ballistic_perihelion_au(pos, vel)

            if d_ven / AU_METERS < VENUS_CLOSE_FLYBY_AU and time > 0.05 * SECONDS_PER_YEAR:
                flyby_done = True

        # Перигелий: r начал расти после минимума
        if (
            not perihelion_passed
            and time > min_r_sun_t + 2 * SECONDS_PER_DAY
            and r_sun > min_r_sun * 1.002
            and min_r_sun / AU_METERS < 0.9
        ):
            perihelion_passed = True
            if not nep_enabled:
                nep_enabled = True
                reactor_start_t = time

        if not full_mission and not stop_after_trajectory and flyby_passed and (
            time > min_d_ven_t + 20 * SECONDS_PER_DAY
        ):
            break

        v_km_s = float(np.linalg.norm(vel) / 1000.0)

        if record_history:
            hist["t"].append(time)
            hist["vel"].append(vel.copy())
            hist["mass"].append(mass)
            hist["r_sun_au"].append(r_sun_au)
            hist["v_km_s"].append(v_km_s)
            hist["d_ven_au"].append(
                d_ven / AU_METERS if use_venus_ga else float("nan")
            )
            hist["m_dot"].append(m_dot)
            hist["thrusting"].append(1.0 if thrusting else 0.0)
            if time <= boost_cutoff_s:
                hist["pos"].append(pos.copy())
                hist["traj_t"].append(time)

        if full_mission and r_sun_au >= FOCAL_DISTANCE_AU:
            reached_focus = True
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

        # Защита: не уходить глубже 0.2 а.е. без тяги (допущение)
        if r_sun_au < MIN_SUN_DISTANCE_AU * 0.98 and not thrusting and nep_enabled:
            # уже включили NEP — ок; если всё ещё тонем — продолжаем
            pass

    if nep_enabled and math.isnan(t_reactor_off):
        life_end = reactor_start_t + REACTOR_LIFE_YEARS * SECONDS_PER_YEAR
        if time >= life_end:
            t_reactor_off = life_end
    if math.isnan(t_fuel_out) and fuel_mass <= 0 and nep_enabled:
        t_fuel_out = time

    flyby_behind = (
        pos_at_min_d_ven is not None
        and use_venus_ga
        and flyby_is_behind_venus(pos_at_min_d_ven, min_d_ven_t)
    )
    sun_ok = (min_r_sun / AU_METERS) >= MIN_SUN_DISTANCE_AU * 0.99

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
        "reactor_start_years": (
            reactor_start_t / SECONDS_PER_YEAR
            if not math.isnan(reactor_start_t)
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
        "ballistic_perihelion_au": rp_ballistic,
        "perihelion_below_venus": bool(
            math.isfinite(rp_ballistic) and rp_ballistic < VENUS_ORBIT_AU
        ),
        "use_venus_ga": use_venus_ga,
        "min_r_sun_au": min_r_sun / AU_METERS,
        "min_r_sun_t_years": min_r_sun_t / SECONDS_PER_YEAR,
        "perihelion_passed": perihelion_passed,
        "rp_after_ga_au": rp_after_ga,
        "sun_distance_ok": sun_ok,
        "venus_phase_deg": math.degrees(VENUS_PHASE0_RAD),
        "flyby_done": flyby_done,
        "flyby_passed": flyby_passed,
        "flyby_behind": flyby_behind,
        "min_d_ven_au": min_d_ven / AU_METERS if math.isfinite(min_d_ven) else float("nan"),
        "min_d_ven_t_years": min_d_ven_t / SECONDS_PER_YEAR if use_venus_ga else float("nan"),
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
    Оценка GA: тесный пролёт спереди (торможение) на подлёте.
    Сильнее штрафует далёкие пролёты; перигелий после GA ≥ 0.2 а.е.
    """
    if not r["use_venus_ga"]:
        return abs(r["ballistic_perihelion_au"] - MIN_SUN_DISTANCE_AU)

    d = r["min_d_ven_au"]
    if not r["flyby_passed"] or not math.isfinite(d):
        return None
    if d < VENUS_MIN_FLYBY_AU or d > VENUS_CLOSE_FLYBY_AU:
        return None
    if r["flyby_behind"]:
        return None  # спереди = торможение

    # Только GA на подлёте (до перигелия): t_GA ≲ 0.25 года
    t_ga = r["min_d_ven_t_years"]
    if not math.isfinite(t_ga) or t_ga > 0.28:
        return None

    rp = r["rp_after_ga_au"]
    if not math.isfinite(rp):
        rp = r["ballistic_perihelion_au"]
    # Запас: после GA перигелий не ниже 0.205 а.е. (пол статьи 0.2)
    if rp < MIN_SUN_DISTANCE_AU + 0.005:
        return None

    # Главное — близость к цели (~6 R); далёкие пролёты сильно штрафуем
    score = abs(d - VENUS_PERIAPSIS_TARGET_AU) * 25.0
    if d > VENUS_MAX_PREFERRED_AU:
        score += 8.0 * (d - VENUS_MAX_PREFERRED_AU)
    # Перигелий ближе к 0.21 — компромисс Оберт / запас
    score += 4.0 * abs(rp - (MIN_SUN_DISTANCE_AU + 0.01))
    # Награда за снижение перигелия относительно баллистики
    rp0 = r["ballistic_perihelion_au"]
    if math.isfinite(rp0) and rp < rp0:
        score -= 2.0 * (rp0 - rp)
    return score


def tune_venus_phase(
    config: ProbeConfig,
    phase_center_deg: float | None = None,
    phase_window_deg: float = 5.0,
    step_deg: float = 0.5,
    refine: bool = False,
    full_circle: bool = False,
) -> float:
    """Подбор фазы Венеры: тесный пролёт спереди (торможение)."""
    global VENUS_PHASE0_RAD

    if phase_center_deg is None:
        phase_center_deg = math.degrees(VENUS_PHASE0_RAD)

    def eval_phase(phase_deg: float) -> tuple[float, dict] | None:
        global VENUS_PHASE0_RAD
        VENUS_PHASE0_RAD = math.radians(phase_deg)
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
        # Двухступенчатое уточнение для тесного periapsis
        for p in np.arange(best_phase - 0.15, best_phase + 0.1501, 0.02):
            hit = eval_phase(float(p))
            if hit is not None and hit[0] < best_score:
                best_score = hit[0]
                best_phase = float(p)
        for p in np.arange(best_phase - 0.04, best_phase + 0.0401, 0.005):
            hit = eval_phase(float(p))
            if hit is not None and hit[0] < best_score:
                best_score = hit[0]
                best_phase = float(p)

    VENUS_PHASE0_RAD = math.radians(best_phase)
    return best_phase


def flight_time_years(
    config: ProbeConfig,
    venus_phase_deg: float | None = None,
) -> float:
    global VENUS_PHASE0_RAD
    if venus_phase_deg is not None:
        VENUS_PHASE0_RAD = math.radians(venus_phase_deg)
    r = simulate(config, record_history=False, full_mission=True)
    if not r["reached_focus"]:
        return float("inf")
    if r["min_r_sun_au"] < MIN_SUN_DISTANCE_AU * 0.99:
        return float("inf")
    if r["use_venus_ga"]:
        d = r["min_d_ven_au"]
        if not (
            r["flyby_passed"]
            and not r["flyby_behind"]
            and math.isfinite(d)
            and VENUS_MIN_FLYBY_AU < d <= VENUS_CLOSE_FLYBY_AU
        ):
            return float("inf")
    return float(r["focus_arrival_years"])


if __name__ == "__main__":
    from sim.params.common import config_from_n_thrusters

    cfg = config_from_n_thrusters(25_000.0, 22)
    print(
        f"Конфиг: fuel={cfg.fuel_mass_kg/1000:.1f} т, "
        f"P={cfg.reactor_electric_kw:.1f} кВтэ, N={cfg.n_thrusters}, "
        f"wet={cfg.wet_mass_kg/1000:.2f} т"
    )
    pos0, vel0 = initial_probe_state(departure_v_inf_m_s(cfg.wet_mass_kg, braking=True)["v_inf_m_s"])
    rp = ballistic_perihelion_au(pos0, vel0)
    print(
        f"После Starship (торможение): v∞={departure_v_inf_m_s(cfg.wet_mass_kg, braking=True)['v_inf_m_s']/1000:.2f} км/с, "
        f"перигелий={rp:.4f} а.е. "
        f"({'ниже Венеры → GA' if rp < VENUS_ORBIT_AU else 'выше Венеры'})"
    )
    apply_tune_integration()
    print("Подбор фазы Венеры (полный круг)…")
    phase = tune_venus_phase(
        cfg, phase_center_deg=0.0, phase_window_deg=3.0, step_deg=1.0,
        refine=True, full_circle=True,
    )
    apply_fast_integration()
    VENUS_PHASE0_RAD = math.radians(phase)
    res = simulate(cfg, record_history=False, full_mission=True)
    print(
        f"φ={phase:.2f}° | rp_ball={res['ballistic_perihelion_au']:.4f} | "
        f"min_r={res['min_r_sun_au']:.4f} а.е. @ {res['min_r_sun_t_years']:.3f} лет | "
        f"GA d={res['min_d_ven_au']:.5f} а.е. "
        f"({'сзади' if res['flyby_behind'] else 'спереди'}) "
        f"Δ|v|={res['ga_delta_v_km_s']:+.2f} | "
        f"NEP с {res['reactor_start_years']:.3f} лет | "
        f"t_650={res['focus_arrival_years']:.2f} лет | "
        f"v_f={res['final_v_km_s']:.1f} км/с | sun_ok={res['sun_distance_ok']}"
    )
