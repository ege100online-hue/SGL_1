"""
Полёт сценариев D–G: Starship (торможение) → СБ ± Venus GA ± ЯЭУ → 650 а.е.

D: Venus GA + SEP (без реактора).
E: Solar Oberth SEP → сброс СБ → NEP (без Венеры).
F: SEP-торможение → Venus GA → SEP → NEP.
G: как F, СБ с совместным охлаждением радиатором ЯЭУ у перигелия.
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
    FOCAL_DISTANCE_AU,
    GM_SUN,
    HOUSEKEEPING_POWER_W,
    MAX_MISSION_YEARS,
    MAX_STEPS,
    MIN_SUN_DISTANCE_AU,
    REACTOR_LIFE_YEARS,
    SECONDS_PER_DAY,
    SECONDS_PER_YEAR,
    THRUSTER_INPUT_POWER_W,
    THRUSTER_THRUST_N,
    MASS_FLOW_PER_THRUSTER_KG_S,
    earth_state,
)
from sim.params.hybrid import HybridConfig
from sim.params.planets import (
    GM_VENUS,
    OMEGA_VENUS,
    VENUS_APPROACH_AU,
    VENUS_FORBIDDEN_AU,
    VENUS_ORBIT_AU,
    VENUS_RADIUS_M,
)
from sim.params.solar import (
    n_thrusters_from_power,
    radiator_waste_capacity_w,
    solar_electric_power_w,
)
from sim.params.starship import departure_v_inf_m_s
from sim.venus_NEP.flight import (
    DT_APPROACH_VENUS_S,
    DT_CRUISE_S,
    DT_FAR_S,
    DT_NEAR_SUN_S,
    DT_NEAR_VENUS_S,
    DT_VERY_NEAR_VENUS_S,
    TRAJECTORY_AFTER_FLYBY_YEARS,
    VENUS_CLOSE_FLYBY_AU,
    VENUS_COAST_AU,
    VENUS_MAX_PREFERRED_AU,
    VENUS_MIN_FLYBY_AU,
    VENUS_PERIAPSIS_TARGET_AU,
    apply_fast_integration,
    apply_tune_integration,
    ballistic_perihelion_au,
    flyby_is_behind_venus,
    integration_dt,
    unit,
    venus_distance,
    venus_state,
)

VENUS_PHASE0_RAD = math.radians(314.86)


def set_venus_phase_deg(phase_deg: float) -> None:
    global VENUS_PHASE0_RAD
    VENUS_PHASE0_RAD = math.radians(phase_deg)
    import sim.venus_NEP.flight as vf
    vf.VENUS_PHASE0_RAD = VENUS_PHASE0_RAD


def initial_probe_state(v_inf_m_s: float) -> tuple[np.ndarray, np.ndarray]:
    r_e, v_e = earth_state(0.0)
    v_dep = -v_inf_m_s * unit(v_e)
    return r_e.copy(), v_e + v_dep


def heliocentric_apoapsis_au(pos: np.ndarray, vel: np.ndarray) -> float:
    """Афелий текущего конического сечения; inf на гиперболе."""
    r = float(np.linalg.norm(pos))
    v = float(np.linalg.norm(vel))
    if r <= 0 or v <= 0:
        return float("nan")
    inv_a = 2.0 / r - (v * v) / GM_SUN
    if inv_a <= 1e-18:
        return float("inf")
    a = 1.0 / inv_a
    if a <= 0:
        return float("inf")
    h = abs(pos[0] * vel[1] - pos[1] * vel[0])
    e_sq = 1.0 - (h * h) / (GM_SUN * a)
    e = math.sqrt(max(0.0, e_sq))
    return float(a * (1.0 + e) / AU_METERS)


def coast_time_and_speed_to_focus(
    pos: np.ndarray, vel: np.ndarray, r_target_m: float
) -> tuple[float, float]:
    """Время (с) и |v| (м/с) до r_target по двум телам. nan, если не долетает."""
    r = float(np.linalg.norm(pos))
    if r <= 0:
        return float("nan"), float("nan")
    if r >= r_target_m:
        return 0.0, float(np.linalg.norm(vel))
    h = pos[0] * vel[1] - pos[1] * vel[0]
    eps = 0.5 * float(np.dot(vel, vel)) - GM_SUN / r
    if eps <= 0.0:
        return float("nan"), float("nan")
    if float(np.dot(pos, vel)) <= 0.0:
        return float("nan"), float("nan")
    n = 500
    rs = np.linspace(r, r_target_m, n)
    inv_vr = np.empty(n)
    for i, ri in enumerate(rs):
        v2 = 2.0 * eps + 2.0 * GM_SUN / ri
        vt = abs(h) / ri
        vr2 = v2 - vt * vt
        if vr2 <= 1e-12:
            return float("nan"), float("nan")
        inv_vr[i] = 1.0 / math.sqrt(vr2)
    t = float(np.trapezoid(inv_vr, rs) if hasattr(np, "trapezoid") else np.trapz(inv_vr, rs))
    v_f = math.sqrt(max(0.0, 2.0 * eps + 2.0 * GM_SUN / r_target_m))
    return t, v_f


def acceleration(
    pos: np.ndarray,
    vel: np.ndarray,
    t: float,
    mass: float,
    thrust_n: float,
    thrust_sign: float,
    include_venus: bool,
) -> np.ndarray:
    r = np.linalg.norm(pos)
    a = np.zeros(2)
    if r > 0:
        a = a - GM_SUN / r**3 * pos
    if include_venus:
        r_v, _ = venus_state(t)
        r_rel = pos - r_v
        d_v = np.linalg.norm(r_rel)
        if d_v > VENUS_RADIUS_M:
            a = a - GM_VENUS / d_v**3 * r_rel
    if thrust_n > 0 and mass > 0:
        speed = np.linalg.norm(vel)
        if speed > 0:
            a = a + thrust_sign * (thrust_n / mass) * (vel / speed)
    return a


def rk4_step(
    pos, vel, t, dt, mass, thrust_n, thrust_sign, include_venus,
):
    def deriv(p, v, time):
        return v, acceleration(p, v, time, mass, thrust_n, thrust_sign, include_venus)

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


def available_power_w(
    cfg: HybridConfig,
    r_au: float,
    arrays_attached: bool,
    nep_on: bool,
) -> tuple[float, str]:
    p_sep = 0.0
    if arrays_attached:
        rad = (
            radiator_waste_capacity_w(cfg.reactor_electric_w)
            if cfg.shared_cooling
            else 0.0
        )
        p_sep = solar_electric_power_w(
            r_au, cfg.array_area_m2,
            shared_cooling=cfg.shared_cooling,
            radiator_waste_w=rad,
        )
    p_nep = cfg.reactor_electric_w if (nep_on and cfg.has_reactor) else 0.0
    if p_nep >= p_sep and p_nep > 0:
        return p_nep, "NEP"
    if p_sep > 0:
        return p_sep, "SEP"
    return 0.0, "none"


def simulate(
    cfg: HybridConfig,
    *,
    scenario: str,
    record_history: bool = True,
    record_boost_years: float = 3.0,
    full_mission: bool = True,
) -> dict:
    """
    scenario: D, E, F, G.
    D/F/G — Venus GA если баллистический перигелий < орбиты Венеры.
    E — без Венеры.
    F/G — ретроградная тяга на подлёте до GA/перигелия.
    """
    if not cfg.is_valid():
        raise ValueError(f"Невалидная конфигурация: {cfg}")

    use_venus = scenario in ("D", "F", "G")
    brake_inbound = scenario in ("F", "G")

    start_fuel = cfg.fuel_mass_kg
    fuel_mass = start_fuel
    array_mass = cfg.array_mass_kg
    arrays_attached = True
    dry_mass = cfg.dry_mass_with_arrays_kg
    mass = dry_mass + fuel_mass

    dep = departure_v_inf_m_s(mass, braking=True)
    v_inf = dep["v_inf_m_s"]
    pos, vel = initial_probe_state(v_inf)
    rp_ballistic = ballistic_perihelion_au(pos, vel)
    if use_venus:
        use_venus = bool(math.isfinite(rp_ballistic) and rp_ballistic < VENUS_ORBIT_AU)

    time = 0.0
    max_time = MAX_MISSION_YEARS * SECONDS_PER_YEAR
    boost_cutoff_s = record_boost_years * SECONDS_PER_YEAR

    reactor_start_t = float("nan")
    nep_on = False
    perihelion_passed = False
    min_r_sun = float(np.linalg.norm(pos))
    min_r_sun_t = 0.0
    jettison_t = float("nan")

    hist: dict[str, list] = {
        "t": [], "pos": [], "vel": [], "mass": [], "r_sun_au": [],
        "v_km_s": [], "d_ven_au": [], "m_dot": [], "thrusting": [],
        "traj_t": [], "power_w": [], "source": [],
    }

    t_fuel_out = float("nan")
    t_reactor_off = float("nan")
    reached_focus = False
    focus_arrival_t = float("nan")

    min_d_ven = float("inf")
    min_d_ven_t = 0.0
    flyby_passed = False
    v_after_flyby_km_s = float("nan")
    v_before_flyby_km_s = float("nan")
    v_at_min_flyby = float("nan")
    pos_at_min_d_ven = None
    r_sun_au_prev = float(np.linalg.norm(pos) / AU_METERS)
    rp_after_ga = float("nan")

    steps = 0
    while time < max_time and steps < MAX_STEPS:
        steps += 1
        d_ven = venus_distance(pos, time) if use_venus else float("inf")
        r_sun = float(np.linalg.norm(pos))
        r_sun_au = r_sun / AU_METERS

        outbound = float(np.dot(pos, vel)) > 0.0
        cruise = perihelion_passed and fuel_mass <= 0 and time >= min_r_sun_t + 0.5 * SECONDS_PER_YEAR
        include_venus = (
            use_venus and not flyby_passed
            and d_ven / AU_METERS < VENUS_APPROACH_AU and not cruise
        )

        # Сброс СБ на отлёте, когда мощность ЯЭУ выше, чем у СБ.
        # Сравнение радиусов шага здесь всегда ложно (r_prev обновляется
        # в конце шага), поэтому направление берётся из радиальной скорости.
        p_sep_now = 0.0
        if arrays_attached:
            p_sep_now = solar_electric_power_w(
                r_sun_au, cfg.array_area_m2,
                shared_cooling=cfg.shared_cooling,
                radiator_waste_w=(
                    radiator_waste_capacity_w(cfg.reactor_electric_w)
                    if cfg.shared_cooling else 0.0
                ),
            )
        if (
            cfg.has_reactor
            and arrays_attached
            and perihelion_passed
            and outbound
            and cfg.reactor_electric_w > p_sep_now
        ):
            arrays_attached = False
            mass -= array_mass
            dry_mass -= array_mass
            jettison_t = time
            nep_on = True
            if math.isnan(reactor_start_t):
                reactor_start_t = time

        reactor_life_s = (
            reactor_start_t + REACTOR_LIFE_YEARS * SECONDS_PER_YEAR
            if nep_on else float("inf")
        )
        if nep_on and time >= reactor_life_s:
            nep_on = False
            if math.isnan(t_reactor_off):
                t_reactor_off = reactor_life_s

        power_w, source = available_power_w(cfg, r_sun_au, arrays_attached, nep_on)
        n_cap = cfg.n_nep if (nep_on and cfg.has_reactor) else cfg.n_thrusters
        n_act = n_thrusters_from_power(power_w, n_cap, HOUSEKEEPING_POWER_W)

        near_ga_coast = (
            use_venus and d_ven < VENUS_COAST_AU * AU_METERS
            and not flyby_passed and not cruise
        )
        fuel_ok = fuel_mass > 0
        thrusting = n_act >= 1 and fuel_ok and not near_ga_coast and not cruise

        inbound_brake = (
            brake_inbound and thrusting and not perihelion_passed
            and (not use_venus or not flyby_passed)
        )
        if inbound_brake:
            rp_now = ballistic_perihelion_au(pos, vel)
            if math.isfinite(rp_now) and rp_now < MIN_SUN_DISTANCE_AU + 0.012:
                inbound_brake = False
        thrust_sign = -1.0 if inbound_brake else 1.0

        powerless_coast = (
            (not thrusting)
            and r_sun_au > 1.2
            and (not use_venus or flyby_passed or d_ven / AU_METERS > 0.2)
        )
        dt = integration_dt(d_ven, r_sun, cruise or powerless_coast, thrusting)
        vel_at_step_start = vel.copy()
        time_prev = time

        if thrusting:
            m_dot_nom = n_act * MASS_FLOW_PER_THRUSTER_KG_S
            thrust_nom = n_act * THRUSTER_THRUST_N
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
            if not fuel_ok and math.isnan(t_fuel_out):
                t_fuel_out = time

        pos, vel, checkpoints = rk4_step(
            pos, vel, time, dt, mass, thrust, thrust_sign, include_venus,
        )

        if use_venus and not flyby_passed:
            for cp_pos, cp_vel, cp_t in checkpoints:
                cp_d = venus_distance(cp_pos, cp_t)
                if cp_d < min_d_ven:
                    if math.isfinite(min_d_ven):
                        v_before_flyby_km_s = float(np.linalg.norm(vel_at_step_start) / 1000.0)
                    min_d_ven = cp_d
                    min_d_ven_t = cp_t
                    pos_at_min_d_ven = cp_pos.copy()
                    v_at_min_flyby = float(np.linalg.norm(cp_vel) / 1000.0)

        for cp_pos, _cp_vel, cp_t in checkpoints:
            cp_r = float(np.linalg.norm(cp_pos))
            if cp_r < min_r_sun:
                min_r_sun = cp_r
                min_r_sun_t = cp_t

        time += dt
        r_sun = float(np.linalg.norm(pos))
        r_sun_au = r_sun / AU_METERS

        if use_venus:
            d_ven = venus_distance(pos, time)
            if (
                not flyby_passed and math.isfinite(min_d_ven)
                and time > min_d_ven_t + 5 * SECONDS_PER_DAY
                and d_ven > min_d_ven * 1.05
            ):
                flyby_passed = True
                v_after_flyby_km_s = float(np.linalg.norm(vel) / 1000.0)
                rp_after_ga = ballistic_perihelion_au(pos, vel)

        if (
            not perihelion_passed
            and time > min_r_sun_t + 2 * SECONDS_PER_DAY
            and r_sun > min_r_sun * 1.002
            and min_r_sun / AU_METERS < 0.9
        ):
            perihelion_passed = True

        if not full_mission and time > 0.6 * SECONDS_PER_YEAR:
            break
        if not full_mission and use_venus and flyby_passed and (
            time > min_d_ven_t + 20 * SECONDS_PER_DAY
        ):
            break

        if (
            not thrusting
            and r_sun_au > 8.0
            and outbound
            and (n_act == 0)
        ):
            t_add, v_f = coast_time_and_speed_to_focus(pos, vel, FOCAL_DISTANCE_AU * AU_METERS)
            if math.isfinite(t_add):
                reached_focus = True
                focus_arrival_t = time + t_add
                time = focus_arrival_t
                vel = vel / (np.linalg.norm(vel) + 1e-30) * v_f
                pos = pos / (np.linalg.norm(pos) + 1e-30) * FOCAL_DISTANCE_AU * AU_METERS
                break

        if (
            not thrusting
            and fuel_mass <= 1.0
            and r_sun_au > 2.0
            and time > 1.0 * SECONDS_PER_YEAR
        ):
            ra = heliocentric_apoapsis_au(pos, vel)
            if math.isfinite(ra) and ra < FOCAL_DISTANCE_AU * 0.995:
                break

        v_km_s = float(np.linalg.norm(vel) / 1000.0)
        if record_history:
            hist["t"].append(time)
            hist["vel"].append(vel.copy())
            hist["mass"].append(mass)
            hist["r_sun_au"].append(r_sun_au)
            hist["v_km_s"].append(v_km_s)
            hist["d_ven_au"].append(d_ven / AU_METERS if use_venus else float("nan"))
            hist["m_dot"].append(m_dot)
            hist["thrusting"].append(1.0 if thrusting else 0.0)
            hist["power_w"].append(power_w)
            hist["source"].append(source)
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

    flyby_behind = (
        pos_at_min_d_ven is not None and use_venus
        and flyby_is_behind_venus(pos_at_min_d_ven, min_d_ven_t)
    )
    sun_ok = (min_r_sun / AU_METERS) >= MIN_SUN_DISTANCE_AU * 0.99

    return {
        "config": cfg,
        "scenario": scenario,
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
            t_reactor_off / SECONDS_PER_YEAR if not math.isnan(t_reactor_off) else float("nan")
        ),
        "reactor_start_years": (
            reactor_start_t / SECONDS_PER_YEAR if not math.isnan(reactor_start_t) else float("nan")
        ),
        "jettison_years": (
            jettison_t / SECONDS_PER_YEAR if not math.isnan(jettison_t) else float("nan")
        ),
        "final_v_km_s": float(np.linalg.norm(vel) / 1000.0),
        "final_r_au": float(np.linalg.norm(pos) / AU_METERS),
        "sim_years": time / SECONDS_PER_YEAR,
        "steps": steps,
        "n_thrusters": cfg.n_thrusters,
        "dry_mass_kg": cfg.dry_mass_with_arrays_kg,
        "wet_mass_kg": cfg.wet_mass_kg,
        "array_area_m2": cfg.array_area_m2,
        "v_inf_km_s": v_inf / 1000.0,
        "ballistic_perihelion_au": rp_ballistic,
        "use_venus_ga": use_venus,
        "min_r_sun_au": min_r_sun / AU_METERS,
        "min_r_sun_t_years": min_r_sun_t / SECONDS_PER_YEAR,
        "perihelion_passed": perihelion_passed,
        "rp_after_ga_au": rp_after_ga,
        "sun_distance_ok": sun_ok,
        "venus_phase_deg": math.degrees(VENUS_PHASE0_RAD),
        "flyby_passed": flyby_passed,
        "flyby_behind": flyby_behind,
        "min_d_ven_au": min_d_ven / AU_METERS if math.isfinite(min_d_ven) else float("nan"),
        "min_d_ven_t_years": min_d_ven_t / SECONDS_PER_YEAR if use_venus else float("nan"),
        "v_at_flyby_km_s": v_at_min_flyby,
        "v_before_flyby_km_s": v_before_flyby_km_s,
        "v_after_flyby_km_s": v_after_flyby_km_s,
        "ga_delta_v_km_s": (
            v_after_flyby_km_s - v_before_flyby_km_s
            if not math.isnan(v_after_flyby_km_s) and not math.isnan(v_before_flyby_km_s)
            else float("nan")
        ),
    }


def _phase_score(r: dict, scenario: str = "D") -> float | None:
    if not r["use_venus_ga"]:
        return 0.0
    d = r["min_d_ven_au"]
    if not r["flyby_passed"] or not math.isfinite(d):
        return None
    if d < VENUS_MIN_FLYBY_AU or d > VENUS_CLOSE_FLYBY_AU:
        return None
    if r["flyby_behind"]:
        return None
    t_ga = r["min_d_ven_t_years"]
    t_ga_max = 0.45 if scenario in ("F", "G", "D") else 0.28
    if not math.isfinite(t_ga) or t_ga > t_ga_max:
        return None
    rp = r["rp_after_ga_au"]
    if not math.isfinite(rp):
        rp = r["ballistic_perihelion_au"]
    if rp < MIN_SUN_DISTANCE_AU + 0.005:
        return None
    score = abs(d - VENUS_PERIAPSIS_TARGET_AU) * 25.0
    if d > VENUS_MAX_PREFERRED_AU:
        score += 8.0 * (d - VENUS_MAX_PREFERRED_AU)
    score += 4.0 * abs(rp - (MIN_SUN_DISTANCE_AU + 0.01))
    return score


def tune_venus_phase(
    cfg: HybridConfig,
    scenario: str,
    phase_center_deg: float = 314.86,
    phase_window_deg: float = 1.5,
    step_deg: float = 0.15,
    allow_global: bool = True,
) -> float:
    best_phase = phase_center_deg
    best_score = float("inf")
    found = False
    phase = phase_center_deg - phase_window_deg
    while phase <= phase_center_deg + phase_window_deg + 1e-9:
        set_venus_phase_deg(float(phase))
        r = simulate(cfg, scenario=scenario, record_history=False, full_mission=False)
        score = _phase_score(r, scenario)
        if score is not None and score < best_score:
            best_score = score
            best_phase = float(phase)
            found = True
        phase += step_deg
    if not found and allow_global:
        for ph in range(0, 360, 4):
            set_venus_phase_deg(float(ph))
            r = simulate(cfg, scenario=scenario, record_history=False, full_mission=False)
            score = _phase_score(r, scenario)
            if score is not None and score < best_score:
                best_score = score
                best_phase = float(ph)
                found = True
        if found:
            return tune_venus_phase(
                cfg, scenario, best_phase, 3.0, 0.25, allow_global=False
            )
    set_venus_phase_deg(best_phase)
    return best_phase


def accept_result(r: dict, scenario: str) -> bool:
    if not r.get("reached_focus") or not r.get("sun_distance_ok"):
        return False
    if scenario in ("D", "F", "G") and r.get("use_venus_ga"):
        d = r.get("min_d_ven_au", float("nan"))
        if not (
            r.get("flyby_passed")
            and not r.get("flyby_behind", True)
            and math.isfinite(d)
            and VENUS_MIN_FLYBY_AU < d <= 0.05
        ):
            return False
    return True
