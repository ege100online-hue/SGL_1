"""
Оркестрация 6C: перебор топливо × N с подбором фазы Венеры,
графики в img/, точки перебора в sweep_opt.npz.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.params.common import (
    AU_METERS,
    EARTH_ORBIT_AU,
    FOCAL_DISTANCE_AU,
    MIN_SUN_DISTANCE_AU,
    OMEGA_EARTH,
    ProbeConfig,
    SECONDS_PER_DAY,
    SECONDS_PER_YEAR,
    config_from_n_thrusters,
)
from sim.params.planets import VENUS_ORBIT_AU
from sim.venus_NEP import flight as fl

OUT_DIR = Path(__file__).resolve().parent
IMG_DIR = OUT_DIR / "img"
DATA_DIR = OUT_DIR

# Окно: мокрая масса с перигелием заметно выше 0.2 а.е.,
# чтобы тесный тормозной GA у Венеры не нарушал пол 0.2 а.е.
WET_MIN_KG = 60_000.0
WET_MAX_KG = 100_000.0
FUEL_MIN_KG = 55_000.0
FUEL_MAX_KG = 90_000.0
FUEL_STEP_KG = 5_000.0

N_THR_MIN = 40
N_THR_MAX = 80
N_THR_STEP = 5

PHASE_HINT0_DEG = 314.86
PHASE_WINDOW_FIRST_DEG = 2.0
PHASE_WINDOW_WARM_DEG = 1.0
PHASE_STEP_DEG = 0.05
# Переиспользуем только уже тесные пролёты (~3–15 R_Venus)
PHASE_REUSE_D_MIN = 1.5 * 0.00008 / 2.0   # ~1.5 R (чуть выше запрета)
PHASE_REUSE_D_MAX = 15.0 * 0.00008 / 2.0  # ~15 R
# Принимаем в оптимум только достаточно тесные GA
MAX_ACCEPT_D_AU = 25.0 * 0.00008 / 2.0    # ~25 R_Venus


def _accept(res: dict) -> bool:
    if not res.get("reached_focus", False):
        return False
    if res["min_r_sun_au"] < MIN_SUN_DISTANCE_AU * 0.99:
        return False
    if not res.get("use_venus_ga", False):
        return True
    d = res.get("min_d_ven_au", float("nan"))
    return (
        res.get("flyby_passed", False)
        and not res.get("flyby_behind", True)
        and math.isfinite(d)
        and fl.VENUS_MIN_FLYBY_AU < d <= MAX_ACCEPT_D_AU
        and res.get("min_d_ven_t_years", 1.0) < 0.28
    )


def _ga_ok_for_reuse(res: dict) -> bool:
    d = res.get("min_d_ven_au", float("nan"))
    return (
        res.get("flyby_passed", False)
        and not res.get("flyby_behind", True)
        and math.isfinite(d)
        and PHASE_REUSE_D_MIN <= d <= PHASE_REUSE_D_MAX
        and res.get("min_d_ven_t_years", 1.0) < 0.28
        and res["min_r_sun_au"] >= MIN_SUN_DISTANCE_AU * 0.99
    )


def tune_and_fly(
    cfg: ProbeConfig,
    phase_hint: float,
    *,
    first: bool = False,
) -> tuple[dict, float]:
    if not first:
        fl.apply_fast_integration()
        fl.VENUS_PHASE0_RAD = math.radians(phase_hint)
        res = fl.simulate(cfg, record_history=False, full_mission=True)
        if _ga_ok_for_reuse(res) and _accept(res):
            return res, phase_hint

    fl.apply_tune_integration()
    phase = fl.tune_venus_phase(
        cfg,
        phase_center_deg=phase_hint,
        phase_window_deg=(
            PHASE_WINDOW_FIRST_DEG if first else PHASE_WINDOW_WARM_DEG
        ),
        step_deg=PHASE_STEP_DEG if not first else 0.25,
        refine=True,
        full_circle=first,
    )
    fl.apply_fast_integration()
    fl.VENUS_PHASE0_RAD = math.radians(phase)
    res = fl.simulate(cfg, record_history=False, full_mission=True)

    # Если локальное окно не дало тесный GA — полный круг ещё раз
    if not _accept(res):
        fl.apply_tune_integration()
        phase = fl.tune_venus_phase(
            cfg,
            phase_center_deg=phase_hint,
            phase_window_deg=2.0,
            step_deg=0.25,
            refine=True,
            full_circle=True,
        )
        fl.apply_fast_integration()
        fl.VENUS_PHASE0_RAD = math.radians(phase)
        res = fl.simulate(cfg, record_history=False, full_mission=True)

    return res, phase


def sweep_grid(
    fuels: np.ndarray,
    n_list: np.ndarray,
    *,
    phase_hint0: float = PHASE_HINT0_DEG,
    label: str = "перебор",
) -> dict:
    times = np.full((len(fuels), len(n_list)), np.nan)
    wet = np.full((len(fuels), len(n_list)), np.nan)
    fuel_out = np.full((len(fuels), len(n_list)), np.nan)
    v_inf = np.full((len(fuels), len(n_list)), np.nan)
    phases = np.full((len(fuels), len(n_list)), np.nan)
    ga_dv = np.full((len(fuels), len(n_list)), np.nan)
    min_d = np.full((len(fuels), len(n_list)), np.nan)
    t_ga = np.full((len(fuels), len(n_list)), np.nan)
    final_v = np.full((len(fuels), len(n_list)), np.nan)
    rp_ball = np.full((len(fuels), len(n_list)), np.nan)
    min_r = np.full((len(fuels), len(n_list)), np.nan)

    best: dict | None = None
    phase_hint = phase_hint0
    t0 = time.time()
    evaluated = 0
    first = True

    for i, fuel in enumerate(fuels):
        row_phase = phase_hint
        for j, n in enumerate(n_list):
            cfg = config_from_n_thrusters(float(fuel), int(n))
            if not cfg.is_valid() or cfg.n_thrusters != int(n):
                continue
            if not (WET_MIN_KG - 1e-6 <= cfg.wet_mass_kg <= WET_MAX_KG + 1e-6):
                continue

            evaluated += 1
            res, phase = tune_and_fly(cfg, row_phase, first=first)
            first = False
            row_phase = phase
            phase_hint = phase

            phases[i, j] = phase
            wet[i, j] = cfg.wet_mass_kg
            v_inf[i, j] = res["v_inf_km_s"]
            fuel_out[i, j] = res["fuel_out_years"]
            ga_dv[i, j] = res["ga_delta_v_km_s"]
            min_d[i, j] = res["min_d_ven_au"]
            t_ga[i, j] = res["min_d_ven_t_years"]
            final_v[i, j] = res["final_v_km_s"]
            rp_ball[i, j] = res["ballistic_perihelion_au"]
            min_r[i, j] = res["min_r_sun_au"]

            if not _accept(res):
                t_str = "—"
                mark = ""
            else:
                t_arr = float(res["focus_arrival_years"])
                times[i, j] = t_arr
                t_str = f"{t_arr:.2f}"
                if best is None or t_arr < best["focus_arrival_years"]:
                    best = {
                        "fuel_mass_kg": float(fuel),
                        "reactor_electric_w": cfg.reactor_electric_w,
                        "reactor_electric_kw": cfg.reactor_electric_kw,
                        "n_thrusters": int(n),
                        "wet_mass_kg": cfg.wet_mass_kg,
                        "dry_mass_kg": cfg.dry_mass_kg,
                        "focus_arrival_years": t_arr,
                        "fuel_out_years": float(res["fuel_out_years"]),
                        "reactor_off_years": float(res["reactor_off_years"]),
                        "reactor_start_years": float(res["reactor_start_years"]),
                        "final_v_km_s": float(res["final_v_km_s"]),
                        "v_inf_km_s": float(res["v_inf_km_s"]),
                        "venus_phase_deg": phase,
                        "ga_delta_v_km_s": float(res["ga_delta_v_km_s"]),
                        "min_d_ven_au": float(res["min_d_ven_au"]),
                        "min_d_ven_t_years": float(res["min_d_ven_t_years"]),
                        "ballistic_perihelion_au": float(res["ballistic_perihelion_au"]),
                        "min_r_sun_au": float(res["min_r_sun_au"]),
                        "burn_years_nominal": cfg.burn_time_years(),
                    }
                    mark = "  (лучшее)"
                else:
                    mark = ""

            print(
                f"[{evaluated}] fuel={fuel/1000:.0f} т  N={int(n):3d}  "
                f"wet={cfg.wet_mass_kg/1000:.1f} т  "
                f"rp={res['ballistic_perihelion_au']:.3f}  "
                f"φ={phase:6.2f}°  d_GA={res['min_d_ven_au']:.4f}  "
                f"t_650={t_str}{mark}"
            )

        print(f"  — строка fuel={fuel/1000:.0f} т, фаза≈{row_phase:.2f}°")

    elapsed = time.time() - t0
    print(f"{label}: {evaluated} точек за {elapsed:.1f} с")
    if best:
        print(
            f"Оптимум: fuel={best['fuel_mass_kg']/1000:.2f} т, "
            f"N={best['n_thrusters']}, φ={best['venus_phase_deg']:.2f}°, "
            f"t={best['focus_arrival_years']:.3f} лет"
        )

    return {
        "fuel_masses_kg": fuels,
        "n_thrusters": n_list,
        "times_years": times,
        "wet_mass_kg": wet,
        "fuel_out_years": fuel_out,
        "v_inf_km_s": v_inf,
        "venus_phase_deg": phases,
        "ga_delta_v_km_s": ga_dv,
        "min_d_ven_au": min_d,
        "min_d_ven_t_years": t_ga,
        "final_v_km_s": final_v,
        "ballistic_perihelion_au": rp_ball,
        "min_r_sun_au": min_r,
        "best": best,
        "elapsed_s": elapsed,
        "evaluated": evaluated,
    }


def save_sweep_npz(result: dict, out_path: Path) -> Path:
    best = result.get("best") or {}
    np.savez_compressed(
        out_path,
        fuel_masses_kg=result["fuel_masses_kg"],
        n_thrusters=result["n_thrusters"],
        times_years=result["times_years"],
        wet_mass_kg=result["wet_mass_kg"],
        fuel_out_years=result.get("fuel_out_years", np.array([])),
        v_inf_km_s=result.get("v_inf_km_s", np.array([])),
        venus_phase_deg=result.get("venus_phase_deg", np.array([])),
        ga_delta_v_km_s=result.get("ga_delta_v_km_s", np.array([])),
        min_d_ven_au=result.get("min_d_ven_au", np.array([])),
        min_d_ven_t_years=result.get("min_d_ven_t_years", np.array([])),
        final_v_km_s=result.get("final_v_km_s", np.array([])),
        ballistic_perihelion_au=result.get("ballistic_perihelion_au", np.array([])),
        min_r_sun_au=result.get("min_r_sun_au", np.array([])),
        best_fuel_mass_kg=best.get("fuel_mass_kg", np.nan),
        best_n_thrusters=best.get("n_thrusters", -1),
        best_wet_mass_kg=best.get("wet_mass_kg", np.nan),
        best_focus_arrival_years=best.get("focus_arrival_years", np.nan),
        best_reactor_electric_w=best.get("reactor_electric_w", np.nan),
        best_fuel_out_years=best.get("fuel_out_years", np.nan),
        best_v_inf_km_s=best.get("v_inf_km_s", np.nan),
        best_final_v_km_s=best.get("final_v_km_s", np.nan),
        best_venus_phase_deg=best.get("venus_phase_deg", np.nan),
        best_ga_delta_v_km_s=best.get("ga_delta_v_km_s", np.nan),
        best_min_d_ven_au=best.get("min_d_ven_au", np.nan),
        best_min_d_ven_t_years=best.get("min_d_ven_t_years", np.nan),
        best_ballistic_perihelion_au=best.get("ballistic_perihelion_au", np.nan),
        best_min_r_sun_au=best.get("min_r_sun_au", np.nan),
        elapsed_s=result.get("elapsed_s", np.nan),
        evaluated=result.get("evaluated", 0),
    )
    return out_path


def save_heatmap_fuel_n(result: dict, out_path: Path) -> Path:
    fuels_t = result["fuel_masses_kg"] / 1000.0
    n_list = result["n_thrusters"]
    times = result["times_years"].copy()
    times[~np.isfinite(times)] = np.nan

    fig, ax = plt.subplots(figsize=(10, 6))
    pcm = ax.pcolormesh(n_list, fuels_t, times, shading="auto", cmap="viridis_r")
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label("Время до 650 а.е., лет")

    best = result.get("best")
    if best is not None:
        ax.plot(
            best["n_thrusters"],
            best["fuel_mass_kg"] / 1000.0,
            "o", color="red", ms=11, zorder=5,
            label=(
                f"оптимум: {best['focus_arrival_years']:.2f} лет\n"
                f"топливо {best['fuel_mass_kg']/1000:.1f} т, "
                f"N={best['n_thrusters']}, "
                f"φ={best['venus_phase_deg']:.1f}°"
            ),
        )
        ax.legend(fontsize=8, loc="best")

    ax.set_xlabel("Число двигателей NEXT")
    ax.set_ylabel("Масса топлива, т")
    ax.set_title("6C Venus + NEP: время до 650 а.е. (топливо × N)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_time_vs_wet(result: dict, out_path: Path, xlim_max_t: float | None = 105.0) -> Path:
    fuels = result["fuel_masses_kg"]
    times = result["times_years"]
    wet = result["wet_mass_kg"]

    wet_pts, t_pts = [], []
    for i, _fuel in enumerate(fuels):
        row = times[i, :]
        if not np.any(np.isfinite(row)):
            continue
        j = int(np.nanargmin(row))
        wet_pts.append(wet[i, j] / 1000.0)
        t_pts.append(row[j])

    fig, ax = plt.subplots(figsize=(10, 5.5))
    if wet_pts:
        wet_pts = np.array(wet_pts)
        t_pts = np.array(t_pts)
        order = np.argsort(wet_pts)
        wet_pts, t_pts = wet_pts[order], t_pts[order]
        ax.plot(wet_pts, t_pts, "o-", color="C0", ms=5, label="Лучший N при данном топливе")

    best = result.get("best")
    if best is not None:
        ax.plot(
            best["wet_mass_kg"] / 1000.0,
            best["focus_arrival_years"],
            "o", color="red", ms=11, zorder=5,
            label=(
                f"оптимум: {best['focus_arrival_years']:.2f} лет @ "
                f"{best['wet_mass_kg']/1000:.1f} т"
            ),
        )

    if wet_pts is not None and len(wet_pts) and xlim_max_t is not None:
        ax.set_xlim(left=max(0.0, float(np.min(wet_pts)) - 1.0), right=xlim_max_t)

    ax.set_xlabel("Стартовая (мокрая) масса зонда, т")
    ax.set_ylabel("Время полёта до 650 а.е., лет")
    ax.set_title("6C Venus + NEP: длительность от стартовой массы")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_velocity_plot(result: dict, out_path: Path, title: str) -> Path:
    h = result["history"]
    t_years = h["t"] / SECONDS_PER_YEAR
    v = h["v_km_s"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_years, v, color="C0", label="|v| гелиоцентрическая")
    if np.isfinite(result["min_d_ven_t_years"]):
        ax.axvline(
            result["min_d_ven_t_years"], color="C4", ls="-", lw=1.0,
            label=f"GA Венера ({result['min_d_ven_t_years']:.2f} лет)",
        )
    if np.isfinite(result["min_r_sun_t_years"]):
        ax.axvline(
            result["min_r_sun_t_years"], color="C5", ls="--", lw=0.9,
            label=f"перигелий ({result['min_r_sun_t_years']:.2f} лет)",
        )
    if np.isfinite(result["reactor_start_years"]):
        ax.axvline(
            result["reactor_start_years"], color="C6", ls=":", lw=0.9,
            label=f"старт NEP ({result['reactor_start_years']:.2f} лет)",
        )
    if np.isfinite(result["fuel_out_years"]):
        ax.axvline(
            result["fuel_out_years"], color="C1", ls="--", lw=0.9,
            label=f"топливо кончилось ({result['fuel_out_years']:.2f} лет)",
        )
    if result["reached_focus"]:
        ax.axvline(
            result["focus_arrival_years"], color="C2", ls="-.", lw=0.9,
            label=f"650 а.е. ({result['focus_arrival_years']:.1f} лет)",
        )
    ax.set_xlabel("Время, годы")
    ax.set_ylabel("Скорость относительно Солнца, км/с")
    ax.set_title(title)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_distance_plot(result: dict, out_path: Path, title: str) -> Path:
    h = result["history"]
    t_years = h["t"] / SECONDS_PER_YEAR
    r = h["r_sun_au"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_years, r, color="C1", label="Расстояние от Солнца")
    ax.axhline(
        FOCAL_DISTANCE_AU, color="gray", ls="--", lw=0.9,
        label=f"СГЛ ({FOCAL_DISTANCE_AU:.0f} а.е.)",
    )
    ax.axhline(
        VENUS_ORBIT_AU, color="C4", ls=":", lw=0.8, alpha=0.7,
        label=f"орбита Венеры ({VENUS_ORBIT_AU:.2f} а.е.)",
    )
    ax.axhline(
        MIN_SUN_DISTANCE_AU, color="C3", ls=":", lw=0.8, alpha=0.7,
        label=f"мин. r ({MIN_SUN_DISTANCE_AU:.1f} а.е.)",
    )
    if np.isfinite(result["min_d_ven_t_years"]):
        ax.axvline(
            result["min_d_ven_t_years"], color="C4", ls="-", lw=1.0,
            label=f"GA ({result['min_d_ven_t_years']:.2f} лет)",
        )
    if np.isfinite(result["fuel_out_years"]):
        ax.axvline(
            result["fuel_out_years"], color="C0", ls="--", lw=0.9,
            label=f"топливо кончилось ({result['fuel_out_years']:.2f} лет)",
        )
    if result["reached_focus"]:
        ax.axvline(
            result["focus_arrival_years"], color="C2", ls="-.", lw=0.9,
            label=f"прибытие ({result['focus_arrival_years']:.1f} лет)",
        )
    ax.set_xlabel("Время, годы")
    ax.set_ylabel("Расстояние от Солнца, а.е.")
    ax.set_title(title)
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_boost_gif(
    result: dict,
    out_path: Path,
    fps: int = 24,
    frame_dt_days: float | None = 0.5,
    title: str = "6C: Venus GA + перигелий + NEP",
    fixed_r_max_au: float | None = 1.2,
    stop_at_r_au: float | None = 1.15,
) -> Path:
    h = result["history"]
    if len(h["pos"]) < 2:
        raise ValueError("Недостаточно точек траектории для GIF")

    pos_au = h["pos"] / AU_METERS
    n_pos = len(pos_au)
    if "traj_t" in h and len(h["traj_t"]) == n_pos:
        t_years = h["traj_t"] / SECONDS_PER_YEAR
    else:
        t_years = h["t"][:n_pos] / SECONDS_PER_YEAR

    r_sun = np.linalg.norm(pos_au, axis=1)
    t_end = float(t_years[-1])
    if stop_at_r_au is not None:
        # Показать до второго пересечения ~1 а.е. после перигелия
        past_peri = False
        for i in range(len(r_sun)):
            if r_sun[i] < 0.4:
                past_peri = True
            if past_peri and r_sun[i] >= float(stop_at_r_au):
                t_end = float(t_years[i])
                break

    if frame_dt_days is not None and frame_dt_days > 0:
        dt_y = frame_dt_days * SECONDS_PER_DAY / SECONDS_PER_YEAR
        t_frames = np.arange(0.0, t_end + 0.5 * dt_y, dt_y)
        if len(t_frames) < 2 or t_frames[-1] < t_end - 0.5 * dt_y:
            t_frames = np.append(t_frames, t_end)
        t_frames = t_frames[t_frames <= t_end + 1e-12]
    else:
        t_frames = np.linspace(0.0, t_end, 120)

    x_f = np.interp(t_frames, t_years, pos_au[:, 0])
    y_f = np.interp(t_frames, t_years, pos_au[:, 1])
    pos_f = np.column_stack([x_f, y_f])
    v_all = h["v_km_s"][: min(n_pos, len(h["v_km_s"]))]
    t_v = h["t"][: len(v_all)] / SECONDS_PER_YEAR
    v_f = np.interp(t_frames, t_v, v_all)
    r_f = np.linalg.norm(pos_f, axis=1)

    ang_e = OMEGA_EARTH * (t_frames * SECONDS_PER_YEAR)
    earth_f = np.column_stack([
        EARTH_ORBIT_AU * np.cos(ang_e),
        EARTH_ORBIT_AU * np.sin(ang_e),
    ])
    ang_v = fl.OMEGA_VENUS * (t_frames * SECONDS_PER_YEAR) + fl.VENUS_PHASE0_RAD
    ven_f = np.column_stack([
        VENUS_ORBIT_AU * np.cos(ang_v),
        VENUS_ORBIT_AU * np.sin(ang_v),
    ])

    r_max = float(fixed_r_max_au) if fixed_r_max_au else 1.2

    fig, ax = plt.subplots(figsize=(8, 8))
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.plot(
        EARTH_ORBIT_AU * np.cos(theta), EARTH_ORBIT_AU * np.sin(theta),
        ls=":", color="C2", alpha=0.5, label="Орбита Земли",
    )
    ax.plot(
        VENUS_ORBIT_AU * np.cos(theta), VENUS_ORBIT_AU * np.sin(theta),
        ls=":", color="C4", alpha=0.5, label="Орбита Венеры",
    )
    ax.plot(
        MIN_SUN_DISTANCE_AU * np.cos(theta), MIN_SUN_DISTANCE_AU * np.sin(theta),
        ls=":", color="C3", alpha=0.4, label="r=0.2 а.е.",
    )
    ax.plot(0, 0, "o", color="gold", ms=10, zorder=5, label="Солнце")

    trail, = ax.plot([], [], "-", color="C0", lw=1.2, label="Зонд")
    probe, = ax.plot([], [], "o", color="C0", ms=8, zorder=7)
    earth, = ax.plot([], [], "s", color="C2", ms=7, zorder=6, label="Земля")
    venus, = ax.plot([], [], "o", color="C4", ms=9, zorder=6, label="Венера")
    txt = ax.text(
        0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
    )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-r_max, r_max)
    ax.set_ylim(-r_max, r_max)
    ax.set_xlabel("x, а.е.")
    ax.set_ylabel("y, а.е.")
    ax.grid(True, alpha=0.35)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper right")

    def update(k: int):
        seg = pos_f[: k + 1]
        trail.set_data(seg[:, 0], seg[:, 1])
        probe.set_data([pos_f[k, 0]], [pos_f[k, 1]])
        earth.set_data([earth_f[k, 0]], [earth_f[k, 1]])
        venus.set_data([ven_f[k, 0]], [ven_f[k, 1]])
        txt.set_text(
            f"t = {t_frames[k]:.3f} лет  |  r = {r_f[k]:.3f} а.е.  |  |v| = {v_f[k]:.1f} км/с"
        )
        return trail, probe, earth, venus, txt

    anim = animation.FuncAnimation(
        fig, update, frames=len(t_frames), interval=1000 / fps, blit=True,
    )
    anim.save(out_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return out_path


def write_summary(sweep: dict, flight: dict, out_path: Path) -> Path:
    best = sweep["best"]
    cfg: ProbeConfig = flight["config"]
    dep = flight["departure"]
    au_per_year = flight["final_v_km_s"] * 1000 / AU_METERS * SECONDS_PER_YEAR
    t6a = 34.28
    t6b = 32.01

    lines = [
        "=== 6C Venus + NEP — сводка ===",
        "",
        "Схема: Starship (торможение) → Venus GA (спереди) → Low Perihelion → NEP → SGL",
        "",
        "Метод:",
        f"  перебор: мокрая масса {WET_MIN_KG/1000:.0f}…{WET_MAX_KG/1000:.0f} т, "
        f"N = {N_THR_MIN}…{N_THR_MAX} (шаг {N_THR_STEP});",
        f"  топливо {FUEL_MIN_KG/1000:.0f}…{FUEL_MAX_KG/1000:.0f} т (шаг "
        f"{FUEL_STEP_KG/1000:.0f} т), только точки внутри окна по мокрой массе;",
        "  после торможения Starship — оценка перигелия; если ниже орбиты Венеры",
        "  (0.723 а.е.) — тесный GA спереди (~3–12 R_Venus, торможение);",
        "  NEP у перигелия (≥ 0.2 а.е.);",
        f"  фаза Венеры около φ≈{PHASE_HINT0_DEG:.2f}°; критерий — min t(650 а.е.).",
        f"  Точек: {sweep['evaluated']}, время перебора {sweep['elapsed_s']:.1f} с.",
        "",
        "Starship v3 (торможение с НОО, Циолковский):",
        f"  сухая масса Ship:     {dep['ship_dry_kg']/1000:.0f} т",
        f"  топливо Ship:         {dep['ship_propellant_kg']/1000:.0f} т",
        f"  Isp вакуум:           {dep['isp_s']:.0f} с",
        f"  Δv торможения:        {dep['delta_v_m_s']/1000:.2f} км/с",
        f"  v∞ зонда:             {flight['v_inf_km_s']:.2f} км/с (ретроградный)",
        f"  баллист. перигелий:   {flight['ballistic_perihelion_au']:.4f} а.е.",
        f"  ниже орбиты Венеры:   {'да' if flight['perihelion_below_venus'] else 'нет'}",
        "",
        "Оптимальная конфигурация зонда:",
        f"  топливо (Xe):         {cfg.fuel_mass_kg/1000:.2f} т",
        f"  число NEXT:           {cfg.n_thrusters}",
        f"  мощность ЯЭУ:         {cfg.reactor_electric_kw:.1f} кВтэ",
        f"  масса ЯЭУ (α=8.8):    {cfg.reactor_mass_kg:.0f} кг",
        f"  масса NEXT:           {cfg.thrusters_mass_kg:.0f} кг",
        f"  конструкция (0.08):   {cfg.structure_mass_kg:.0f} кг",
        f"  ПН + лазер:           {99+150} кг",
        f"  сухая масса:          {cfg.dry_mass_kg:.0f} кг ({cfg.dry_mass_kg/1000:.2f} т)",
        f"  мокрая масса:         {cfg.wet_mass_kg:.0f} кг ({cfg.wet_mass_kg/1000:.2f} т)",
        f"  тяга суммарная:       {cfg.total_thrust_n:.3f} Н",
        f"  номинал выгорания:    {cfg.burn_time_years():.2f} лет",
        "",
        "Гравитационный манёвр у Венеры:",
        f"  фаза Венеры:          {flight['venus_phase_deg']:.2f}°",
        f"  время пролёта:        {flight['min_d_ven_t_years']:.3f} лет",
        f"  мин. дистанция:       {flight['min_d_ven_au']:.5f} а.е. "
        f"(≈{flight['min_d_ven_au'] / (0.00008/2):.1f} R_Venus)",
        f"  сторона пролёта:      {'сзади (разгон)' if flight['flyby_behind'] else 'спереди (торможение)'}",
        f"  |v| до / после:       {flight['v_before_flyby_km_s']:.2f} / "
        f"{flight['v_after_flyby_km_s']:.2f} км/с "
        f"(Δ|v|={flight['ga_delta_v_km_s']:+.2f})",
        f"  перигелий после GA:   {flight['rp_after_ga_au']:.4f} а.е.",
        f"  факт. мин. r☉:        {flight['min_r_sun_au']:.4f} а.е. "
        f"({'OK ≥ 0.2' if flight['sun_distance_ok'] else 'НАРУШЕНИЕ'})",
        "",
        "Результаты полёта:",
        f"  старт NEP (ЯЭУ):      {flight['reactor_start_years']:.3f} лет",
        f"  топливо кончилось:    {flight['fuel_out_years']:.3f} лет",
        f"  выключение ЯЭУ:       {flight['reactor_off_years']:.1f} лет "
        f"(ресурс {10.0:.0f} лет от старта NEP)",
        f"  достижение 650 а.е.:  {flight['focus_arrival_years']:.2f} лет",
        f"  |v| на 650 а.е.:      {flight['final_v_km_s']:.2f} км/с",
        f"  |v| конечная (а.е./г): {au_per_year:.2f}",
        "",
        f"Сравнение с 6A (прямой NEP, {t6a:.2f} лет):",
        f"  Δt ≈ {flight['focus_arrival_years'] - t6a:+.2f} лет относительно 6A.",
        f"Сравнение с 6B (Jupiter GA, {t6b:.2f} лет):",
        f"  Δt ≈ {flight['focus_arrival_years'] - t6b:+.2f} лет относительно 6B.",
        "",
        "Вывод:",
        "  Тесный пролёт у Венеры (~7.6 R vs прежние ~67 R) сильнее снижает",
        "  перигелий (0.238 → 0.226 а.е.), но t_650 чуть хуже (~48.0 vs 47.6 лет):",
        "  дополнительное торможение GA уменьшает энергию орбиты, а низкотяговый",
        "  NEP у перигелия не отыгрывает это через Оберт. Полное торможение",
        "  Starship по-прежнему доминирует; 6C заметно медленнее 6A и 6B.",
        "",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    fuels = np.arange(FUEL_MIN_KG, FUEL_MAX_KG + 0.5 * FUEL_STEP_KG, FUEL_STEP_KG)
    n_list = np.arange(N_THR_MIN, N_THR_MAX + 1, N_THR_STEP, dtype=int)

    print(
        f"=== 6C: перебор wet {WET_MIN_KG/1000:.0f}…{WET_MAX_KG/1000:.0f} т, "
        f"N={N_THR_MIN}…{N_THR_MAX}, φ≈{PHASE_HINT0_DEG:.1f}° ==="
    )
    sweep = sweep_grid(
        fuels, n_list, phase_hint0=PHASE_HINT0_DEG, label="Перебор",
    )
    if sweep["best"] is None:
        print("Оптимум не найден.")
        return

    npz_path = save_sweep_npz(sweep, DATA_DIR / "sweep_opt.npz")
    heat = save_heatmap_fuel_n(sweep, IMG_DIR / "time_vs_fuel_n_opt.png")
    wet_plot = save_time_vs_wet(
        sweep, IMG_DIR / "time_vs_wet_mass_opt.png", xlim_max_t=105.0,
    )

    best = sweep["best"]
    cfg = config_from_n_thrusters(best["fuel_mass_kg"], best["n_thrusters"])
    print("\n=== Полный прогон оптимума ===")
    fl.apply_fast_integration()
    phase0 = best["venus_phase_deg"]
    best_phase = phase0
    best_score = float("inf")
    r_ven = 0.00008 / 2.0
    for ph in np.arange(phase0 - 0.15, phase0 + 0.151, 0.005):
        fl.VENUS_PHASE0_RAD = math.radians(float(ph))
        r = fl.simulate(cfg, record_history=False, full_mission=True)
        if not _accept(r):
            continue
        t = float(r["focus_arrival_years"])
        d = float(r["min_d_ven_au"])
        # Предпочтение тесного GA (цель ~6–12 R) при близком t_650
        d_r = d / r_ven
        score = t + 0.02 * max(0.0, d_r - 6.0)  # штраф за пролёт дальше 6 R
        if score < best_score:
            best_score = score
            best_phase = float(ph)
    fl.VENUS_PHASE0_RAD = math.radians(best_phase)
    flight = fl.simulate(cfg, record_history=True, record_boost_years=2.0)
    best["venus_phase_deg"] = best_phase
    best["focus_arrival_years"] = float(flight["focus_arrival_years"])
    best["min_d_ven_au"] = float(flight["min_d_ven_au"])
    best["ga_delta_v_km_s"] = float(flight["ga_delta_v_km_s"])
    best["final_v_km_s"] = float(flight["final_v_km_s"])
    best["min_d_ven_t_years"] = float(flight["min_d_ven_t_years"])
    best["min_r_sun_au"] = float(flight["min_r_sun_au"])
    save_sweep_npz(sweep, DATA_DIR / "sweep_opt.npz")

    vel = save_velocity_plot(
        flight, IMG_DIR / "velocity_opt.png",
        title="6C Venus + NEP (оптимум): скорость",
    )
    dist = save_distance_plot(
        flight, IMG_DIR / "distance_opt.png",
        title="6C Venus + NEP (оптимум): расстояние",
    )
    gif = save_boost_gif(
        flight, IMG_DIR / "boost_ga_opt.gif",
        title="6C: Venus GA → перигелий → NEP",
        fixed_r_max_au=1.2,
        stop_at_r_au=1.15,
        frame_dt_days=0.5,
        fps=24,
    )
    summary = write_summary(sweep, flight, OUT_DIR / "summary_opt.txt")

    print(summary.read_text(encoding="utf-8"))
    print(f"Данные:      {npz_path}")
    print(f"Heatmap:     {heat}")
    print(f"t(мокрая):   {wet_plot}")
    print(f"Скорость:    {vel}")
    print(f"Расстояние:  {dist}")
    print(f"GIF:         {gif}")
    print(f"Сводка:      {summary}")


if __name__ == "__main__":
    main()
