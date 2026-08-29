"""
Оркестрация 6B: перебор топливо × N с подбором фазы Юпитера,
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

from sim.jupiter_NEP import flight as fl
from sim.params.common import (
    AU_METERS,
    EARTH_ORBIT_AU,
    FOCAL_DISTANCE_AU,
    MAX_WET_MASS_KG,
    OMEGA_EARTH,
    ProbeConfig,
    SECONDS_PER_DAY,
    SECONDS_PER_YEAR,
    config_from_n_thrusters,
)

OUT_DIR = Path(__file__).resolve().parent
IMG_DIR = OUT_DIR / "img"
DATA_DIR = OUT_DIR

# --- Окно перебора (мокр. масса ≈ стартовая масса зонда) ---
WET_MIN_KG = 25_000.0
WET_MAX_KG = 40_000.0
# Топливо подбираем так, чтобы мокрая масса попадала в окно при N=20…30
FUEL_MIN_KG = 20_000.0
FUEL_MAX_KG = 37_000.0
FUEL_STEP_KG = 1_000.0

N_THR_MIN = 20
N_THR_MAX = 30
N_THR_STEP = 1

PHASE_HINT0_DEG = 93.68
PHASE_WINDOW_FIRST_DEG = 0.6
PHASE_WINDOW_WARM_DEG = 0.4
PHASE_STEP_DEG = 0.05
# Если прошлая фаза даёт periapsis в этом окне — не перебирать заново
PHASE_REUSE_D_MIN = 0.0028
PHASE_REUSE_D_MAX = 0.020


def _accept_ga(res: dict) -> bool:
    d = res.get("min_d_jup_au", float("nan"))
    return (
        res.get("reached_focus", False)
        and res.get("flyby_behind", False)
        and math.isfinite(d)
        and fl.JUPITER_MIN_FLYBY_AU < d <= fl.JUPITER_CLOSE_FLYBY_AU
    )


def _ga_ok_for_reuse(res: dict) -> bool:
    d = res.get("min_d_jup_au", float("nan"))
    return (
        res.get("flyby_behind", False)
        and math.isfinite(d)
        and PHASE_REUSE_D_MIN <= d <= PHASE_REUSE_D_MAX
    )


def tune_and_fly(
    cfg: ProbeConfig,
    phase_hint: float,
    *,
    first: bool = False,
) -> tuple[dict, float]:
    """Подбор фазы + полный прогон. Возвращает (result, phase_deg)."""
    if not first:
        fl.apply_fast_integration()
        fl.JUPITER_PHASE0_RAD = math.radians(phase_hint)
        res = fl.simulate(cfg, record_history=False, full_mission=True)
        if _ga_ok_for_reuse(res):
            return res, phase_hint

    fl.apply_tune_integration()
    phase = fl.tune_jupiter_phase(
        cfg,
        phase_center_deg=phase_hint,
        phase_window_deg=(
            PHASE_WINDOW_FIRST_DEG if first else PHASE_WINDOW_WARM_DEG
        ),
        step_deg=PHASE_STEP_DEG if not first else 0.05,
        refine=True,
        full_circle=False,
    )
    fl.apply_fast_integration()
    fl.JUPITER_PHASE0_RAD = math.radians(phase)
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
            min_d[i, j] = res["min_d_jup_au"]
            t_ga[i, j] = res["min_d_jup_t_years"]
            final_v[i, j] = res["final_v_km_s"]

            if not _accept_ga(res):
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
                        "final_v_km_s": float(res["final_v_km_s"]),
                        "v_inf_km_s": float(res["v_inf_km_s"]),
                        "jupiter_phase_deg": phase,
                        "ga_delta_v_km_s": float(res["ga_delta_v_km_s"]),
                        "min_d_jup_au": float(res["min_d_jup_au"]),
                        "min_d_jup_t_years": float(res["min_d_jup_t_years"]),
                        "burn_years_nominal": cfg.burn_time_years(),
                    }
                    mark = "  (лучшее)"
                else:
                    mark = ""

            print(
                f"[{evaluated}] fuel={fuel/1000:.1f} т  N={int(n):3d}  "
                f"wet={cfg.wet_mass_kg/1000:.1f} т  "
                f"φ={phase:6.2f}°  d_GA={res['min_d_jup_au']:.4f}  "
                f"t_650={t_str}{mark}"
            )

        print(
            f"  — строка fuel={fuel/1000:.1f} т, фаза≈{row_phase:.2f}°"
        )

    elapsed = time.time() - t0
    print(f"{label}: {evaluated} точек за {elapsed:.1f} с")
    if best:
        print(
            f"Оптимум: fuel={best['fuel_mass_kg']/1000:.2f} т, "
            f"N={best['n_thrusters']}, φ={best['jupiter_phase_deg']:.2f}°, "
            f"t={best['focus_arrival_years']:.3f} лет"
        )

    return {
        "fuel_masses_kg": fuels,
        "n_thrusters": n_list,
        "times_years": times,
        "wet_mass_kg": wet,
        "fuel_out_years": fuel_out,
        "v_inf_km_s": v_inf,
        "jupiter_phase_deg": phases,
        "ga_delta_v_km_s": ga_dv,
        "min_d_jup_au": min_d,
        "min_d_jup_t_years": t_ga,
        "final_v_km_s": final_v,
        "best": best,
        "elapsed_s": elapsed,
        "evaluated": evaluated,
    }


def merge_sweeps(coarse: dict, fine: dict) -> dict:
    """Объединить грубый и уточняющий переборы (fine перекрывает)."""
    fuels = np.unique(np.concatenate([coarse["fuel_masses_kg"], fine["fuel_masses_kg"]]))
    n_list = np.unique(np.concatenate([coarse["n_thrusters"], fine["n_thrusters"]]))
    fuels.sort()
    n_list.sort()

    shape = (len(fuels), len(n_list))
    keys = [
        "times_years", "wet_mass_kg", "fuel_out_years", "v_inf_km_s",
        "jupiter_phase_deg", "ga_delta_v_km_s", "min_d_jup_au",
        "min_d_jup_t_years", "final_v_km_s",
    ]
    out = {k: np.full(shape, np.nan) for k in keys}
    out["fuel_masses_kg"] = fuels
    out["n_thrusters"] = n_list

    for src in (coarse, fine):
        fi = {float(f): i for i, f in enumerate(src["fuel_masses_kg"])}
        ni = {int(n): j for j, n in enumerate(src["n_thrusters"])}
        for i, f in enumerate(fuels):
            if float(f) not in fi:
                continue
            ii = fi[float(f)]
            for j, n in enumerate(n_list):
                if int(n) not in ni:
                    continue
                jj = ni[int(n)]
                for k in keys:
                    out[k][i, j] = src[k][ii, jj]

    best = None
    for src in (coarse, fine):
        b = src.get("best")
        if b is None:
            continue
        if best is None or b["focus_arrival_years"] < best["focus_arrival_years"]:
            best = b
    out["best"] = best
    out["elapsed_s"] = coarse["elapsed_s"] + fine["elapsed_s"]
    out["evaluated"] = coarse["evaluated"] + fine["evaluated"]
    return out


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
        jupiter_phase_deg=result.get("jupiter_phase_deg", np.array([])),
        ga_delta_v_km_s=result.get("ga_delta_v_km_s", np.array([])),
        min_d_jup_au=result.get("min_d_jup_au", np.array([])),
        min_d_jup_t_years=result.get("min_d_jup_t_years", np.array([])),
        final_v_km_s=result.get("final_v_km_s", np.array([])),
        best_fuel_mass_kg=best.get("fuel_mass_kg", np.nan),
        best_n_thrusters=best.get("n_thrusters", -1),
        best_wet_mass_kg=best.get("wet_mass_kg", np.nan),
        best_focus_arrival_years=best.get("focus_arrival_years", np.nan),
        best_reactor_electric_w=best.get("reactor_electric_w", np.nan),
        best_fuel_out_years=best.get("fuel_out_years", np.nan),
        best_v_inf_km_s=best.get("v_inf_km_s", np.nan),
        best_final_v_km_s=best.get("final_v_km_s", np.nan),
        best_jupiter_phase_deg=best.get("jupiter_phase_deg", np.nan),
        best_ga_delta_v_km_s=best.get("ga_delta_v_km_s", np.nan),
        best_min_d_jup_au=best.get("min_d_jup_au", np.nan),
        best_min_d_jup_t_years=best.get("min_d_jup_t_years", np.nan),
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
                f"φ={best['jupiter_phase_deg']:.1f}°"
            ),
        )
        ax.legend(fontsize=8, loc="best")

    ax.set_xlabel("Число двигателей NEXT")
    ax.set_ylabel("Масса топлива, т")
    ax.set_title("6B NEP + Jupiter GA: время до 650 а.е. (топливо × N)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_time_vs_wet(result: dict, out_path: Path, xlim_max_t: float | None = 50.0) -> Path:
    fuels = result["fuel_masses_kg"]
    n_list = result["n_thrusters"]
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

    if not wet_pts:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.set_title("6B: нет валидных точек")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path

    wet_pts = np.array(wet_pts)
    t_pts = np.array(t_pts)
    order = np.argsort(wet_pts)
    wet_pts, t_pts = wet_pts[order], t_pts[order]

    fig, ax = plt.subplots(figsize=(10, 5.5))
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

    if xlim_max_t is not None:
        ax.set_xlim(left=max(0.0, float(wet_pts.min()) - 1.0), right=xlim_max_t)

    ax.set_xlabel("Стартовая (мокрая) масса зонда, т")
    ax.set_ylabel("Время полёта до 650 а.е., лет")
    ax.set_title("6B NEP + Jupiter GA: длительность от стартовой массы")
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
    if np.isfinite(result["min_d_jup_t_years"]):
        ax.axvline(
            result["min_d_jup_t_years"], color="C4", ls="-", lw=1.0,
            label=f"GA Юпитер ({result['min_d_jup_t_years']:.2f} лет)",
        )
    if np.isfinite(result["fuel_out_years"]):
        ax.axvline(
            result["fuel_out_years"], color="C1", ls="--", lw=0.9,
            label=f"топливо кончилось ({result['fuel_out_years']:.2f} лет)",
        )
    if np.isfinite(result["reactor_off_years"]):
        ax.axvline(
            result["reactor_off_years"], color="C3", ls=":", lw=0.9,
            label=f"срок ЯЭУ ({result['reactor_off_years']:.1f} лет)",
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
        fl.JUPITER_ORBIT_AU, color="C4", ls=":", lw=0.8, alpha=0.7,
        label=f"орбита Юпитера ({fl.JUPITER_ORBIT_AU:.1f} а.е.)",
    )
    if np.isfinite(result["min_d_jup_t_years"]):
        ax.axvline(
            result["min_d_jup_t_years"], color="C4", ls="-", lw=1.0,
            label=f"GA ({result['min_d_jup_t_years']:.2f} лет)",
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
    max_frames: int | None = None,
    frame_dt_days: float | None = 1.0,
    title: str = "6B: разгон + Jupiter GA",
    fixed_r_max_au: float | None = 7.0,
    stop_at_r_au: float | None = 7.0,
) -> Path:
    """
    GIF траектории.

    frame_dt_days — шаг по модельному времени (сутки/кадр); по умолчанию 1 сут.
    stop_at_r_au — обрезать анимацию при достижении этого гелиоцентрического r.
    Если frame_dt_days=None, используется равномерная сетка max_frames (как раньше).
    """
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
        hit = np.where(r_sun >= float(stop_at_r_au))[0]
        if len(hit) > 0:
            t_end = float(t_years[int(hit[0])])

    if frame_dt_days is not None and frame_dt_days > 0:
        dt_y = frame_dt_days * SECONDS_PER_DAY / SECONDS_PER_YEAR
        t_frames = np.arange(0.0, t_end + 0.5 * dt_y, dt_y)
        if len(t_frames) < 2 or t_frames[-1] < t_end - 0.5 * dt_y:
            t_frames = np.append(t_frames, t_end)
        t_frames = t_frames[t_frames <= t_end + 1e-12]
    else:
        n_fr = max_frames if max_frames is not None else 120
        t_frames = np.linspace(0.0, t_end, n_fr)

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
    ang_j = fl.OMEGA_JUPITER * (t_frames * SECONDS_PER_YEAR) + fl.JUPITER_PHASE0_RAD
    jup_f = np.column_stack([
        fl.JUPITER_ORBIT_AU * np.cos(ang_j),
        fl.JUPITER_ORBIT_AU * np.sin(ang_j),
    ])

    r_max = float(fixed_r_max_au) if fixed_r_max_au else max(
        fl.JUPITER_ORBIT_AU, float(np.linalg.norm(pos_au, axis=1).max())
    ) * 1.1

    fig, ax = plt.subplots(figsize=(8, 8))
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.plot(
        EARTH_ORBIT_AU * np.cos(theta), EARTH_ORBIT_AU * np.sin(theta),
        ls=":", color="C2", alpha=0.5, label="Орбита Земли",
    )
    ax.plot(
        fl.JUPITER_ORBIT_AU * np.cos(theta), fl.JUPITER_ORBIT_AU * np.sin(theta),
        ls=":", color="C3", alpha=0.5, label="Орбита Юпитера",
    )
    ax.plot(0, 0, "o", color="gold", ms=10, zorder=5, label="Солнце")

    trail, = ax.plot([], [], "-", color="C0", lw=1.2, label="Зонд")
    probe, = ax.plot([], [], "o", color="C0", ms=8, zorder=7)
    earth, = ax.plot([], [], "s", color="C2", ms=7, zorder=6, label="Земля")
    jup, = ax.plot([], [], "o", color="C3", ms=10, zorder=6, label="Юпитер")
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
        jup.set_data([jup_f[k, 0]], [jup_f[k, 1]])
        txt.set_text(
            f"t = {t_frames[k]:.2f} лет  |  r = {r_f[k]:.2f} а.е.  |  |v| = {v_f[k]:.1f} км/с"
        )
        return trail, probe, earth, jup, txt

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

    dv_asym = float("nan")
    v_pre = float("nan")
    v_post = float("nan")
    h = flight.get("history") or {}
    if len(h.get("t", [])) > 10 and np.isfinite(flight["min_d_jup_t_years"]):
        tt = h["t"] / SECONDS_PER_YEAR
        vv = h["v_km_s"]
        dd = h["d_jup_au"]
        tga = flight["min_d_jup_t_years"]
        pre = vv[(tt < tga - 0.05) & (tt > tga - 0.4) & (dd > 0.3)]
        post = vv[(tt > tga + 40 / 365.256) & (tt < tga + 0.25) & (dd > 0.5)]
        if len(pre) and len(post):
            v_pre = float(pre[-1])
            v_post = float(post[0])
            dv_asym = v_post - v_pre

    lines = [
        "=== 6B NEP + Jupiter GA — сводка ===",
        "",
        "Схема: Starship → NEP → Jupiter GA → NEP → SGL",
        "",
        "Метод:",
        f"  перебор: мокрая масса {WET_MIN_KG/1000:.0f}…{WET_MAX_KG/1000:.0f} т, "
        f"N = {N_THR_MIN}…{N_THR_MAX};",
        f"  топливо {FUEL_MIN_KG/1000:.0f}…{FUEL_MAX_KG/1000:.0f} т (шаг "
        f"{FUEL_STEP_KG/1000:.0f} т), только точки внутри окна по мокрой массе;",
        f"  фаза Юпитера около φ≈{PHASE_HINT0_DEG:.2f}° (локальный подбор);",
        "  критерий — min t(650 а.е.); параметры планет/систем — SGL_1-5.pdf.",
        f"  Точек: {sweep['evaluated']}, время перебора {sweep['elapsed_s']:.1f} с.",
        "",
        "Starship v3 (разгон с НОО, Циолковский):",
        f"  сухая масса Ship:     {dep['ship_dry_kg']/1000:.0f} т",
        f"  топливо Ship:         {dep['ship_propellant_kg']/1000:.0f} т",
        f"  Isp вакуум:           {dep['isp_s']:.0f} с",
        f"  Δv разгона:           {dep['delta_v_m_s']/1000:.2f} км/с",
        f"  v∞ зонда:             {flight['v_inf_km_s']:.2f} км/с",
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
        "Гравитационный манёвр у Юпитера:",
        f"  фаза Юпитера:         {flight['jupiter_phase_deg']:.2f}°",
        f"  время пролёта:        {flight['min_d_jup_t_years']:.3f} лет",
        f"  мин. дистанция:       {flight['min_d_jup_au']:.4f} а.е.",
        f"  сторона пролёта:      {'сзади (разгон)' if flight['flyby_behind'] else 'спереди'}",
    ]
    if np.isfinite(dv_asym):
        lines.append(
            f"  |v| асимпт. до/после: {v_pre:.2f} / {v_post:.2f} км/с "
            f"(Δ|v|≈{dv_asym:+.2f})"
        )
    else:
        lines.append(
            f"  |v| до / после:       {flight['v_before_flyby_km_s']:.2f} / "
            f"{flight['v_after_flyby_km_s']:.2f} км/с "
            f"(Δ|v|={flight['ga_delta_v_km_s']:+.2f})"
        )
    lines += [
        "",
        "Результаты полёта:",
        f"  топливо кончилось:    {flight['fuel_out_years']:.3f} лет",
        f"  срок ЯЭУ:             {flight['reactor_off_years']:.1f} лет",
        f"  достижение 650 а.е.:  {flight['focus_arrival_years']:.2f} лет",
        f"  |v| на 650 а.е.:      {flight['final_v_km_s']:.2f} км/с",
        f"  |v| конечная (а.е./г): {au_per_year:.2f}",
        "",
        f"Сравнение с 6A (прямой NEP, оптимум {t6a:.2f} лет):",
        f"  Δt ≈ {flight['focus_arrival_years'] - t6a:+.2f} лет относительно 6A.",
        "",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    fuels = np.arange(FUEL_MIN_KG, FUEL_MAX_KG + 0.5 * FUEL_STEP_KG, FUEL_STEP_KG)
    n_list = np.arange(N_THR_MIN, N_THR_MAX + 1, N_THR_STEP, dtype=int)

    print(
        f"=== 6B: перебор wet {WET_MIN_KG/1000:.0f}…{WET_MAX_KG/1000:.0f} т, "
        f"N={N_THR_MIN}…{N_THR_MAX}, φ≈{PHASE_HINT0_DEG:.2f}° ==="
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
        sweep, IMG_DIR / "time_vs_wet_mass_opt.png", xlim_max_t=45.0,
    )

    best = sweep["best"]
    cfg = config_from_n_thrusters(best["fuel_mass_kg"], best["n_thrusters"])
    print("\n=== Полный прогон оптимума (фаза по min t_650) ===")
    fl.apply_fast_integration()
    phase0 = best["jupiter_phase_deg"]
    best_phase = phase0
    best_t = float("inf")
    for ph in np.arange(phase0 - 0.4, phase0 + 0.401, 0.025):
        fl.JUPITER_PHASE0_RAD = math.radians(float(ph))
        r = fl.simulate(cfg, record_history=False, full_mission=True)
        d = r["min_d_jup_au"]
        if not (
            r["reached_focus"]
            and r["flyby_behind"]
            and fl.JUPITER_MIN_FLYBY_AU * 2.5 < d <= fl.JUPITER_CLOSE_FLYBY_AU
        ):
            continue
        t = float(r["focus_arrival_years"])
        if t < best_t:
            best_t = t
            best_phase = float(ph)
    fl.JUPITER_PHASE0_RAD = math.radians(best_phase)
    flight = fl.simulate(cfg, record_history=True, record_boost_years=5.0)
    best["jupiter_phase_deg"] = best_phase
    best["focus_arrival_years"] = float(flight["focus_arrival_years"])
    best["min_d_jup_au"] = float(flight["min_d_jup_au"])
    best["ga_delta_v_km_s"] = float(flight["ga_delta_v_km_s"])
    best["final_v_km_s"] = float(flight["final_v_km_s"])
    best["min_d_jup_t_years"] = float(flight["min_d_jup_t_years"])
    save_sweep_npz(sweep, DATA_DIR / "sweep_opt.npz")

    vel = save_velocity_plot(
        flight, IMG_DIR / "velocity_opt.png",
        title="6B NEP + Jupiter GA (оптимум): скорость",
    )
    dist = save_distance_plot(
        flight, IMG_DIR / "distance_opt.png",
        title="6B NEP + Jupiter GA (оптимум): расстояние",
    )
    gif = save_boost_gif(
        flight, IMG_DIR / "boost_ga_opt.gif",
        title="6B: NEP + Jupiter GA (до 7 а.е., 1 сут/кадр)",
        fixed_r_max_au=7.0,
        stop_at_r_au=7.0,
        frame_dt_days=1.0,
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
