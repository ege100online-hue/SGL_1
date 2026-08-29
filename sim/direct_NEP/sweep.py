"""
Двумерный перебор: масса топлива × электрическая мощность ЯЭУ.

Критерий: минимум времени достижения 650 а.е. при мокрой массе ≤ 100 т.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.direct_NEP.flight import simulate
from sim.params.common import (
    ProbeConfig,
    REACTOR_LIFE_YEARS,
    config_for_burn_years,
)

OUT_DIR = Path(__file__).resolve().parent

# Сетка перебора
FUEL_MIN_KG = 10_000.0
FUEL_MAX_KG = 90_000.0
N_FUEL = 17
N_FUEL_MATCHED = 41  # плотнее для 1D-перебора с t_burn = 10 лет

POWER_MIN_W = 100_000.0      # 0.1 МВтэ
POWER_MAX_W = 5_000_000.0   # 5 МВтэ
N_POWER = 17


def sweep(
    fuel_masses: np.ndarray | None = None,
    powers_w: np.ndarray | None = None,
) -> dict:
    if fuel_masses is None:
        fuel_masses = np.linspace(FUEL_MIN_KG, FUEL_MAX_KG, N_FUEL)
    if powers_w is None:
        powers_w = np.linspace(POWER_MIN_W, POWER_MAX_W, N_POWER)

    n_f = len(fuel_masses)
    n_p = len(powers_w)
    times = np.full((n_f, n_p), np.nan)
    wet = np.full((n_f, n_p), np.nan)
    n_thr = np.full((n_f, n_p), np.nan)
    v_inf = np.full((n_f, n_p), np.nan)
    fuel_out = np.full((n_f, n_p), np.nan)

    best: dict | None = None
    t0 = time.time()
    evaluated = 0

    for i, fuel in enumerate(fuel_masses):
        for j, power in enumerate(powers_w):
            cfg = ProbeConfig(fuel_mass_kg=float(fuel), reactor_electric_w=float(power))
            if not cfg.is_valid():
                continue

            evaluated += 1
            res = simulate(cfg, record_history=False)
            t_arr = (
                res["focus_arrival_years"]
                if res["reached_focus"]
                else float("inf")
            )
            times[i, j] = t_arr
            wet[i, j] = res["wet_mass_kg"]
            n_thr[i, j] = res["n_thrusters"]
            v_inf[i, j] = res["v_inf_km_s"]
            fuel_out[i, j] = res["fuel_out_years"]

            if res["reached_focus"] and (
                best is None or t_arr < best["focus_arrival_years"]
            ):
                best = {
                    "fuel_mass_kg": float(fuel),
                    "reactor_electric_w": float(power),
                    "reactor_electric_kw": cfg.reactor_electric_kw,
                    "n_thrusters": cfg.n_thrusters,
                    "wet_mass_kg": cfg.wet_mass_kg,
                    "dry_mass_kg": cfg.dry_mass_kg,
                    "focus_arrival_years": float(t_arr),
                    "fuel_out_years": float(res["fuel_out_years"]),
                    "reactor_off_years": float(res["reactor_off_years"]),
                    "final_v_km_s": float(res["final_v_km_s"]),
                    "v_inf_km_s": float(res["v_inf_km_s"]),
                }

            is_best = (
                best is not None
                and best["fuel_mass_kg"] == float(fuel)
                and best["reactor_electric_w"] == float(power)
            )
            t_str = f"{t_arr:.2f}" if math_isfinite(t_arr) else "—"
            print(
                f"[{evaluated}] fuel={fuel/1000:.1f} т  P={power/1e6:.2f} МВтэ  "
                f"N={cfg.n_thrusters}  wet={cfg.wet_mass_kg/1000:.1f} т  "
                f"t_650={t_str}"
                f"{'  (лучшее)' if is_best else ''}"
            )

    elapsed = time.time() - t0
    print(f"Перебор: {evaluated} точек за {elapsed:.1f} с")

    return {
        "fuel_masses_kg": fuel_masses,
        "powers_w": powers_w,
        "times_years": times,
        "wet_mass_kg": wet,
        "n_thrusters": n_thr,
        "v_inf_km_s": v_inf,
        "fuel_out_years": fuel_out,
        "best": best,
        "elapsed_s": elapsed,
        "evaluated": evaluated,
    }


def math_isfinite(x: float) -> bool:
    return np.isfinite(x)


def sweep_matched_burn(
    fuel_masses: np.ndarray | None = None,
    burn_years: float = REACTOR_LIFE_YEARS,
) -> dict:
    """
    Одномерный перебор по топливу: для каждой массы мощность ЯЭУ
    подобрана так, чтобы топливо выгорало за burn_years (срок ЯЭУ).
    """
    if fuel_masses is None:
        fuel_masses = np.linspace(FUEL_MIN_KG, FUEL_MAX_KG, N_FUEL_MATCHED)

    times = np.full(len(fuel_masses), np.nan)
    wet = np.full(len(fuel_masses), np.nan)
    n_thr = np.full(len(fuel_masses), np.nan)
    powers = np.full(len(fuel_masses), np.nan)
    v_inf = np.full(len(fuel_masses), np.nan)
    fuel_out = np.full(len(fuel_masses), np.nan)
    burn_nom = np.full(len(fuel_masses), np.nan)

    best: dict | None = None
    t0 = time.time()
    evaluated = 0

    for i, fuel in enumerate(fuel_masses):
        cfg = config_for_burn_years(float(fuel), burn_years=burn_years)
        if not cfg.is_valid():
            continue

        evaluated += 1
        res = simulate(cfg, record_history=False)
        t_arr = (
            res["focus_arrival_years"] if res["reached_focus"] else float("inf")
        )
        times[i] = t_arr
        wet[i] = res["wet_mass_kg"]
        n_thr[i] = res["n_thrusters"]
        powers[i] = cfg.reactor_electric_w
        v_inf[i] = res["v_inf_km_s"]
        fuel_out[i] = res["fuel_out_years"]
        burn_nom[i] = cfg.burn_time_years()

        if res["reached_focus"] and (
            best is None or t_arr < best["focus_arrival_years"]
        ):
            best = {
                "fuel_mass_kg": float(fuel),
                "reactor_electric_w": cfg.reactor_electric_w,
                "reactor_electric_kw": cfg.reactor_electric_kw,
                "n_thrusters": cfg.n_thrusters,
                "wet_mass_kg": cfg.wet_mass_kg,
                "dry_mass_kg": cfg.dry_mass_kg,
                "focus_arrival_years": float(t_arr),
                "fuel_out_years": float(res["fuel_out_years"]),
                "reactor_off_years": float(res["reactor_off_years"]),
                "final_v_km_s": float(res["final_v_km_s"]),
                "v_inf_km_s": float(res["v_inf_km_s"]),
                "burn_years_nominal": cfg.burn_time_years(),
            }

        is_best = (
            best is not None and best["fuel_mass_kg"] == float(fuel)
        )
        t_str = f"{t_arr:.2f}" if math_isfinite(t_arr) else "—"
        print(
            f"[{evaluated}] fuel={fuel/1000:.1f} т  P={cfg.reactor_electric_kw:.1f} кВтэ  "
            f"N={cfg.n_thrusters}  t_burn≈{cfg.burn_time_years():.2f} лет  "
            f"wet={cfg.wet_mass_kg/1000:.1f} т  t_650={t_str}"
            f"{'  (лучшее)' if is_best else ''}"
        )

    elapsed = time.time() - t0
    print(f"Перебор (t_burn={burn_years:.0f} лет): {evaluated} точек за {elapsed:.1f} с")

    return {
        "fuel_masses_kg": fuel_masses,
        "powers_w": powers,
        "times_years": times,
        "wet_mass_kg": wet,
        "n_thrusters": n_thr,
        "v_inf_km_s": v_inf,
        "fuel_out_years": fuel_out,
        "burn_years_nominal": burn_nom,
        "burn_years_target": burn_years,
        "best": best,
        "elapsed_s": elapsed,
        "evaluated": evaluated,
    }


def save_matched_burn_plot(result: dict, out_path: Path | None = None) -> Path:
    import matplotlib.pyplot as plt

    if out_path is None:
        out_path = OUT_DIR / "time_vs_fuel_matched10y.png"

    fuel_t = result["fuel_masses_kg"] / 1000.0
    times = result["times_years"]
    mask = np.isfinite(times)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(fuel_t[mask], times[mask], "o-", color="C0", ms=5)
    best = result.get("best")
    if best is not None:
        ax.plot(
            best["fuel_mass_kg"] / 1000.0,
            best["focus_arrival_years"],
            "o", color="red", ms=10, zorder=5,
            label=(
                f"оптимум: {best['focus_arrival_years']:.2f} лет\n"
                f"топливо {best['fuel_mass_kg']/1000:.1f} т, "
                f"N={best['n_thrusters']}, "
                f"P={best['reactor_electric_kw']:.0f} кВт"
            ),
        )
        ax.legend(fontsize=8, loc="best")

    ax.set_xlabel("Масса топлива, т")
    ax.set_ylabel("Время до 650 а.е., лет")
    ax.set_title(
        f"6A Прямой NEP: топливо на {result['burn_years_target']:.0f} лет работы ЯЭУ"
    )
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_heatmap(result: dict, out_path: Path | None = None) -> Path:
    import matplotlib.pyplot as plt

    if out_path is None:
        out_path = OUT_DIR / "time_vs_fuel_power.png"

    fuel_t = result["fuel_masses_kg"] / 1000.0
    power_mw = result["powers_w"] / 1e6
    times = result["times_years"].copy()
    times[~np.isfinite(times)] = np.nan

    fig, ax = plt.subplots(figsize=(9, 6))
    # pcolormesh: times[i,j] соответствует fuel[i], power[j]
    pcm = ax.pcolormesh(
        power_mw, fuel_t, times, shading="auto", cmap="viridis_r",
    )
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label("Время до 650 а.е., лет")

    best = result.get("best")
    if best is not None:
        ax.plot(
            best["reactor_electric_w"] / 1e6,
            best["fuel_mass_kg"] / 1000.0,
            "o", color="red", ms=10, zorder=5,
            label=(
                f"оптимум: {best['focus_arrival_years']:.1f} лет\n"
                f"топливо {best['fuel_mass_kg']/1000:.1f} т, "
                f"P={best['reactor_electric_kw']:.0f} кВт"
            ),
        )
        ax.legend(fontsize=8, loc="best")

    ax.set_xlabel("Электрическая мощность ЯЭУ, МВт")
    ax.set_ylabel("Масса топлива, т")
    ax.set_title("6A Прямой NEP: время до 650 а.е.")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    # Грубый прогон для отладки
    res = sweep(
        fuel_masses=np.linspace(20_000, 80_000, 5),
        powers_w=np.linspace(200_000, 2_000_000, 5),
    )
    print("Лучшее:", res["best"])
    save_heatmap(res)
