"""
Перерисовать time_vs_wet_mass_opt.png без полного 2D-перебора.

Если есть sweep_opt.npz — только перерисовка.
Иначе — быстрый 1D-проход (топливо × узкое окно N с тёплым стартом).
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
from sim.direct_NEP.run_refined import (
    OUT_DIR,
    load_sweep_npz,
    save_sweep_npz,
    save_time_vs_wet,
)
from sim.params.common import config_from_n_thrusters

NPZ = OUT_DIR / "sweep_opt.npz"
OUT_PNG = OUT_DIR / "time_vs_wet_mass_opt.png"

# То же окно, что у уточняющего поиска
FUELS = np.arange(12_000.0, 40_000.0 + 1.0, 1000.0)
N_BAND = 6  # ± вокруг тёплого старта


def eval_point(fuel: float, n: int) -> tuple[float, float] | None:
    cfg = config_from_n_thrusters(fuel, n)
    if not cfg.is_valid() or cfg.n_thrusters != n:
        return None
    res = simulate(cfg, record_history=False)
    if not res["reached_focus"]:
        return None
    return float(res["focus_arrival_years"]), cfg.wet_mass_kg


def fast_1d_curve() -> dict:
    """Лучший N на каждое топливо; первый ряд — полный N=8…50, далее тёплый старт."""
    n_full = np.arange(8, 51, dtype=int)
    n_axis = n_full.copy()
    times = np.full((len(FUELS), len(n_axis)), np.nan)
    wet = np.full((len(FUELS), len(n_axis)), np.nan)

    best: dict | None = None
    n_hint = 22
    t0 = time.time()
    evaluated = 0

    for i, fuel in enumerate(FUELS):
        if i == 0:
            n_try = n_full
        else:
            n_try = np.arange(
                max(8, n_hint - N_BAND),
                min(50, n_hint + N_BAND) + 1,
                dtype=int,
            )

        row_best_t = float("inf")
        row_best_n = n_hint
        for n in n_try:
            hit = eval_point(float(fuel), int(n))
            if hit is None:
                continue
            evaluated += 1
            t_arr, w = hit
            # индекс в полной оси n_axis
            j = int(np.where(n_axis == n)[0][0])
            times[i, j] = t_arr
            wet[i, j] = w
            if t_arr < row_best_t:
                row_best_t = t_arr
                row_best_n = int(n)
                if best is None or t_arr < best["focus_arrival_years"]:
                    cfg = config_from_n_thrusters(float(fuel), int(n))
                    best = {
                        "fuel_mass_kg": float(fuel),
                        "n_thrusters": int(n),
                        "wet_mass_kg": cfg.wet_mass_kg,
                        "focus_arrival_years": t_arr,
                        "reactor_electric_w": cfg.reactor_electric_w,
                        "fuel_out_years": float("nan"),
                        "v_inf_km_s": float("nan"),
                        "final_v_km_s": float("nan"),
                    }
        n_hint = row_best_n
        cfg_row = config_from_n_thrusters(float(fuel), row_best_n)
        print(
            f"fuel={fuel/1000:.0f} т  N*={row_best_n}  "
            f"t={row_best_t:.3f} лет  wet={cfg_row.wet_mass_kg/1000:.1f} т"
        )

    elapsed = time.time() - t0
    print(f"Быстрый 1D: {evaluated} точек за {elapsed:.1f} с")
    return {
        "fuel_masses_kg": FUELS,
        "n_thrusters": n_axis,
        "times_years": times,
        "wet_mass_kg": wet,
        "fuel_out_years": np.array([]),
        "v_inf_km_s": np.array([]),
        "best": best,
        "elapsed_s": elapsed,
        "evaluated": evaluated,
    }


def main() -> None:
    if NPZ.exists():
        print(f"Загрузка {NPZ} — пересчёт не нужен")
        sweep = load_sweep_npz(NPZ)
    else:
        print(f"{NPZ.name} нет — быстрый 1D-проход (не полный 2D)")
        sweep = fast_1d_curve()
        save_sweep_npz(sweep, NPZ)
        print(f"Сохранено: {NPZ}")

    path = save_time_vs_wet(sweep, OUT_PNG, xlim_max_t=45.0)
    print(f"График: {path} (ось X до 45 т)")


if __name__ == "__main__":
    main()
