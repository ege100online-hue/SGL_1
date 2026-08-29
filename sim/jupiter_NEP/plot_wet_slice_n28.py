"""
Гладкий срез 6B: t(650) vs мокрая масса при N=28.

Фаза подбирается под фиксированный целевой periapsis (сзади),
чтобы убрать «пилу» от дискретных скачков d_min.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.jupiter_NEP import flight as fl
from sim.jupiter_NEP.run import IMG_DIR, OUT_DIR
from sim.params.common import config_from_n_thrusters

N_FIXED = 28
WET_MIN_T = 30.0
WET_MAX_T = 42.0
WET_STEP_T = 0.5
PHASE_HINT0 = 93.50
TARGET_PERI_AU = 0.0035  # целевой periapsis (сзади)


def fuel_for_wet_kg(wet_kg: float, n: int) -> float:
    fuel = wet_kg * 0.9
    for _ in range(30):
        cfg = config_from_n_thrusters(fuel, n)
        err = wet_kg - cfg.wet_mass_kg
        if abs(err) < 0.05:
            break
        fuel += err / 1.08
    return float(fuel)


def flyby_metrics(cfg, phase_deg: float) -> dict | None:
    """Короткий прогон до после GA — для подбора periapsis."""
    fl.apply_tune_integration()
    fl.JUPITER_PHASE0_RAD = math.radians(float(phase_deg))
    r = fl.simulate(cfg, record_history=False, full_mission=False)
    if not r["flyby_passed"] or not r["flyby_behind"]:
        return None
    d = r["min_d_jup_au"]
    if not (fl.JUPITER_MIN_FLYBY_AU < d < 0.08):
        return None
    return r


def phase_for_target_peri(cfg, phase_hint: float, target_d: float) -> float:
    """
    Фаза с пролётом сзади и min_d ≈ target_d.
    Скан + линейная интерполяция между соседними φ, где d пересекает target.
    """
    phases = np.arange(phase_hint - 0.6, phase_hint + 0.601, 0.02)
    phs: list[float] = []
    ds: list[float] = []
    for ph in phases:
        r = flyby_metrics(cfg, float(ph))
        if r is None:
            continue
        phs.append(float(ph))
        ds.append(float(r["min_d_jup_au"]))

    if len(phs) < 2:
        raise RuntimeError("Не найден пролёт сзади в окне фазы")

    phs_a = np.array(phs)
    ds_a = np.array(ds)
    i0 = int(np.argmin(np.abs(ds_a - target_d)))
    best_ph = float(phs_a[i0])

    for i in range(len(phs_a) - 1):
        d1, d2 = ds_a[i], ds_a[i + 1]
        if (d1 - target_d) * (d2 - target_d) <= 0 and abs(d2 - d1) > 1e-9:
            w = (target_d - d1) / (d2 - d1)
            best_ph = float(phs_a[i] + w * (phs_a[i + 1] - phs_a[i]))
            break

    return best_ph


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    wets_t = np.arange(WET_MIN_T, WET_MAX_T + 0.5 * WET_STEP_T, WET_STEP_T)

    wet_kg_list, fuel_list, t_list = [], [], []
    phase_list, d_list, vf_list = [], [], []

    phase_hint = PHASE_HINT0
    t0 = time.time()
    print(
        f"=== Срез N={N_FIXED}: wet {WET_MIN_T}…{WET_MAX_T} т, "
        f"целевой periapsis {TARGET_PERI_AU} а.е. ==="
    )

    for i, wet_t in enumerate(wets_t):
        wet_kg = float(wet_t) * 1000.0
        fuel = fuel_for_wet_kg(wet_kg, N_FIXED)
        cfg = config_from_n_thrusters(fuel, N_FIXED)
        if not cfg.is_valid():
            print(f"  skip wet={wet_t:.2f}")
            continue

        ph = phase_for_target_peri(cfg, phase_hint, TARGET_PERI_AU)
        phase_hint = ph

        fl.apply_fast_integration()
        fl.JUPITER_PHASE0_RAD = math.radians(ph)
        res = fl.simulate(cfg, record_history=False, full_mission=True)
        if not res["reached_focus"]:
            print(f"  wet={wet_t:.2f} не достиг 650")
            continue

        wet_kg_list.append(cfg.wet_mass_kg)
        fuel_list.append(cfg.fuel_mass_kg)
        t_list.append(float(res["focus_arrival_years"]))
        phase_list.append(ph)
        d_list.append(float(res["min_d_jup_au"]))
        vf_list.append(float(res["final_v_km_s"]))

        print(
            f"[{i+1}/{len(wets_t)}] wet={cfg.wet_mass_kg/1000:.2f} т  "
            f"fuel={cfg.fuel_mass_kg/1000:.2f} т  φ={ph:.2f}°  "
            f"d={res['min_d_jup_au']:.4f}  t={res['focus_arrival_years']:.3f}"
        )

    elapsed = time.time() - t0
    wet_arr = np.array(wet_kg_list) / 1000.0
    t_arr = np.array(t_list)
    i_best = int(np.argmin(t_arr))
    print(
        f"Готово за {elapsed:.1f} с. Минимум: {t_arr[i_best]:.3f} лет @ "
        f"{wet_arr[i_best]:.2f} т (φ={phase_list[i_best]:.2f}°, "
        f"d={d_list[i_best]:.4f})"
    )

    np.savez_compressed(
        OUT_DIR / "wet_slice_n28.npz",
        wet_mass_kg=np.array(wet_kg_list),
        fuel_mass_kg=np.array(fuel_list),
        times_years=t_arr,
        jupiter_phase_deg=np.array(phase_list),
        min_d_jup_au=np.array(d_list),
        final_v_km_s=np.array(vf_list),
        n_thrusters=N_FIXED,
        target_peri_au=TARGET_PERI_AU,
        elapsed_s=elapsed,
    )

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(
        wet_arr, t_arr, "o-", color="C0", ms=5,
        label=f"N = {N_FIXED}, periapsis ≈ {TARGET_PERI_AU} а.е.",
    )
    ax.plot(
        wet_arr[i_best], t_arr[i_best],
        "o", color="red", ms=11, zorder=5,
        label=f"минимум: {t_arr[i_best]:.2f} лет @ {wet_arr[i_best]:.1f} т",
    )
    ax.set_xlabel("Стартовая (мокрая) масса зонда, т")
    ax.set_ylabel("Время полёта до 650 а.е., лет")
    ax.set_title(f"6B NEP + Jupiter GA: t(мокрая) при N={N_FIXED}")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="best")
    ax.set_xlim(WET_MIN_T - 0.5, WET_MAX_T + 0.5)
    fig.tight_layout()
    out = IMG_DIR / "time_vs_wet_mass_opt.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"График: {out}")


if __name__ == "__main__":
    main()
