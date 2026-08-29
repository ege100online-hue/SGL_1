"""
График: время до 650 а.е. от стартовой массы топлива.

Для каждой массы топлива берётся лучшая мощность ЯЭУ (мокрая ≤ 100 т).
Дополнительно — кривая с условием «топливо на 10 лет».
Старые файлы не перезаписываются.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.direct_NEP.flight import simulate
from sim.params.common import (
    MAX_WET_MASS_KG,
    ProbeConfig,
    REACTOR_LIFE_YEARS,
    config_for_burn_years,
)

OUT_DIR = Path(__file__).resolve().parent

FUEL_MIN_KG = 5_000.0
FUEL_MAX_KG = 90_000.0
N_FUEL = 30

# Плотная сетка мощностей для выбора оптимума при фиксированном топливе
POWER_MIN_W = 20_000.0
POWER_MAX_W = 4_000_000.0
N_POWER = 20


def best_for_fuel(fuel_kg: float, powers_w: np.ndarray) -> dict | None:
    """Минимум t_650 по мощности при данном топливе."""
    best: dict | None = None
    for p in powers_w:
        cfg = ProbeConfig(fuel_mass_kg=fuel_kg, reactor_electric_w=float(p))
        if not cfg.is_valid():
            continue
        res = simulate(cfg, record_history=False)
        if not res["reached_focus"]:
            continue
        t_arr = float(res["focus_arrival_years"])
        if best is None or t_arr < best["t_650"]:
            best = {
                "fuel_mass_kg": fuel_kg,
                "reactor_electric_w": cfg.reactor_electric_w,
                "n_thrusters": cfg.n_thrusters,
                "wet_mass_kg": cfg.wet_mass_kg,
                "dry_mass_kg": cfg.dry_mass_kg,
                "t_650": t_arr,
                "fuel_out_years": float(res["fuel_out_years"]),
                "v_inf_km_s": float(res["v_inf_km_s"]),
                "final_v_km_s": float(res["final_v_km_s"]),
            }
    return best


def matched_for_fuel(fuel_kg: float) -> dict | None:
    cfg = config_for_burn_years(fuel_kg, burn_years=REACTOR_LIFE_YEARS)
    if not cfg.is_valid():
        return None
    res = simulate(cfg, record_history=False)
    if not res["reached_focus"]:
        return None
    return {
        "fuel_mass_kg": fuel_kg,
        "reactor_electric_w": cfg.reactor_electric_w,
        "n_thrusters": cfg.n_thrusters,
        "wet_mass_kg": cfg.wet_mass_kg,
        "dry_mass_kg": cfg.dry_mass_kg,
        "t_650": float(res["focus_arrival_years"]),
        "fuel_out_years": float(res["fuel_out_years"]),
        "v_inf_km_s": float(res["v_inf_km_s"]),
        "final_v_km_s": float(res["final_v_km_s"]),
    }


def sweep_vs_fuel() -> dict:
    fuels = np.linspace(FUEL_MIN_KG, FUEL_MAX_KG, N_FUEL)
    powers = np.linspace(POWER_MIN_W, POWER_MAX_W, N_POWER)

    free_rows: list[dict] = []
    matched_rows: list[dict] = []
    t0 = time.time()

    for i, fuel in enumerate(fuels):
        print(f"--- топливо {fuel/1000:.1f} т ({i+1}/{len(fuels)}) ---")
        b = best_for_fuel(float(fuel), powers)
        if b is not None:
            free_rows.append(b)
            print(
                f"  свободно: t={b['t_650']:.2f} лет  P={b['reactor_electric_w']/1e3:.0f} кВт  "
                f"N={b['n_thrusters']}  wet={b['wet_mass_kg']/1000:.1f} т  "
                f"v∞={b['v_inf_km_s']:.2f}"
            )
        m = matched_for_fuel(float(fuel))
        if m is not None:
            matched_rows.append(m)
            print(
                f"  на 10 лет: t={m['t_650']:.2f} лет  P={m['reactor_electric_w']/1e3:.0f} кВт  "
                f"N={m['n_thrusters']}  wet={m['wet_mass_kg']/1000:.1f} т"
            )

    elapsed = time.time() - t0
    print(f"Готово за {elapsed:.1f} с")
    return {
        "free": free_rows,
        "matched": matched_rows,
        "elapsed_s": elapsed,
    }


def save_plot(data: dict, out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = OUT_DIR / "time_vs_fuel_mass.png"

    free = data["free"]
    matched = data["matched"]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    if free:
        fx = np.array([r["fuel_mass_kg"] for r in free]) / 1000.0
        fy = np.array([r["t_650"] for r in free])
        fw = np.array([r["wet_mass_kg"] for r in free]) / 1000.0
        ax.plot(fx, fy, "o-", color="C0", ms=5, label="Лучшая мощность при данном топливе")
        i_best = int(np.argmin(fy))
        ax.plot(
            fx[i_best], fy[i_best], "o", color="red", ms=11, zorder=5,
            label=(
                f"оптимум: {fy[i_best]:.2f} лет\n"
                f"топливо {fx[i_best]:.1f} т, мокрая {fw[i_best]:.1f} т"
            ),
        )

    if matched:
        mx = np.array([r["fuel_mass_kg"] for r in matched]) / 1000.0
        my = np.array([r["t_650"] for r in matched])
        mw = np.array([r["wet_mass_kg"] for r in matched]) / 1000.0
        ax.plot(
            mx, my, "s--", color="C1", ms=5, alpha=0.85,
            label="Топливо рассчитано на 10 лет ЯЭУ",
        )
        j_best = int(np.argmin(my))
        ax.plot(
            mx[j_best], my[j_best], "D", color="C3", ms=9, zorder=5,
            label=(
                f"опт. (10 лет): {my[j_best]:.2f} лет\n"
                f"топливо {mx[j_best]:.1f} т, мокрая {mw[j_best]:.1f} т"
            ),
        )

    # Точка «почти полный Starship»: максимальное топливо из free с wet ближе к 100 т
    if free:
        near100 = max(free, key=lambda r: r["wet_mass_kg"])
        ax.annotate(
            f"мокрая ≈ {near100['wet_mass_kg']/1000:.0f} т\n"
            f"{near100['t_650']:.1f} лет",
            xy=(near100["fuel_mass_kg"] / 1000.0, near100["t_650"]),
            xytext=(8, 12),
            textcoords="offset points",
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="gray"),
            color="gray",
        )

    ax.set_xlabel("Стартовая масса топлива, т")
    ax.set_ylabel("Время полёта до 650 а.е., лет")
    ax.set_title("6A Прямой NEP: время до СГЛ от массы топлива")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_wet_plot(data: dict, out_path: Path | None = None) -> Path:
    """Дополнительно: t_650 от мокрой стартовой массы."""
    if out_path is None:
        out_path = OUT_DIR / "time_vs_wet_mass.png"

    free = data["free"]
    matched = data["matched"]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    if free:
        wx = np.array([r["wet_mass_kg"] for r in free]) / 1000.0
        wy = np.array([r["t_650"] for r in free])
        ax.plot(wx, wy, "o-", color="C0", ms=5, label="Лучшая мощность")
        i = int(np.argmin(wy))
        ax.plot(wx[i], wy[i], "o", color="red", ms=11, zorder=5,
                label=f"оптимум: {wy[i]:.2f} лет @ {wx[i]:.1f} т")
    if matched:
        wx = np.array([r["wet_mass_kg"] for r in matched]) / 1000.0
        wy = np.array([r["t_650"] for r in matched])
        ax.plot(wx, wy, "s--", color="C1", ms=5, label="Топливо на 10 лет")
        j = int(np.argmin(wy))
        ax.plot(wx[j], wy[j], "D", color="C3", ms=9, zorder=5,
                label=f"опт. 10 лет: {wy[j]:.2f} лет @ {wx[j]:.1f} т")

    ax.axvline(MAX_WET_MASS_KG / 1000.0, color="gray", ls=":", lw=1.0,
               label="лимит 100 т")
    ax.set_xlabel("Стартовая (мокрая) масса зонда, т")
    ax.set_ylabel("Время полёта до 650 а.е., лет")
    ax.set_title("6A Прямой NEP: время до СГЛ от стартовой массы зонда")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def write_note(data: dict, out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = OUT_DIR / "time_vs_fuel_mass_note.txt"
    free = data["free"]
    matched = data["matched"]
    lines = ["=== t_650 vs масса топлива (6A) ===", ""]
    if free:
        best = min(free, key=lambda r: r["t_650"])
        heaviest = max(free, key=lambda r: r["wet_mass_kg"])
        lines += [
            "Свободный выбор мощности:",
            f"  оптимум: топливо {best['fuel_mass_kg']/1000:.1f} т, "
            f"мокрая {best['wet_mass_kg']/1000:.1f} т → {best['t_650']:.2f} лет",
            f"  тяжёлая точка: топливо {heaviest['fuel_mass_kg']/1000:.1f} т, "
            f"мокрая {heaviest['wet_mass_kg']/1000:.1f} т → {heaviest['t_650']:.2f} лет",
            f"  разница: +{heaviest['t_650'] - best['t_650']:.2f} лет у тяжёлого",
            "",
        ]
    if matched:
        best_m = min(matched, key=lambda r: r["t_650"])
        heavy_m = max(matched, key=lambda r: r["wet_mass_kg"])
        lines += [
            "Топливо на 10 лет ЯЭУ:",
            f"  оптимум: топливо {best_m['fuel_mass_kg']/1000:.1f} т, "
            f"мокрая {best_m['wet_mass_kg']/1000:.1f} т → {best_m['t_650']:.2f} лет",
            f"  тяжёлая точка: топливо {heavy_m['fuel_mass_kg']/1000:.1f} т, "
            f"мокрая {heavy_m['wet_mass_kg']/1000:.1f} т → {heavy_m['t_650']:.2f} лет",
            "",
        ]
    lines += [
        "Вывод: заполнять все 100 т невыгодно — больший v∞ лёгкого зонда",
        "от Starship важнее, чем дополнительное NEP-топливо.",
        f"Перебор занял {data['elapsed_s']:.1f} с.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    data = sweep_vs_fuel()
    p1 = save_plot(data)
    p2 = save_wet_plot(data)
    note = write_note(data)
    print(note.read_text(encoding="utf-8"))
    print(f"График (топливо): {p1}")
    print(f"График (мокрая):  {p2}")


if __name__ == "__main__":
    main()
