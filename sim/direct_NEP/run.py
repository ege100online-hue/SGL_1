"""
Оркестрация симуляции 6A: перебор → лучшая точка → графики и GIF.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.direct_NEP.flight import simulate
from sim.direct_NEP.sweep import save_heatmap, sweep
from sim.params.common import (
    AU_METERS,
    EARTH_ORBIT_AU,
    FOCAL_DISTANCE_AU,
    OMEGA_EARTH,
    ProbeConfig,
    SECONDS_PER_YEAR,
)

OUT_DIR = Path(__file__).resolve().parent


def save_velocity_plot(
    result: dict,
    out_path: Path | None = None,
    title: str = "6A Прямой NEP: скорость зонда",
) -> Path:
    if out_path is None:
        out_path = OUT_DIR / "velocity.png"
    h = result["history"]
    t_years = h["t"] / SECONDS_PER_YEAR
    v = h["v_km_s"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_years, v, color="C0", label="|v| гелиоцентрическая")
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


def save_distance_plot(
    result: dict,
    out_path: Path | None = None,
    title: str = "6A Прямой NEP: расстояние от Солнца",
) -> Path:
    if out_path is None:
        out_path = OUT_DIR / "distance.png"
    h = result["history"]
    t_years = h["t"] / SECONDS_PER_YEAR
    r = h["r_sun_au"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_years, r, color="C1", label="Расстояние от Солнца")
    ax.axhline(
        FOCAL_DISTANCE_AU, color="gray", ls="--", lw=0.9,
        label=f"СГЛ ({FOCAL_DISTANCE_AU:.0f} а.е.)",
    )
    if np.isfinite(result["fuel_out_years"]):
        ax.axvline(
            result["fuel_out_years"], color="C0", ls="--", lw=0.9,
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
    out_path: Path | None = None,
    fps: int = 12,
    max_frames: int = 120,
    title: str = "6A Прямой NEP: разгон (первые 10 лет)",
    fixed_r_max_au: float | None = None,
) -> Path:
    if out_path is None:
        out_path = OUT_DIR / "boost_10y.gif"

    h = result["history"]
    if len(h["pos"]) < 2:
        raise ValueError("Недостаточно точек траектории для GIF")

    pos_au = h["pos"] / AU_METERS
    n_pos = len(pos_au)
    t_all = h["t"] / SECONDS_PER_YEAR
    t_years = t_all[:n_pos]

    t_end = float(t_years[-1])
    t_frames = np.linspace(0.0, t_end, max_frames)
    x_f = np.interp(t_frames, t_years, pos_au[:, 0])
    y_f = np.interp(t_frames, t_years, pos_au[:, 1])
    pos_f = np.column_stack([x_f, y_f])

    v_all = h["v_km_s"][:n_pos]
    v_f = np.interp(t_frames, t_years, v_all)

    ang_e = OMEGA_EARTH * (t_frames * SECONDS_PER_YEAR)
    earth_f = np.column_stack([
        EARTH_ORBIT_AU * np.cos(ang_e),
        EARTH_ORBIT_AU * np.sin(ang_e),
    ])

    if fixed_r_max_au is not None:
        r_max = float(fixed_r_max_au)
    else:
        r_trail = float(np.linalg.norm(pos_au, axis=1).max())
        r_max = max(EARTH_ORBIT_AU, r_trail) * 1.1

    fig, ax = plt.subplots(figsize=(8, 8))
    theta = np.linspace(0, 2 * np.pi, 360)
    ax.plot(
        EARTH_ORBIT_AU * np.cos(theta),
        EARTH_ORBIT_AU * np.sin(theta),
        ls=":", color="C2", alpha=0.5, label="Орбита Земли",
    )
    ax.plot(0, 0, "o", color="gold", ms=10, zorder=5, label="Солнце")

    trail, = ax.plot([], [], "-", color="C0", lw=1.2, label="Зонд")
    probe, = ax.plot([], [], "o", color="C0", ms=8, zorder=7)
    earth, = ax.plot([], [], "s", color="C2", ms=7, zorder=6, label="Земля")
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
        txt.set_text(f"t = {t_frames[k]:.2f} лет  |  |v| = {v_f[k]:.1f} км/с")
        return trail, probe, earth, txt

    anim = animation.FuncAnimation(
        fig, update, frames=len(t_frames), interval=1000 / fps, blit=True,
    )
    anim.save(out_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    return out_path

def write_summary(
    sweep_result: dict,
    best_flight: dict,
    out_path: Path | None = None,
) -> Path:
    if out_path is None:
        out_path = OUT_DIR / "summary.txt"
    best = sweep_result["best"]
    cfg: ProbeConfig = best_flight["config"]
    dep = best_flight["departure"]

    lines = [
        "=== 6A Прямой NEP — сводка ===",
        "",
        "Starship v3 (открытые данные):",
        f"  сухая масса Ship:     {dep['ship_dry_kg']/1000:.0f} т",
        f"  топливо Ship:         {dep['ship_propellant_kg']/1000:.0f} т",
        f"  Isp вакуум:           {dep['isp_s']:.0f} с",
        f"  Δv разгона:           {dep['delta_v_m_s']/1000:.2f} км/с",
        f"  v∞ зонда:             {best_flight['v_inf_km_s']:.2f} км/с",
        "",
        "Оптимальная конфигурация зонда:",
        f"  топливо:              {cfg.fuel_mass_kg/1000:.2f} т",
        f"  мощность ЯЭУ:         {cfg.reactor_electric_kw:.1f} кВтэ",
        f"  число NEXT:           {cfg.n_thrusters}",
        f"  масса ЯЭУ (α=8.8):    {cfg.reactor_mass_kg:.0f} кг",
        f"  масса NEXT:           {cfg.thrusters_mass_kg:.0f} кг",
        f"  конструкция (0.08):   {cfg.structure_mass_kg:.0f} кг",
        f"  сухая масса:          {cfg.dry_mass_kg:.0f} кг",
        f"  мокрая масса:         {cfg.wet_mass_kg:.0f} кг",
        "",
        "Результаты полёта:",
        f"  топливо кончилось:    {best_flight['fuel_out_years']:.3f} лет",
        f"  срок ЯЭУ:             {best_flight['reactor_off_years']:.1f} лет",
        f"  достижение 650 а.е.:  {best_flight['focus_arrival_years']:.2f} лет",
        f"  |v| на 650 а.е.:      {best_flight['final_v_km_s']:.2f} км/с",
        "",
        f"Перебор: {sweep_result['evaluated']} точек за "
        f"{sweep_result['elapsed_s']:.1f} с",
    ]
    text = "\n".join(lines) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return out_path


def main() -> None:
    print("=== 6A Прямой NEP: двумерный перебор ===")
    sweep_result = sweep()
    heatmap_path = save_heatmap(sweep_result)

    best = sweep_result["best"]
    if best is None:
        print("Не найдено ни одной достигающей 650 а.е. конфигурации.")
        return

    print("\n=== Полный прогон лучшей конфигурации ===")
    cfg = ProbeConfig(
        fuel_mass_kg=best["fuel_mass_kg"],
        reactor_electric_w=best["reactor_electric_w"],
    )
    flight = simulate(cfg, record_history=True, record_boost_years=10.0)

    vel_path = save_velocity_plot(flight)
    dist_path = save_distance_plot(flight)
    gif_path = save_boost_gif(flight)
    summary_path = write_summary(sweep_result, flight)

    print(summary_path.read_text(encoding="utf-8"))
    print(f"Heatmap:     {heatmap_path}")
    print(f"Скорость:    {vel_path}")
    print(f"Расстояние:  {dist_path}")
    print(f"GIF 10 лет:  {gif_path}")
    print(f"Сводка:      {summary_path}")


if __name__ == "__main__":
    main()
