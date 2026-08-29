"""Финальная доводка фазы 6B по min t_650 и пересборка графиков."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.jupiter_NEP import flight as fl
from sim.jupiter_NEP import run as rn
from sim.params.common import (
    AU_METERS,
    MAX_WET_MASS_KG,
    SECONDS_PER_YEAR,
    config_from_n_thrusters,
)

OUT = Path(__file__).resolve().parent
IMG = OUT / "img"

CANDIDATES = [
    (27_000, 22, 93.45),
    (29_000, 25, 93.65),
    (30_000, 22, 93.65),
    (25_000, 20, 93.29),
    (20_000, 15, 92.89),
    (45_000, 40, 94.99),
]


def main() -> None:
    print("=== Локальная оптимизация фазы (min t_650) ===")
    best: dict | None = None
    fl.apply_fast_integration()

    for fuel, n, ph0 in CANDIDATES:
        cfg = config_from_n_thrusters(float(fuel), int(n))
        if not cfg.is_valid():
            continue
        local_best = None
        for ph in np.arange(ph0 - 0.6, ph0 + 0.601, 0.05):
            fl.JUPITER_PHASE0_RAD = math.radians(float(ph))
            r = fl.simulate(cfg, record_history=False, full_mission=True)
            d = r["min_d_jup_au"]
            if not (
                r["reached_focus"]
                and r["flyby_behind"]
                and 0.002 < d <= 0.25
            ):
                continue
            t = float(r["focus_arrival_years"])
            row = {
                "fuel_mass_kg": float(fuel),
                "n_thrusters": int(n),
                "jupiter_phase_deg": float(ph),
                "focus_arrival_years": t,
                "min_d_jup_au": d,
                "final_v_km_s": float(r["final_v_km_s"]),
                "wet_mass_kg": cfg.wet_mass_kg,
                "reactor_electric_w": cfg.reactor_electric_w,
                "reactor_electric_kw": cfg.reactor_electric_kw,
                "dry_mass_kg": cfg.dry_mass_kg,
                "fuel_out_years": float(r["fuel_out_years"]),
                "reactor_off_years": float(r["reactor_off_years"]),
                "v_inf_km_s": float(r["v_inf_km_s"]),
                "ga_delta_v_km_s": float(r["ga_delta_v_km_s"]),
                "min_d_jup_t_years": float(r["min_d_jup_t_years"]),
                "burn_years_nominal": cfg.burn_time_years(),
            }
            if local_best is None or t < local_best["focus_arrival_years"]:
                local_best = row
        if local_best:
            print(
                f"  fuel={fuel/1000:.0f}т N={n}: φ={local_best['jupiter_phase_deg']:.2f}° "
                f"d={local_best['min_d_jup_au']:.4f} t={local_best['focus_arrival_years']:.3f}"
            )
            if best is None or local_best["focus_arrival_years"] < best["focus_arrival_years"]:
                best = local_best

    assert best is not None
    print(
        f"\nОптимум: fuel={best['fuel_mass_kg']/1000:.1f}т N={best['n_thrusters']} "
        f"φ={best['jupiter_phase_deg']:.2f}° t={best['focus_arrival_years']:.3f} лет"
    )

    cfg = config_from_n_thrusters(best["fuel_mass_kg"], best["n_thrusters"])
    fl.JUPITER_PHASE0_RAD = math.radians(best["jupiter_phase_deg"])
    flight = fl.simulate(cfg, record_history=True, record_boost_years=10.0)

    data = np.load(OUT / "sweep_opt.npz")
    arr = {k: data[k] for k in data.files}
    arr["best_fuel_mass_kg"] = best["fuel_mass_kg"]
    arr["best_n_thrusters"] = best["n_thrusters"]
    arr["best_wet_mass_kg"] = best["wet_mass_kg"]
    arr["best_focus_arrival_years"] = best["focus_arrival_years"]
    arr["best_reactor_electric_w"] = best["reactor_electric_w"]
    arr["best_fuel_out_years"] = best["fuel_out_years"]
    arr["best_v_inf_km_s"] = best["v_inf_km_s"]
    arr["best_final_v_km_s"] = best["final_v_km_s"]
    arr["best_jupiter_phase_deg"] = best["jupiter_phase_deg"]
    arr["best_ga_delta_v_km_s"] = best["ga_delta_v_km_s"]
    arr["best_min_d_jup_au"] = best["min_d_jup_au"]
    arr["best_min_d_jup_t_years"] = best["min_d_jup_t_years"]
    np.savez_compressed(OUT / "sweep_opt.npz", **arr)

    sweep = {
        "fuel_masses_kg": data["fuel_masses_kg"],
        "n_thrusters": data["n_thrusters"],
        "times_years": data["times_years"],
        "wet_mass_kg": data["wet_mass_kg"],
        "best": best,
        "elapsed_s": float(data["elapsed_s"]),
        "evaluated": int(data["evaluated"]),
    }
    rn.save_heatmap_fuel_n(sweep, IMG / "time_vs_fuel_n_opt.png")
    rn.save_time_vs_wet(sweep, IMG / "time_vs_wet_mass_opt.png")
    rn.save_velocity_plot(
        flight, IMG / "velocity_opt.png",
        title="6B NEP + Jupiter GA (оптимум): скорость",
    )
    rn.save_distance_plot(
        flight, IMG / "distance_opt.png",
        title="6B NEP + Jupiter GA (оптимум): расстояние",
    )
    rn.save_boost_gif(
        flight, IMG / "boost_ga_opt.gif",
        title="6B: NEP + Jupiter GA (масштаб ±7 а.е.)",
        fixed_r_max_au=7.0,
    )

    dep = flight["departure"]
    cfg = flight["config"]
    au_per_year = flight["final_v_km_s"] * 1000 / AU_METERS * SECONDS_PER_YEAR
    t6a = 34.28
    t_arr = float(flight["focus_arrival_years"])
    lines = [
        "=== 6B NEP + Jupiter GA — сводка ===",
        "",
        "Схема: Starship → NEP → Jupiter GA → NEP → SGL",
        "",
        "Метод:",
        "  грубый перебор топливо × N, затем уточнение вокруг оптимума;",
        "  для каждой точки — подбор фазы Юпитера (пролёт сзади);",
        "  финально фаза уточнена по критерию min t(650 а.е.).",
        f"  мокрая масса ≤ {MAX_WET_MASS_KG/1000:.0f} т; критерий — min t(650 а.е.).",
        f"  Точек перебора: {int(data['evaluated'])}, время {float(data['elapsed_s']):.1f} с.",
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
        f"  |v| до / после:       {flight['v_before_flyby_km_s']:.2f} / "
        f"{flight['v_after_flyby_km_s']:.2f} км/с "
        f"(Δ|v|={flight['ga_delta_v_km_s']:+.2f})",
        "",
        "Результаты полёта:",
        f"  топливо кончилось:    {flight['fuel_out_years']:.3f} лет",
        f"  срок ЯЭУ:             {flight['reactor_off_years']:.1f} лет",
        f"  достижение 650 а.е.:  {t_arr:.2f} лет",
        f"  |v| на 650 а.е.:      {flight['final_v_km_s']:.2f} км/с",
        f"  |v| конечная (а.е./г): {au_per_year:.2f}",
        "",
        "Сравнение с 6A (прямой NEP, оптимум 34.28 лет):",
        f"  Δt ≈ {t_arr - t6a:+.2f} лет относительно 6A.",
        "",
        "Вывод:",
        "  Jupiter GA на схеме Starship→NEP→GA→NEP даёт умеренный выигрыш",
        f"  (~{t6a - t_arr:.1f} года) против прямого NEP:",
        "  при высоком v∞ от Starship (~13 км/с) пролёт быстрый (~0.9 лет),",
        "  и прирост асимптотической скорости от GA ограничен.",
        "  Оптимум снова на относительно лёгком зонде (~31 т), не на 100 т.",
        "",
    ]
    (OUT / "summary_opt.txt").write_text("\n".join(lines), encoding="utf-8")
    print((OUT / "summary_opt.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
