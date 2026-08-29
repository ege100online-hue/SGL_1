"""
Перебор сценариев D–G: топливо × N × площадь СБ.
Запуск: python3 sim/sep_hybrid/run.py [D E F G]
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.params.common import (
    AU_METERS,
    FOCAL_DISTANCE_AU,
    HOUSEKEEPING_POWER_W,
    SECONDS_PER_YEAR,
    THRUSTER_INPUT_POWER_W,
)
from sim.params.hybrid import HybridConfig
from sim.params.solar import area_at_1au, area_thermal_limited
from sim.sep_hybrid import flight as fl

OUT = Path(__file__).resolve().parent
IMG = {s: OUT / s / "img" for s in ("D", "E", "F", "G")}

FUELS_T = [30, 45, 60, 75, 90]
N_LIST = [20, 35, 50, 65, 80]
PHASE0 = 314.86

T6A, T6B, T6C = 34.28, 32.01, 48.00


def power_need(n: int) -> float:
    return n * THRUSTER_INPUT_POWER_W + HOUSEKEEPING_POWER_W


def make_cfg(scenario: str, fuel_t: float, n: int, area_mode: str) -> HybridConfig | None:
    n_sep = n
    n_nep = n
    if scenario == "G":
        n_sep = 3 * n
        n_nep = n
    p_area = power_need(n_nep if scenario == "G" else n_sep)
    if area_mode == "thermal":
        area = area_thermal_limited(p_area)
    elif area_mode == "1au":
        area = area_at_1au(p_area)
    elif area_mode == "large":
        area = area_at_1au(p_area) * 2.0
    else:
        raise ValueError(area_mode)
    cfg = HybridConfig(
        fuel_mass_kg=fuel_t * 1000.0,
        n_thrusters=n_sep,
        array_area_m2=float(area),
        has_reactor=scenario != "D",
        shared_cooling=scenario == "G",
        n_nep_thrusters=n_nep if scenario != "D" else None,
    )
    if not cfg.is_valid():
        return None
    return cfg


def area_modes(scenario: str) -> list[str]:
    if scenario == "G":
        return ["thermal", "1au"]
    if scenario == "D":
        return ["1au", "large", "thermal"]
    return ["thermal", "1au"]


def _eval_job(args: tuple) -> dict | None:
    scenario, fuel, n, area_mode, phase = args
    fl.apply_fast_integration()
    cfg = make_cfg(scenario, fuel, n, area_mode)
    if cfg is None:
        return None
    fl.set_venus_phase_deg(phase)
    res = fl.simulate(cfg, scenario=scenario, record_history=False, full_mission=True)
    ok = fl.accept_result(res, scenario)
    t_arr = float(res["focus_arrival_years"]) if ok else float("nan")
    return {
        "fuel_t": fuel,
        "n": n,
        "n_sep": cfg.n_thrusters,
        "n_nep": cfg.n_nep if cfg.has_reactor else 0,
        "area_mode": area_mode,
        "area_m2": cfg.array_area_m2,
        "wet_t": cfg.wet_mass_kg / 1000.0,
        "dry_t": cfg.dry_mass_with_arrays_kg / 1000.0,
        "t_650": t_arr,
        "v_km_s": float(res["final_v_km_s"]) if ok else float("nan"),
        "min_r": float(res["min_r_sun_au"]),
        "sun_ok": bool(res["sun_distance_ok"]),
        "reached": bool(res.get("reached_focus")),
        "phase": phase,
        "jettison_y": float(res["jettison_years"]),
        "fuel_out_y": float(res["fuel_out_years"]),
        "use_venus": bool(res["use_venus_ga"]),
        "min_d_ven": float(res["min_d_ven_au"]),
        "ok": ok,
    }


def sweep_scenario(scenario: str) -> dict:
    fl.apply_fast_integration()
    phase = PHASE0
    modes = area_modes(scenario)
    t0 = time.time()
    jobs = []

    if scenario in ("D", "F", "G"):
        seed = make_cfg(scenario, 60, 50, modes[0])
        if seed is None:
            for fuel in FUELS_T:
                for n in N_LIST:
                    seed = make_cfg(scenario, fuel, n, modes[0])
                    if seed is not None:
                        break
                if seed is not None:
                    break
        if seed is not None:
            print(f"  {scenario}: подбор фазы около {PHASE0:.2f}°…")
            fl.apply_tune_integration()
            phase = fl.tune_venus_phase(
                seed, scenario, PHASE0,
                phase_window_deg=12.0 if scenario in ("F", "G") else 2.5,
                step_deg=0.4 if scenario in ("F", "G") else 0.2,
            )
            fl.apply_fast_integration()
            print(f"  {scenario}: φ={phase:.2f}°")

    for area_mode in modes:
        for fuel in FUELS_T:
            for n in N_LIST:
                if make_cfg(scenario, fuel, n, area_mode) is None:
                    continue
                jobs.append((scenario, fuel, n, area_mode, phase))

    rows = []
    best = None
    evaluated = 0
    n_workers = min(18, max(1, len(jobs)))
    print(f"  {scenario}: {len(jobs)} точек, {n_workers} процессов")
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = {pool.submit(_eval_job, job): job for job in jobs}
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is None:
                continue
            evaluated += 1
            rows.append(rec)
            mark = ""
            if rec["ok"] and math.isfinite(rec["t_650"]):
                if best is None or rec["t_650"] < best["t_650"]:
                    cfg = make_cfg(scenario, rec["fuel_t"], rec["n"], rec["area_mode"])
                    best = {**rec, "cfg": cfg}
                    mark = "  (лучшее)"
            t_str = f"{rec['t_650']:.2f}" if rec["ok"] and math.isfinite(rec["t_650"]) else "—"
            print(
                f"  [{scenario} {evaluated}] {rec['area_mode']:8s} fuel={rec['fuel_t']:2.0f} т "
                f"N={rec['n']:3d} wet={rec['wet_t']:.1f} т "
                f"S={rec['area_m2']:.0f} м² t={t_str}{mark}",
                flush=True,
            )

    elapsed = time.time() - t0
    print(f"  {scenario}: {evaluated} точек за {elapsed:.1f} с")
    return {
        "scenario": scenario,
        "rows": rows,
        "best": best,
        "phase": phase,
        "elapsed_s": elapsed,
        "evaluated": evaluated,
    }


def save_plots(scenario: str, pack: dict) -> dict | None:
    best = pack.get("best")
    if best is None:
        print(f"  {scenario}: оптимум не найден, графики пропущены")
        return None
    img = IMG[scenario]
    img.mkdir(parents=True, exist_ok=True)
    cfg: HybridConfig = best["cfg"]
    fl.set_venus_phase_deg(pack["phase"])
    flight = fl.simulate(cfg, scenario=scenario, record_history=True, full_mission=True)

    h = flight["history"]
    t_y = h["t"] / SECONDS_PER_YEAR
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_y, h["v_km_s"], color="C0", label="|v| гелиоцентрическая")
    if np.isfinite(flight.get("min_d_ven_t_years", float("nan"))):
        ax.axvline(flight["min_d_ven_t_years"], color="C4", ls="-", lw=1.0,
                   label=f"GA ({flight['min_d_ven_t_years']:.2f} лет)")
    if np.isfinite(flight["fuel_out_years"]):
        ax.axvline(flight["fuel_out_years"], color="C1", ls="--", lw=0.9,
                   label=f"топливо ({flight['fuel_out_years']:.2f} лет)")
    if np.isfinite(flight["jettison_years"]):
        ax.axvline(flight["jettison_years"], color="C5", ls=":", lw=0.9,
                   label=f"сброс СБ ({flight['jettison_years']:.2f} лет)")
    if flight["reached_focus"]:
        ax.axvline(flight["focus_arrival_years"], color="C2", ls="-.", lw=0.9,
                   label=f"650 а.е. ({flight['focus_arrival_years']:.1f} лет)")
    ax.set_xlabel("Время, годы")
    ax.set_ylabel("Скорость относительно Солнца, км/с")
    ax.set_title(f"{scenario}: скорость (оптимум)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(img / "velocity_opt.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_y, h["r_sun_au"], color="C1", label="Расстояние от Солнца")
    ax.axhline(FOCAL_DISTANCE_AU, color="gray", ls="--", lw=0.9, label="СГЛ (650 а.е.)")
    ax.axhline(0.2, color="C3", ls=":", lw=0.8, alpha=0.7, label="r=0,2 а.е.")
    if flight["reached_focus"]:
        ax.axvline(flight["focus_arrival_years"], color="C2", ls="-.", lw=0.9,
                   label=f"прибытие ({flight['focus_arrival_years']:.1f} лет)")
    ax.set_xlabel("Время, годы")
    ax.set_ylabel("Расстояние от Солнца, а.е.")
    ax.set_title(f"{scenario}: расстояние (оптимум)")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(img / "distance_opt.png", dpi=150)
    plt.close(fig)

    rows = pack["rows"]
    by_wet: dict[float, float] = {}
    for rec in rows:
        if not math.isfinite(rec["t_650"]):
            continue
        w = rec["wet_t"]
        if w not in by_wet or rec["t_650"] < by_wet[w]:
            by_wet[w] = rec["t_650"]
    if by_wet:
        wet = np.array(sorted(by_wet))
        tt = np.array([by_wet[w] for w in wet])
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(wet, tt, "o-", color="C0", ms=5, label="Лучшая точка при данной массе")
        ax.plot(best["wet_t"], best["t_650"], "o", color="red", ms=11,
                label=f"оптимум: {best['t_650']:.2f} лет @ {best['wet_t']:.1f} т")
        ax.set_xlabel("Стартовая (мокрая) масса зонда, т")
        ax.set_ylabel("Время полёта до 650 а.е., лет")
        ax.set_title(f"{scenario}: длительность от стартовой массы")
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(img / "time_vs_wet_mass_opt.png", dpi=150)
        plt.close(fig)

    mode = best["area_mode"]
    fuels = sorted({r["fuel_t"] for r in rows if r["area_mode"] == mode})
    ns = sorted({r["n"] for r in rows if r["area_mode"] == mode})
    grid = np.full((len(fuels), len(ns)), np.nan)
    fi = {f: i for i, f in enumerate(fuels)}
    ni = {n: j for j, n in enumerate(ns)}
    for rec in rows:
        if rec["area_mode"] != mode:
            continue
        grid[fi[rec["fuel_t"]], ni[rec["n"]]] = rec["t_650"]
    fig, ax = plt.subplots(figsize=(10, 6))
    pcm = ax.pcolormesh(ns, fuels, grid, shading="auto", cmap="viridis_r")
    fig.colorbar(pcm, ax=ax).set_label("Время до 650 а.е., лет")
    ax.plot(best["n"], best["fuel_t"], "o", color="red", ms=11,
            label=f"оптимум: {best['t_650']:.2f} лет")
    ax.set_xlabel("Число двигателей NEXT (NEP)" if scenario == "G" else "Число двигателей NEXT")
    ax.set_ylabel("Масса топлива, т")
    ax.set_title(f"{scenario}: время до 650 а.е. (режим СБ: {mode})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(img / "time_vs_fuel_n_opt.png", dpi=150)
    plt.close(fig)

    pack["flight"] = flight
    return flight


def au_per_year(v_km_s: float) -> float:
    return v_km_s * 1000.0 / AU_METERS * SECONDS_PER_YEAR


def _jsonable(rec: dict) -> dict:
    out = {}
    for k, v in rec.items():
        if k in ("cfg", "res"):
            continue
        if isinstance(v, float):
            out[k] = None if not math.isfinite(v) else v
        else:
            out[k] = v
    return out


def write_summary(scenario: str, pack: dict, flight: dict) -> Path:
    out = OUT / scenario / "summary_opt.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    best = pack["best"]
    if best is None:
        out.write_text(f"=== {scenario} — оптимум не найден ===\n", encoding="utf-8")
        return out
    cfg: HybridConfig = best["cfg"]
    dep = flight["departure"]
    lines = [
        f"=== {scenario} — сводка ===",
        "",
        f"Сценарий: {scenario}",
        f"Перебор: {pack['evaluated']} точек за {pack['elapsed_s']:.1f} с, φ={pack['phase']:.2f}°.",
        "",
        "Starship v3 (торможение):",
        f"  Δv:                   {dep['delta_v_m_s']/1000:.2f} км/с",
        f"  v∞:                   {flight['v_inf_km_s']:.2f} км/с (ретроградный)",
        f"  баллист. перигелий:   {flight['ballistic_perihelion_au']:.4f} а.е.",
        "",
        "Оптимальная конфигурация:",
        f"  топливо (Xe):         {cfg.fuel_mass_kg/1000:.2f} т",
        f"  число NEXT (SEP):     {cfg.n_thrusters}",
        f"  число NEXT (NEP):     {cfg.n_nep if cfg.has_reactor else 0}",
        f"  площадь СБ:           {cfg.array_area_m2:.1f} м² ({cfg.array_mass_kg:.0f} кг)",
        f"  режим площади:        {best['area_mode']}",
        f"  ЯЭУ:                  {'нет' if not cfg.has_reactor else f'{cfg.reactor_electric_kw:.1f} кВтэ ({cfg.reactor_mass_kg:.0f} кг)'}",
        f"  совместное охлаждение: {'да' if cfg.shared_cooling else 'нет'}",
        f"  масса NEXT:           {cfg.thrusters_mass_kg:.0f} кг",
        f"  конструкция (0.08):   {cfg.structure_mass_kg:.0f} кг",
        f"  ПН + лазер:           249 кг",
        f"  сухая масса:          {cfg.dry_mass_with_arrays_kg/1000:.2f} т",
        f"  мокрая масса:         {cfg.wet_mass_kg/1000:.2f} т",
        f"  тяга SEP макс., Н:    {cfg.n_thrusters * 0.237:.3f}",
        f"  тяга NEP, Н:          {(cfg.n_nep * 0.237) if cfg.has_reactor else 0:.3f}",
        f"  номинал выгорания NEP:{(cfg.fuel_mass_kg / (cfg.n_nep * (cfg.mass_flow_kg_s / max(cfg.n_thrusters, 1))) / SECONDS_PER_YEAR) if cfg.has_reactor else float('nan'):.2f} лет",
        "",
        "Гравитационный манёвр:",
        f"  использован:          {'да' if flight['use_venus_ga'] else 'нет'}",
    ]
    if flight["use_venus_ga"]:
        r_ven = 6051.8e3
        d_m = flight["min_d_ven_au"] * 1.496e11
        n_rv = d_m / r_ven
        lines += [
            f"  фаза Венеры:          {flight['venus_phase_deg']:.2f}°",
            f"  время пролёта:        {flight['min_d_ven_t_years']:.3f} лет",
            f"  мин. дистанция:       {flight['min_d_ven_au']:.5f} а.е. (≈{n_rv:.1f} R_Venus)",
            f"  сторона:              {'сзади' if flight['flyby_behind'] else 'спереди'}",
            f"  |v| до/после:         {flight['v_before_flyby_km_s']:.2f} / {flight['v_after_flyby_km_s']:.2f} км/с",
            f"  Δ|v|:                 {flight['ga_delta_v_km_s']:+.2f} км/с",
            f"  перигелий после GA:   {flight['rp_after_ga_au']:.4f} а.е.",
        ]
    lines += [
        "",
        "Результаты полёта:",
        f"  мин. r☉:              {flight['min_r_sun_au']:.4f} а.е. ({'OK' if flight['sun_distance_ok'] else 'НАРУШЕНИЕ'})",
        f"  сброс СБ:             {flight['jettison_years']:.3f} лет" if np.isfinite(flight["jettison_years"]) else "  сброс СБ:             —",
        f"  старт NEP:            {flight['reactor_start_years']:.3f} лет" if np.isfinite(flight["reactor_start_years"]) else "  старт NEP:            —",
        f"  топливо кончилось:    {flight['fuel_out_years']:.3f} лет" if np.isfinite(flight["fuel_out_years"]) else "  топливо кончилось:    —",
        f"  достижение 650 а.е.:  {flight['focus_arrival_years']:.2f} лет",
        f"  |v| на 650 а.е.:      {flight['final_v_km_s']:.2f} км/с",
        f"  |v| (а.е./год):       {au_per_year(flight['final_v_km_s']):.2f}",
        "",
        f"Δt к A ({T6A:.2f} лет): {flight['focus_arrival_years']-T6A:+.2f}",
        f"Δt к B ({T6B:.2f} лет): {flight['focus_arrival_years']-T6B:+.2f}",
        f"Δt к C ({T6C:.2f} лет): {flight['focus_arrival_years']-T6C:+.2f}",
        "",
    ]
    out.write_text("\n".join(lines), encoding="utf-8")
    js = {
        "scenario": scenario,
        "phase": pack["phase"],
        "elapsed_s": pack["elapsed_s"],
        "evaluated": pack["evaluated"],
        "best": _jsonable(best),
        "rows": [_jsonable(r) for r in pack["rows"]],
        "flight": {
            "t_650": float(flight["focus_arrival_years"]),
            "v_km_s": float(flight["final_v_km_s"]),
            "v_au_yr": au_per_year(flight["final_v_km_s"]),
            "fuel_out": float(flight["fuel_out_years"]),
            "jettison": float(flight["jettison_years"]),
            "reactor_start": float(flight["reactor_start_years"]),
            "min_r": float(flight["min_r_sun_au"]),
            "v_inf": float(flight["v_inf_km_s"]),
            "rp_ballistic": float(flight["ballistic_perihelion_au"]),
            "use_venus": bool(flight["use_venus_ga"]),
            "phase_deg": float(flight["venus_phase_deg"]),
            "ga_t": float(flight["min_d_ven_t_years"]) if np.isfinite(flight["min_d_ven_t_years"]) else None,
            "ga_d": float(flight["min_d_ven_au"]) if np.isfinite(flight["min_d_ven_au"]) else None,
            "ga_behind": bool(flight["flyby_behind"]),
            "v_before": float(flight["v_before_flyby_km_s"]) if np.isfinite(flight["v_before_flyby_km_s"]) else None,
            "v_after": float(flight["v_after_flyby_km_s"]) if np.isfinite(flight["v_after_flyby_km_s"]) else None,
            "ga_dv": float(flight["ga_delta_v_km_s"]) if np.isfinite(flight["ga_delta_v_km_s"]) else None,
            "rp_after_ga": float(flight["rp_after_ga_au"]) if np.isfinite(flight["rp_after_ga_au"]) else None,
            "delta_v_starship": float(dep["delta_v_m_s"]) / 1000.0,
        },
    }
    (OUT / scenario / "sweep_opt.json").write_text(
        json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def main() -> None:
    scenarios = sys.argv[1:] or ["D", "E", "F", "G"]
    for s in scenarios:
        print(f"\n======== сценарий {s} ========")
        pack = sweep_scenario(s)
        flight = save_plots(s, pack)
        if pack["best"] is not None and flight is not None:
            path = write_summary(s, pack, flight)
            print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
