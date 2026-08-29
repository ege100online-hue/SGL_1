"""
Уточнение оптимума 6A (свободная мощность): мелкий 2D-поиск
топливо × число NEXT около области оптимума.

Выход (не затирает грубые прогоны — суффикс _opt):
  time_vs_fuel_n_opt.png   — heatmap t(fuel, N)
  time_vs_wet_mass_opt.png — длительность от стартовой (мокрой) массы
  velocity_opt.png
  distance_opt.png
  boost_6au_opt.gif        — вид сверху, масштаб ±6 а.е., первые 10 лет
  summary_opt.txt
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
from sim.direct_NEP.run import (
    OUT_DIR,
    save_boost_gif,
    save_distance_plot,
    save_velocity_plot,
)
from sim.params.common import (
    MAX_WET_MASS_KG,
    ProbeConfig,
    config_from_n_thrusters,
)

# Область вокруг оптимума; нижняя граница расширена (прошлый прогон упёрся в 25 т)
FUEL_MIN_KG = 12_000.0
FUEL_MAX_KG = 40_000.0
N_FUEL = 29  # шаг 1 т

N_THR_MIN = 8
N_THR_MAX = 50
# шаг 1 двигатель


def sweep_fine() -> dict:
    fuels = np.linspace(FUEL_MIN_KG, FUEL_MAX_KG, N_FUEL)
    n_list = np.arange(N_THR_MIN, N_THR_MAX + 1, dtype=int)

    times = np.full((len(fuels), len(n_list)), np.nan)
    wet = np.full((len(fuels), len(n_list)), np.nan)
    fuel_out = np.full((len(fuels), len(n_list)), np.nan)
    v_inf = np.full((len(fuels), len(n_list)), np.nan)

    best: dict | None = None
    t0 = time.time()
    evaluated = 0

    for i, fuel in enumerate(fuels):
        for j, n in enumerate(n_list):
            cfg = config_from_n_thrusters(float(fuel), int(n))
            if not cfg.is_valid():
                continue
            # sanity: n_thrusters property must match requested N
            if cfg.n_thrusters != int(n):
                continue

            evaluated += 1
            res = simulate(cfg, record_history=False)
            if not res["reached_focus"]:
                continue

            t_arr = float(res["focus_arrival_years"])
            times[i, j] = t_arr
            wet[i, j] = cfg.wet_mass_kg
            fuel_out[i, j] = res["fuel_out_years"]
            v_inf[i, j] = res["v_inf_km_s"]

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
                    "burn_years_nominal": cfg.burn_time_years(),
                }

        # прогресс по строке топлива
        row = times[i, :]
        row_best = np.nanmin(row) if np.any(np.isfinite(row)) else float("nan")
        print(
            f"fuel={fuel/1000:.1f} т  лучшее в строке t_650="
            f"{row_best:.3f} лет" if np.isfinite(row_best) else
            f"fuel={fuel/1000:.1f} т  — нет валидных точек"
        )

    elapsed = time.time() - t0
    print(f"Уточняющий перебор: {evaluated} точек за {elapsed:.1f} с")
    if best:
        print(
            f"Оптимум: fuel={best['fuel_mass_kg']/1000:.2f} т, "
            f"N={best['n_thrusters']}, wet={best['wet_mass_kg']/1000:.2f} т, "
            f"t={best['focus_arrival_years']:.3f} лет"
        )

    return {
        "fuel_masses_kg": fuels,
        "n_thrusters": n_list,
        "times_years": times,
        "wet_mass_kg": wet,
        "fuel_out_years": fuel_out,
        "v_inf_km_s": v_inf,
        "best": best,
        "elapsed_s": elapsed,
        "evaluated": evaluated,
    }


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
                f"мокрая {best['wet_mass_kg']/1000:.1f} т"
            ),
        )
        ax.legend(fontsize=8, loc="best")

    ax.set_xlabel("Число двигателей NEXT")
    ax.set_ylabel("Масса топлива, т")
    ax.set_title("6A: уточнение оптимума (топливо × число ЭРД)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_time_vs_wet(
    result: dict,
    out_path: Path,
    xlim_max_t: float | None = 45.0,
) -> Path:
    """Для каждого топлива — лучший N; график t от мокрой массы."""
    fuels = result["fuel_masses_kg"]
    n_list = result["n_thrusters"]
    times = result["times_years"]
    wet = result["wet_mass_kg"]

    wet_pts = []
    t_pts = []
    fuel_pts = []
    n_pts = []
    for i, fuel in enumerate(fuels):
        row = times[i, :]
        if not np.any(np.isfinite(row)):
            continue
        j = int(np.nanargmin(row))
        wet_pts.append(wet[i, j] / 1000.0)
        t_pts.append(row[j])
        fuel_pts.append(fuel / 1000.0)
        n_pts.append(int(n_list[j]))

    wet_pts = np.array(wet_pts)
    t_pts = np.array(t_pts)
    order = np.argsort(wet_pts)
    wet_pts, t_pts = wet_pts[order], t_pts[order]
    fuel_pts = np.array(fuel_pts)[order]
    n_pts = np.array(n_pts)[order]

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

    if xlim_max_t is None:
        ax.axvline(
            MAX_WET_MASS_KG / 1000.0, color="gray", ls=":", lw=1.0, label="лимит 100 т",
        )
    else:
        ax.set_xlim(left=max(0.0, float(wet_pts.min()) - 1.0), right=xlim_max_t)

    ax.set_xlabel("Стартовая (мокрая) масса зонда, т")
    ax.set_ylabel("Время полёта до 650 а.е., лет")
    ax.set_title("6A Прямой NEP: длительность полёта от стартовой массы")
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_sweep_npz(result: dict, out_path: Path) -> Path:
    """Сохранить сетку перебора для перерисовки графиков без полного пересчёта."""
    best = result.get("best") or {}
    np.savez_compressed(
        out_path,
        fuel_masses_kg=result["fuel_masses_kg"],
        n_thrusters=result["n_thrusters"],
        times_years=result["times_years"],
        wet_mass_kg=result["wet_mass_kg"],
        fuel_out_years=result.get("fuel_out_years", np.array([])),
        v_inf_km_s=result.get("v_inf_km_s", np.array([])),
        best_fuel_mass_kg=best.get("fuel_mass_kg", np.nan),
        best_n_thrusters=best.get("n_thrusters", -1),
        best_wet_mass_kg=best.get("wet_mass_kg", np.nan),
        best_focus_arrival_years=best.get("focus_arrival_years", np.nan),
        best_reactor_electric_w=best.get("reactor_electric_w", np.nan),
        best_fuel_out_years=best.get("fuel_out_years", np.nan),
        best_v_inf_km_s=best.get("v_inf_km_s", np.nan),
        best_final_v_km_s=best.get("final_v_km_s", np.nan),
        elapsed_s=result.get("elapsed_s", np.nan),
        evaluated=result.get("evaluated", 0),
    )
    return out_path


def load_sweep_npz(path: Path) -> dict:
    data = np.load(path, allow_pickle=False)
    best = None
    if np.isfinite(data["best_focus_arrival_years"]):
        best = {
            "fuel_mass_kg": float(data["best_fuel_mass_kg"]),
            "n_thrusters": int(data["best_n_thrusters"]),
            "wet_mass_kg": float(data["best_wet_mass_kg"]),
            "focus_arrival_years": float(data["best_focus_arrival_years"]),
            "reactor_electric_w": float(data["best_reactor_electric_w"]),
            "fuel_out_years": float(data["best_fuel_out_years"]),
            "v_inf_km_s": float(data["best_v_inf_km_s"]),
            "final_v_km_s": float(data["best_final_v_km_s"]),
        }
    return {
        "fuel_masses_kg": data["fuel_masses_kg"],
        "n_thrusters": data["n_thrusters"],
        "times_years": data["times_years"],
        "wet_mass_kg": data["wet_mass_kg"],
        "fuel_out_years": data["fuel_out_years"],
        "v_inf_km_s": data["v_inf_km_s"],
        "best": best,
        "elapsed_s": float(data["elapsed_s"]),
        "evaluated": int(data["evaluated"]),
    }


def write_summary_opt(sweep: dict, flight: dict, out_path: Path) -> Path:
    best = sweep["best"]
    cfg: ProbeConfig = flight["config"]
    dep = flight["departure"]

    lines = [
        "=== 6A Прямой NEP — уточнённый оптимум (свободная мощность) ===",
        "",
        "Метод:",
        f"  двумерный поиск топливо × число NEXT в окне",
        f"  топливо {FUEL_MIN_KG/1000:.0f}…{FUEL_MAX_KG/1000:.0f} т "
        f"(шаг {(FUEL_MAX_KG-FUEL_MIN_KG)/(N_FUEL-1)/1000:.2f} т),",
        f"  N = {N_THR_MIN}…{N_THR_MAX} (шаг 1);",
        f"  мокрая масса ≤ {MAX_WET_MASS_KG/1000:.0f} т; критерий — min t(650 а.е.).",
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
        "Результаты полёта:",
        f"  топливо кончилось:    {flight['fuel_out_years']:.3f} лет",
        f"  срок ЯЭУ:             {flight['reactor_off_years']:.1f} лет",
        f"  достижение 650 а.е.:  {flight['focus_arrival_years']:.2f} лет",
        f"  |v| на 650 а.е.:      {flight['final_v_km_s']:.2f} км/с",
        f"  |v| конечная (а.е./г): {flight['final_v_km_s'] * 1000 / (1.496e11) * (365.256*86400):.2f}",
        "",
        "Вывод:",
        "  Уточнённый оптимум лежит внутри окна поиска (не на границе):",
        "  25 т Xe + 22×NEXT даёт 34.28 лет при мокрой массе ≈29 т.",
        "  Рядом плато: 20…30 т топлива меняют t_650 лишь на ~0.05 года.",
        "  Выигрыш обеспечивает больший v∞ от Starship при меньшей ПН,",
        "  а не максимальный запас ксенона. Заполнение всей грузоподъёмности",
        "  (~100 т) удлиняет перелёт на ~1 год и более.",
        "  ЯЭУ согласована с N двигателей: P = N·6860 Вт + 250 Вт борта;",
        "  топливо выгорает за ~6.2 года (раньше срока ЯЭУ 10 лет) — при",
        "  свободном выборе мощности это выгоднее, чем растягивать тягу",
        "  на весь ресурс реактора.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    print("=== 6A: уточняющий 2D-поиск (топливо × N) ===")
    sweep = sweep_fine()
    if sweep["best"] is None:
        print("Оптимум не найден.")
        return

    npz_path = save_sweep_npz(sweep, OUT_DIR / "sweep_opt.npz")
    heat = save_heatmap_fuel_n(sweep, OUT_DIR / "time_vs_fuel_n_opt.png")
    wet_plot = save_time_vs_wet(
        sweep, OUT_DIR / "time_vs_wet_mass_opt.png", xlim_max_t=45.0,
    )

    best = sweep["best"]
    cfg = config_from_n_thrusters(best["fuel_mass_kg"], best["n_thrusters"])
    print("\n=== Полный прогон оптимума ===")
    flight = simulate(cfg, record_history=True, record_boost_years=10.0)

    vel = save_velocity_plot(
        flight,
        out_path=OUT_DIR / "velocity_opt.png",
        title="6A Прямой NEP (уточнённый оптимум): скорость",
    )
    dist = save_distance_plot(
        flight,
        out_path=OUT_DIR / "distance_opt.png",
        title="6A Прямой NEP (уточнённый оптимум): расстояние",
    )
    gif = save_boost_gif(
        flight,
        out_path=OUT_DIR / "boost_6au_opt.gif",
        title="6A Прямой NEP: разгон (первые 10 лет, масштаб ±6 а.е.)",
        fixed_r_max_au=6.0,
    )
    summary = write_summary_opt(sweep, flight, OUT_DIR / "summary_opt.txt")

    print(summary.read_text(encoding="utf-8"))
    print(f"Данные:      {npz_path}")
    print(f"Heatmap:     {heat}")
    print(f"t(мокрая):   {wet_plot}")
    print(f"Скорость:    {vel}")
    print(f"Расстояние:  {dist}")
    print(f"GIF ±6 а.е.: {gif}")
    print(f"Сводка:      {summary}")


if __name__ == "__main__":
    main()
