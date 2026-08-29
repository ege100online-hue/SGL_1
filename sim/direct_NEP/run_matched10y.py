"""
6A с условием: топливо рассчитано на выгорание за 10 лет (срок ЯЭУ).

Результаты пишутся в отдельные файлы (*_matched10y.*), старые не трогаем.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from sim.direct_NEP.flight import simulate
from sim.direct_NEP.run import (
    OUT_DIR,
    save_boost_gif,
    save_distance_plot,
    save_velocity_plot,
    write_summary,
)
from sim.direct_NEP.sweep import save_matched_burn_plot, sweep_matched_burn
from sim.params.common import ProbeConfig, REACTOR_LIFE_YEARS


def write_summary_matched(
    sweep_result: dict,
    best_flight: dict,
    out_path: Path,
) -> Path:
    path = write_summary(sweep_result, best_flight, out_path=out_path)
    cfg: ProbeConfig = best_flight["config"]
    extra = (
        "\nУсловие перебора:\n"
        f"  топливо выгорает за ~{REACTOR_LIFE_YEARS:.0f} лет "
        f"(номинал {cfg.burn_time_years():.3f} лет)\n"
        f"  P и N подобраны из m_fuel / (ṁ · T)\n"
    )
    text = path.read_text(encoding="utf-8")
    # Заголовок и вставка условия
    text = text.replace(
        "=== 6A Прямой NEP — сводка ===",
        "=== 6A Прямой NEP — сводка (топливо на 10 лет ЯЭУ) ===",
        1,
    )
    path.write_text(text.rstrip() + "\n" + extra, encoding="utf-8")
    return path


def main() -> None:
    print("=== 6A: перебор при t_burn ≈ 10 лет ===")
    sweep_result = sweep_matched_burn(burn_years=REACTOR_LIFE_YEARS)
    plot_path = save_matched_burn_plot(
        sweep_result, out_path=OUT_DIR / "time_vs_fuel_matched10y.png",
    )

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

    vel_path = save_velocity_plot(
        flight,
        out_path=OUT_DIR / "velocity_matched10y.png",
        title="6A Прямой NEP (топливо на 10 лет): скорость",
    )
    dist_path = save_distance_plot(
        flight,
        out_path=OUT_DIR / "distance_matched10y.png",
        title="6A Прямой NEP (топливо на 10 лет): расстояние",
    )
    gif_path = save_boost_gif(
        flight,
        out_path=OUT_DIR / "boost_10y_matched10y.gif",
        title="6A Прямой NEP (топливо на 10 лет): разгон",
    )
    summary_path = write_summary_matched(
        sweep_result, flight, out_path=OUT_DIR / "summary_matched10y.txt",
    )

    # Подправить заголовки графиков через пересохранение не нужно —
    # в save_* уже общее название; уточним в summary.
    print(summary_path.read_text(encoding="utf-8"))
    print(f"Кривая t(fuel): {plot_path}")
    print(f"Скорость:       {vel_path}")
    print(f"Расстояние:     {dist_path}")
    print(f"GIF 10 лет:     {gif_path}")
    print(f"Сводка:         {summary_path}")


if __name__ == "__main__":
    main()
