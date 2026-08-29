"""
Разгон зондом полностью заправленным Starship v3 с НОО.

Статья SGL_1-5 задаёт сценарий «1 полностью заправленный Starship v3»,
но не приводит численную таблицу Ship. Здесь — открытые опорные оценки
(Wikipedia SpaceX Starship / Raptor), согласованные с постановкой задачи:
- сухая масса Ship ≈ 100 т;
- топливо Ship (полная заправка) ≈ 1500 т (Block 2 / V3 open);
- Isp вакуум RVac ≈ 380 с;
- НОО: круговая орбита R⊕ + 500 км.

Сценарий: после орбитальной дозаправки Ship с зондом как ПН выполняет
один проградный импульс; зонд отделяется с гиперболическим избытком v∞.
"""

from __future__ import annotations

import math

from sim.params.common import G0

# --- Starship v3 (открытые оценки) ---
SHIP_DRY_MASS_KG = 100_000.0
SHIP_PROPELLANT_KG = 1_500_000.0
SHIP_ISP_VAC_S = 380.0

GM_EARTH = 3.986_004_418e14  # м³/с²
EARTH_RADIUS_M = 6_378_137.0
LEO_ALTITUDE_M = 500_000.0
LEO_RADIUS_M = EARTH_RADIUS_M + LEO_ALTITUDE_M


def tsiolkovsky_delta_v_m_s(
    propellant_kg: float,
    dry_plus_payload_kg: float,
    isp_s: float = SHIP_ISP_VAC_S,
) -> float:
    """Δv = Isp·g0·ln(m0/mf)."""
    m0 = dry_plus_payload_kg + propellant_kg
    mf = dry_plus_payload_kg
    if mf <= 0 or m0 <= mf:
        return 0.0
    return isp_s * G0 * math.log(m0 / mf)


def leo_circular_speed_m_s(radius_m: float = LEO_RADIUS_M) -> float:
    return math.sqrt(GM_EARTH / radius_m)


def leo_escape_speed_m_s(radius_m: float = LEO_RADIUS_M) -> float:
    return math.sqrt(2.0 * GM_EARTH / radius_m)


def departure_v_inf_m_s(probe_wet_mass_kg: float, *, braking: bool = False) -> dict:
    """
    v∞ после полного выжигания топлива Ship с зондом как ПН.

    braking=False — проградный отлёт (разгон относительно Солнца, 6A/6B).
    braking=True  — тот же |v∞|, но асимптота против скорости Земли (6C).

    Возвращает словарь с Δv, v_burn, v∞ и промежуточными величинами.
    """
    dry_plus_payload = SHIP_DRY_MASS_KG + probe_wet_mass_kg
    delta_v = tsiolkovsky_delta_v_m_s(SHIP_PROPELLANT_KG, dry_plus_payload)
    v_circ = leo_circular_speed_m_s()
    v_esc = leo_escape_speed_m_s()
    v_burn = v_circ + delta_v
    v_inf_sq = v_burn * v_burn - v_esc * v_esc
    v_inf = math.sqrt(v_inf_sq) if v_inf_sq > 0 else 0.0
    return {
        "probe_wet_mass_kg": probe_wet_mass_kg,
        "ship_dry_kg": SHIP_DRY_MASS_KG,
        "ship_propellant_kg": SHIP_PROPELLANT_KG,
        "isp_s": SHIP_ISP_VAC_S,
        "delta_v_m_s": delta_v,
        "v_circ_m_s": v_circ,
        "v_esc_m_s": v_esc,
        "v_burn_m_s": v_burn,
        "v_inf_m_s": v_inf,
        "braking": braking,
    }


if __name__ == "__main__":
    for m in (50_000.0, 80_000.0, 100_000.0):
        r = departure_v_inf_m_s(m)
        print(
            f"m_probe={m/1000:.0f} т | Δv={r['delta_v_m_s']/1000:.2f} км/с | "
            f"v∞={r['v_inf_m_s']/1000:.2f} км/с"
        )
