"""
Модель солнечных батарей по статье: формулы (1)–(3), табл. 4.

P = (S0 / r²) · η · S_эфф,  S_эфф = S · cosθ.
Тепловой предел: панели поворачиваются, чтобы T ≤ T_max.
Сценарий G: сброс тепла ещё и через радиатор ЯЭУ (совместное охлаждение).
"""
from __future__ import annotations

import math

from sim.params.common import (
    REACTOR_EFFICIENCY,
    SOLAR_ARRAY_ABSORPTIVITY,
    SOLAR_ARRAY_EFFICIENCY,
    SOLAR_ARRAY_EMISSIVITY,
    SOLAR_ARRAY_SPECIFIC_MASS_KG_PER_M2,
    SOLAR_ARRAY_T_MAX_K,
    SOLAR_CONSTANT_W_PER_M2,
    STEFAN_BOLTZMANN,
    THRUSTER_INPUT_POWER_W,
)

# Падающий поток, при котором T = T_max при cosθ = 1
# σ T⁴ (ε_front + ε_back) = α · Φ · cosθ  (баланс на единицу площади)
_EPS_SUM = 2.0 * SOLAR_ARRAY_EMISSIVITY
FLUX_THERMAL_LIMIT_W_M2 = (
    STEFAN_BOLTZMANN
    * (SOLAR_ARRAY_T_MAX_K ** 4)
    * _EPS_SUM
    / SOLAR_ARRAY_ABSORPTIVITY
)


def array_mass_kg(area_m2: float) -> float:
    return area_m2 * SOLAR_ARRAY_SPECIFIC_MASS_KG_PER_M2


def area_for_power_at_flux(power_w: float, flux_w_m2: float) -> float:
    if flux_w_m2 <= 0 or power_w <= 0:
        return 0.0
    return power_w / (SOLAR_ARRAY_EFFICIENCY * flux_w_m2)


def area_thermal_limited(power_w: float) -> float:
    """Площадь, дающая power_w при тепловом пределе (перигелий)."""
    return area_for_power_at_flux(power_w, FLUX_THERMAL_LIMIT_W_M2)


def area_at_1au(power_w: float) -> float:
    return area_for_power_at_flux(power_w, SOLAR_CONSTANT_W_PER_M2)


def radiator_waste_capacity_w(reactor_electric_w: float) -> float:
    """Отводимое радиатором тепло ЯЭУ: (1/η − 1) P_э = 3 P_э при η=0.25."""
    if reactor_electric_w <= 0:
        return 0.0
    return reactor_electric_w * (1.0 / REACTOR_EFFICIENCY - 1.0)


def solar_electric_power_w(
    r_au: float,
    area_m2: float,
    *,
    shared_cooling: bool = False,
    radiator_waste_w: float = 0.0,
) -> float:
    """Электрическая мощность СБ, Вт. r_au — расстояние до Солнца, а.е."""
    if area_m2 <= 0 or r_au <= 1e-9:
        return 0.0
    flux = SOLAR_CONSTANT_W_PER_M2 / (r_au * r_au)

    if not shared_cooling:
        cos_th = min(1.0, FLUX_THERMAL_LIMIT_W_M2 / flux) if flux > 0 else 0.0
        return SOLAR_ARRAY_EFFICIENCY * flux * area_m2 * max(0.0, cos_th)

    # Совместное охлаждение: собственное излучение панелей при T_max
    # плюс радиатор ЯЭУ (реактор на этой фазе выключен).
    q_self = STEFAN_BOLTZMANN * (SOLAR_ARRAY_T_MAX_K ** 4) * _EPS_SUM * area_m2
    waste_cap = q_self + max(0.0, radiator_waste_w)
    alpha_minus_eta = SOLAR_ARRAY_ABSORPTIVITY - SOLAR_ARRAY_EFFICIENCY
    if alpha_minus_eta <= 1e-9 or flux <= 0:
        return 0.0
    s_eff_max = waste_cap / (flux * alpha_minus_eta)
    s_eff = min(area_m2, max(0.0, s_eff_max))
    return SOLAR_ARRAY_EFFICIENCY * flux * s_eff


def n_thrusters_from_power(power_w: float, n_installed: int, housekeeping_w: float) -> int:
    p_thrust = max(0.0, power_w - housekeeping_w)
    n = int(math.floor(p_thrust / THRUSTER_INPUT_POWER_W + 1e-12))
    return max(0, min(n_installed, n))
