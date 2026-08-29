"""
Общие параметры миссии к СГЛ по статье SGL_1-5 (v1.5).

Источник: Крылов В.С., «Проектный поиск для отправки тяжелого зонда
к солнечной гравитационной линзе», версия 1.5, 25.07.2026
(text/SGL_1-5.pdf).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sim.params.planets import GM_SUN

# --- Единицы и астрономия ---
AU_METERS = 1.496e11
SECONDS_PER_DAY = 24 * 3600
SECONDS_PER_YEAR = 365.256 * SECONDS_PER_DAY
SECONDS_PER_HOUR = 3600

EARTH_ORBIT_AU = 1.0
EARTH_PERIOD_YEARS = 1.0
OMEGA_EARTH = 2 * math.pi / (EARTH_PERIOD_YEARS * SECONDS_PER_YEAR)

FOCAL_DISTANCE_AU = 650.0
MIN_SUN_DISTANCE_AU = 0.2  # §4 допущения

# --- Шаги интегрирования (статья §4) ---
DT_ACTIVE_S = 2 * SECONDS_PER_HOUR   # до GA / на активной тяге
DT_COAST_S = 1 * SECONDS_PER_DAY     # после выключения тяги
MAX_MISSION_YEARS = 150.0
MAX_STEPS = 5_000_000

# --- Полезная нагрузка и служебные системы (§4) ---
PAYLOAD_MASS_KG = 99.0
LASER_MASS_KG = 150.0
LASER_POWER_W = 250.0
HOUSEKEEPING_POWER_W = LASER_POWER_W
STRUCTURE_MASS_FRACTION = 0.08

MAX_WET_MASS_KG = 100_000.0

# --- ЭРД NEXT (таблица 3) ---
THRUSTER_MASS_KG = 14.0
THRUSTER_INPUT_POWER_W = 6860.0
THRUSTER_THRUST_N = 0.237
ISP_S = 4170.0
G0 = 9.81
V_E = ISP_S * G0
MASS_FLOW_PER_THRUSTER_KG_S = THRUSTER_THRUST_N / V_E

# --- ЯЭУ (таблица 5); α уже включает радиаторное охлаждение ---
REACTOR_EFFICIENCY = 0.25
REACTOR_SPECIFIC_MASS_KG_PER_KW = 8.8
REACTOR_LIFE_YEARS = 10.0

# --- СБ XTE-HF Spectrolab (таблица 4), для архитектур с SEP ---
SOLAR_ARRAY_SPECIFIC_MASS_KG_PER_M2 = 3.0
SOLAR_ARRAY_EFFICIENCY = 0.321
SOLAR_ARRAY_T_MAX_K = 453.0
SOLAR_CONSTANT_W_PER_M2 = 1360.0
STEFAN_BOLTZMANN = 5.67e-8
SOLAR_ARRAY_EMISSIVITY = 0.85
SOLAR_ARRAY_ABSORPTIVITY = 0.88


@dataclass(frozen=True)
class ProbeConfig:
    """Конфигурация зонда: топливо + электрическая мощность ЯЭУ."""

    fuel_mass_kg: float
    reactor_electric_w: float

    @property
    def reactor_electric_kw(self) -> float:
        return self.reactor_electric_w / 1000.0

    @property
    def reactor_mass_kg(self) -> float:
        return REACTOR_SPECIFIC_MASS_KG_PER_KW * self.reactor_electric_kw

    @property
    def n_thrusters(self) -> int:
        p_for_thrust = max(0.0, self.reactor_electric_w - HOUSEKEEPING_POWER_W)
        return int(math.floor(p_for_thrust / THRUSTER_INPUT_POWER_W))

    @property
    def thrusters_mass_kg(self) -> float:
        return self.n_thrusters * THRUSTER_MASS_KG

    @property
    def structure_mass_kg(self) -> float:
        return STRUCTURE_MASS_FRACTION * self.fuel_mass_kg

    @property
    def dry_mass_kg(self) -> float:
        return (
            PAYLOAD_MASS_KG
            + LASER_MASS_KG
            + self.structure_mass_kg
            + self.reactor_mass_kg
            + self.thrusters_mass_kg
        )

    @property
    def wet_mass_kg(self) -> float:
        return self.dry_mass_kg + self.fuel_mass_kg

    @property
    def total_thrust_n(self) -> float:
        return self.n_thrusters * THRUSTER_THRUST_N

    @property
    def mass_flow_kg_s(self) -> float:
        return self.n_thrusters * MASS_FLOW_PER_THRUSTER_KG_S

    def is_valid(self) -> bool:
        return (
            self.fuel_mass_kg > 0
            and self.reactor_electric_w > 0
            and self.n_thrusters >= 1
            and self.wet_mass_kg <= MAX_WET_MASS_KG + 1e-6
        )

    def burn_time_years(self) -> float:
        """Номинальное время выгорания топлива при полной тяге, лет."""
        if self.mass_flow_kg_s <= 0:
            return float("inf")
        return self.fuel_mass_kg / self.mass_flow_kg_s / SECONDS_PER_YEAR


def config_for_burn_years(
    fuel_mass_kg: float,
    burn_years: float = REACTOR_LIFE_YEARS,
) -> ProbeConfig:
    """
    Подобрать мощность ЯЭУ и N так, чтобы топливо выгорало за burn_years.

    N = round(m_fuel / (ṁ₁ · T)); P_e = N·6860 + housekeeping.
    """
    if fuel_mass_kg <= 0 or burn_years <= 0:
        raise ValueError("fuel_mass_kg и burn_years должны быть > 0")
    n_exact = fuel_mass_kg / (MASS_FLOW_PER_THRUSTER_KG_S * burn_years * SECONDS_PER_YEAR)
    n_thrusters = max(1, int(round(n_exact)))
    reactor_w = n_thrusters * THRUSTER_INPUT_POWER_W + HOUSEKEEPING_POWER_W
    return ProbeConfig(fuel_mass_kg=fuel_mass_kg, reactor_electric_w=float(reactor_w))


def config_from_n_thrusters(fuel_mass_kg: float, n_thrusters: int) -> ProbeConfig:
    """Конфиг по массе топлива и числу NEXT: P_e ровно на N двигателей + борт."""
    if n_thrusters < 1:
        raise ValueError("n_thrusters должен быть ≥ 1")
    reactor_w = n_thrusters * THRUSTER_INPUT_POWER_W + HOUSEKEEPING_POWER_W
    return ProbeConfig(fuel_mass_kg=fuel_mass_kg, reactor_electric_w=float(reactor_w))


def earth_state(t: float) -> tuple:
    """Позиция и скорость Земли на круговой орбите 1 а.е. (фаза 0 в t=0)."""
    import numpy as np

    ang = OMEGA_EARTH * t
    r = EARTH_ORBIT_AU * AU_METERS * np.array([math.cos(ang), math.sin(ang)])
    v = OMEGA_EARTH * EARTH_ORBIT_AU * AU_METERS * np.array(
        [-math.sin(ang), math.cos(ang)]
    )
    return r, v
