"""Конфигурация зонда для сценариев D–G (СБ ± ЯЭУ)."""
from __future__ import annotations

from dataclasses import dataclass

from sim.params.common import (
    HOUSEKEEPING_POWER_W,
    LASER_MASS_KG,
    MAX_WET_MASS_KG,
    PAYLOAD_MASS_KG,
    REACTOR_LIFE_YEARS,
    REACTOR_SPECIFIC_MASS_KG_PER_KW,
    STRUCTURE_MASS_FRACTION,
    THRUSTER_INPUT_POWER_W,
    THRUSTER_MASS_KG,
    THRUSTER_THRUST_N,
    MASS_FLOW_PER_THRUSTER_KG_S,
    SECONDS_PER_YEAR,
)
from sim.params.solar import array_mass_kg


@dataclass(frozen=True)
class HybridConfig:
    fuel_mass_kg: float
    n_thrusters: int
    array_area_m2: float
    has_reactor: bool
    shared_cooling: bool = False
    n_nep_thrusters: int | None = None

    @property
    def n_nep(self) -> int:
        if self.n_nep_thrusters is None:
            return self.n_thrusters
        return max(1, min(self.n_thrusters, int(self.n_nep_thrusters)))

    @property
    def reactor_electric_w(self) -> float:
        if not self.has_reactor:
            return 0.0
        return float(self.n_nep * THRUSTER_INPUT_POWER_W + HOUSEKEEPING_POWER_W)

    @property
    def reactor_electric_kw(self) -> float:
        return self.reactor_electric_w / 1000.0

    @property
    def reactor_mass_kg(self) -> float:
        if not self.has_reactor:
            return 0.0
        return REACTOR_SPECIFIC_MASS_KG_PER_KW * self.reactor_electric_kw

    @property
    def thrusters_mass_kg(self) -> float:
        return self.n_thrusters * THRUSTER_MASS_KG

    @property
    def array_mass_kg(self) -> float:
        return array_mass_kg(self.array_area_m2)

    @property
    def structure_mass_kg(self) -> float:
        return STRUCTURE_MASS_FRACTION * self.fuel_mass_kg

    @property
    def dry_mass_with_arrays_kg(self) -> float:
        return (
            PAYLOAD_MASS_KG
            + LASER_MASS_KG
            + self.structure_mass_kg
            + self.reactor_mass_kg
            + self.thrusters_mass_kg
            + self.array_mass_kg
        )

    @property
    def dry_mass_no_arrays_kg(self) -> float:
        return self.dry_mass_with_arrays_kg - self.array_mass_kg

    @property
    def wet_mass_kg(self) -> float:
        return self.dry_mass_with_arrays_kg + self.fuel_mass_kg

    @property
    def total_thrust_n(self) -> float:
        return self.n_thrusters * THRUSTER_THRUST_N

    @property
    def mass_flow_kg_s(self) -> float:
        return self.n_thrusters * MASS_FLOW_PER_THRUSTER_KG_S

    def is_valid(self) -> bool:
        return (
            self.fuel_mass_kg > 0
            and self.n_thrusters >= 1
            and self.array_area_m2 > 0
            and self.wet_mass_kg <= MAX_WET_MASS_KG + 1e-6
            and (self.has_reactor or not self.shared_cooling)
        )

    def burn_time_years(self) -> float:
        if self.mass_flow_kg_s <= 0:
            return float("inf")
        return self.fuel_mass_kg / self.mass_flow_kg_s / SECONDS_PER_YEAR
