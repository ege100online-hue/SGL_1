"""
Параметры Солнца и планет по статье SGL_1-5 (v1.5), §5, таблица 2.

Источник: Крылов В.С., text/SGL_1-5.pdf
"""

from __future__ import annotations

import math

# Согласовано с common.AU_METERS / SECONDS_PER_YEAR (статья использует а.е. и годы)
AU_METERS = 1.496e11
SECONDS_PER_DAY = 24 * 3600
SECONDS_PER_YEAR = 365.256 * SECONDS_PER_DAY

# Универсальная гравитационная постоянная (для GM = G·M из масс статьи)
G_SI = 6.67430e-11  # м³·кг⁻¹·с⁻²

# --- Модель Солнца (§5) ---
SUN_MASS_KG = 1.988416e30  # [9]
GM_SUN = G_SI * SUN_MASS_KG

# --- Таблица 2. Венера [10] ---
VENUS_MASS_KG = 4.86731e24
GM_VENUS = G_SI * VENUS_MASS_KG
VENUS_ORBIT_AU = 0.7233
VENUS_PERIOD_YEARS = 0.615
VENUS_ORBITAL_SPEED_KM_S = 35.02
VENUS_APPROACH_AU = 0.1          # радиус сближения (учитывается гравитация)
VENUS_FORBIDDEN_AU = 0.00008     # запретный радиус (= 2 R_планеты)
VENUS_RADIUS_M = VENUS_FORBIDDEN_AU * AU_METERS / 2.0

# --- Таблица 2. Юпитер [11] ---
JUPITER_MASS_KG = 1.89813e27
GM_JUPITER = G_SI * JUPITER_MASS_KG
JUPITER_ORBIT_AU = 5.2038
JUPITER_PERIOD_YEARS = 11.862
JUPITER_ORBITAL_SPEED_KM_S = 13.06
JUPITER_APPROACH_AU = 2.0        # радиус сближения
JUPITER_FORBIDDEN_AU = 0.001     # запретный радиус (= 2 R_планеты)
JUPITER_RADIUS_M = JUPITER_FORBIDDEN_AU * AU_METERS / 2.0

OMEGA_VENUS = 2 * math.pi / (VENUS_PERIOD_YEARS * SECONDS_PER_YEAR)
OMEGA_JUPITER = 2 * math.pi / (JUPITER_PERIOD_YEARS * SECONDS_PER_YEAR)
