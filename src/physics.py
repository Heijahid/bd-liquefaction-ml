"""Seed-Idriss simplified liquefaction triggering procedure (SPT-based).

References (methods, not data):
- Seed & Idriss (1971) simplified procedure.
- Idriss & Boulanger (2008) CRR curve as a function of (N1)60cs and
  magnitude scaling factor MSF = 6.9*exp(-Mw/4) - 0.058 (capped at 1.8).
- rd depth-reduction factor: Idriss (1999) formulation.
"""
import math


def rd_factor(depth_m: float, mw: float) -> float:
    """Stress reduction coefficient rd (Idriss 1999)."""
    alpha = -1.012 - 1.126 * math.sin(depth_m / 11.73 + 5.133)
    beta = 0.106 + 0.118 * math.sin(depth_m / 11.28 + 5.142)
    return math.exp(alpha + beta * mw)


def csr(amax_g: float, depth_m: float, gw_depth_m: float, mw: float,
        gamma: float = 18.0, gamma_sat: float = 19.0) -> float:
    """Cyclic stress ratio at depth."""
    if depth_m <= gw_depth_m:
        return 0.0  # above water table: not saturated, no liquefaction
    sigma_v = gamma * gw_depth_m + gamma_sat * (depth_m - gw_depth_m)
    u = 9.81 * (depth_m - gw_depth_m)
    sigma_v_eff = sigma_v - u
    return 0.65 * amax_g * (sigma_v / sigma_v_eff) * rd_factor(depth_m, mw)


def crr_75(n160cs: float) -> float:
    """Cyclic resistance ratio for Mw 7.5 (Idriss & Boulanger 2008)."""
    n = min(n160cs, 37.5)
    return math.exp(n / 14.1 + (n / 126.0) ** 2 - (n / 23.6) ** 3
                    + (n / 25.4) ** 4 - 2.80)


def msf(mw: float) -> float:
    """Magnitude scaling factor (Idriss & Boulanger 2008), capped."""
    return min(6.9 * math.exp(-mw / 4.0) - 0.058, 1.8)


def factor_of_safety(amax_g, depth_m, gw_depth_m, mw, n160cs) -> float:
    """FS = CRR_Mw / CSR. FS < 1 => liquefaction predicted."""
    c = csr(amax_g, depth_m, gw_depth_m, mw)
    if c == 0:
        return float("inf")
    return crr_75(n160cs) * msf(mw) / c
