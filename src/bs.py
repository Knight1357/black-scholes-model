from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

__all__ = [
    "bs_price",
    "bs_price_forward",
    "bs_price_vec",
    "implied_vol",
    "implied_vol_forward",
    "newton",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "vanna",
    "volga",
    "charm",
    "speed",
    "all_greeks",
    "bsm_greeks_point",
    "bsm_iv_greeks_point",
    "bsm_iv_greeks_point_forward",
    "bsm_iv_greeks_df",
    "numerical_greeks",
]


def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    if T <= 0 or sigma <= 0:
        if option_type == "call":
            return max(S - K * math.exp(-r * max(T, 0.0)), 0.0)
        return max(K * math.exp(-r * max(T, 0.0)) - S, 0.0)

    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    if option_type == "call":
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_price_forward(F: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    df = math.exp(-r * max(T, 0.0))
    if T <= 0 or sigma <= 0:
        payoff = max(F - K, 0.0) if option_type == "call" else max(K - F, 0.0)
        return df * payoff

    sqrt_T = math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma**2 * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    df = math.exp(-r * T)
    if option_type == "call":
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def bs_price_vec(S, K, T, r, sigma, option_type: str = "call"):
    S, K, T, r, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, r, sigma))
    mask = (T > 0) & (sigma > 0)
    prices = np.where(
        option_type == "call",
        np.maximum(S - K * np.exp(-r * np.maximum(T, 0.0)), 0.0),
        np.maximum(K * np.exp(-r * np.maximum(T, 0.0)) - S, 0.0),
    )
    if np.any(mask):
        sqrt_T = np.sqrt(np.where(mask, T, 1.0))
        sig_sqrt = sigma * sqrt_T
        d1 = np.where(mask, (np.log(S / K) + (r + 0.5 * sigma**2) * T) / sig_sqrt, 0.0)
        d2 = d1 - sig_sqrt
        if option_type == "call":
            prices = np.where(mask, S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2), prices)
        else:
            prices = np.where(mask, K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1), prices)
    return prices


def newton(price: float, S: float, K: float, T: float, r: float, option_type: str = "call") -> float:
    def objective(vol: float) -> float:
        return bs_price(S, K, T, r, vol, option_type) - price

    sigma = 0.2
    sigma_min = 1e-4
    sigma_max = 10.0
    tol = 1e-4
    max_iter = 1000

    for _ in range(max_iter):
        diff = objective(sigma)
        if abs(diff) <= tol:
            return float(sigma)

        if T <= 0 or sigma <= 0:
            return float("nan")
        d1, _ = _d1d2(S, K, T, r, sigma)
        vega_raw = float(S * norm.pdf(d1) * math.sqrt(T))
        if not math.isfinite(vega_raw) or abs(vega_raw) < 1e-12:
            return float("nan")

        sigma_next = sigma - diff / vega_raw
        if not math.isfinite(sigma_next):
            return float("nan")
        sigma = min(max(sigma_next, sigma_min), sigma_max)

    return float("nan")


def implied_vol(price: float, S: float, K: float, T: float, r: float, option_type: str = "call", method: str = "brent") -> float:
    # if T == 0:
    #     T = 1.0 / 365.0
    if T <= 0:
        return float("nan")
    intrinsic = (
        max(S - K * math.exp(-r * T), 0.0)
        if option_type == "call"
        else max(K * math.exp(-r * T) - S, 0.0)
    )
    if price <= intrinsic + 1e-10:
        return float("nan")

    method = str(method).strip().lower()
    if method == "newton":
        return newton(price, S, K, T, r, option_type)
    if method != "brent":
        raise ValueError(f"unsupported implied vol method: {method}")

    def objective(vol: float) -> float:
        return bs_price(S, K, T, r, vol, option_type) - price

    try:
        return float(brentq(objective, 1e-4, 5.0, xtol=1e-4))
    except (ValueError, RuntimeError):
        return float("nan")


def implied_vol_forward(price: float, F: float, K: float, T: float, r: float, option_type: str = "call", method: str = "brent") -> float:
    if T <= 0:
        return float("nan")
    intrinsic = math.exp(-r * T) * (
        max(F - K, 0.0) if option_type == "call" else max(K - F, 0.0)
    )
    if price <= intrinsic + 1e-10:
        return float("nan")

    method = str(method).strip().lower()
    if method != "brent":
        raise ValueError(f"unsupported implied vol method: {method}")

    def objective(vol: float) -> float:
        return bs_price_forward(F, K, T, r, vol, option_type) - price

    try:
        return float(brentq(objective, 1e-4, 5.0, xtol=1e-4))
    except (ValueError, RuntimeError):
        return float("nan")


def _d1d2(S: float, K: float, T: float, r: float, sigma: float) -> tuple[float, float]:
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return d1, d2


def delta(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    if T <= 0 or sigma <= 0:
        if option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1, _ = _d1d2(S, K, T, r, sigma)
    if option_type == "call":
        return float(norm.cdf(d1))
    return float(norm.cdf(d1) - 1.0)


def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, _ = _d1d2(S, K, T, r, sigma)
    return float(norm.pdf(d1) / (S * sigma * math.sqrt(T)))


def vega(S: float, K: float, T: float, r: float, sigma: float, scale: float = 0.01) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, _ = _d1d2(S, K, T, r, sigma)
    return float(S * norm.pdf(d1) * math.sqrt(T) * scale)


def theta(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    days_per_year: float = 365.0,
) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, d2 = _d1d2(S, K, T, r, sigma)
    common = -S * norm.pdf(d1) * sigma / (2.0 * math.sqrt(T))
    if option_type == "call":
        return float((common - r * K * math.exp(-r * T) * norm.cdf(d2)) / days_per_year)
    return float((common + r * K * math.exp(-r * T) * norm.cdf(-d2)) / days_per_year)


def rho(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call", scale: float = 0.01, sign: float = 1.0) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    _, d2 = _d1d2(S, K, T, r, sigma)
    if option_type == "call":
        return float(sign * K * T * math.exp(-r * T) * norm.cdf(d2) * scale)
    return float(sign * -K * T * math.exp(-r * T) * norm.cdf(-d2) * scale)


def vanna(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, d2 = _d1d2(S, K, T, r, sigma)
    return float(-norm.pdf(d1) * d2 / sigma)


def volga(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, d2 = _d1d2(S, K, T, r, sigma)
    return float(S * norm.pdf(d1) * math.sqrt(T) * d1 * d2 / sigma)


def charm(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, d2 = _d1d2(S, K, T, r, sigma)
    pdf_d1 = norm.pdf(d1)
    term = pdf_d1 * (2.0 * r * T - d2 * sigma * math.sqrt(T)) / (2.0 * T * sigma * math.sqrt(T))
    if option_type == "call":
        return float(-term / 365.0)
    return float(-term / 365.0)


def speed(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if T <= 0 or sigma <= 0:
        return 0.0
    d1, _ = _d1d2(S, K, T, r, sigma)
    g = gamma(S, K, T, r, sigma)
    return float(-g / S * (d1 / (sigma * math.sqrt(T)) + 1.0))


def all_greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call", theta_days_per_year: float = 365.0, vega_scale: float = 0.01, rho_scale: float = 0.01, rho_sign: float = 1.0) -> dict:
    return {
        "Delta": delta(S, K, T, r, sigma, option_type),
        "Gamma": gamma(S, K, T, r, sigma),
        "Vega": vega(S, K, T, r, sigma, scale=vega_scale),
        "Theta": theta(S, K, T, r, sigma, option_type, days_per_year=theta_days_per_year),
        "Rho": rho(S, K, T, r, sigma, option_type, scale=rho_scale, sign=rho_sign),
        "Vanna": vanna(S, K, T, r, sigma),
        "Volga": volga(S, K, T, r, sigma),
        "Charm": charm(S, K, T, r, sigma, option_type),
        "Speed": speed(S, K, T, r, sigma),
    }


def bsm_greeks_point(
    S: float,
    K: float,
    sigma: float,
    T: float,
    r: float,
    option_type: str,
    theta_fd_minutes: int = 1,
    theta_days_per_year: float = 365.0,
    vega_scale: float = 0.01,
    rho_scale: float = 0.01,
    rho_sign: float = 1.0,
) -> dict:
    out = {
        "delta": 0.0,
        "gamma": 0.0,
        "vega": 0.0,
        "vega_point": 0.0,
        "theta": 0.0,
        "rho": 0.0,
        "vanna_point": 0.0,
        "volga_point2": 0.0,
        "theta_year": 0.0,
        "theta_day": 0.0,
    }
    if S <= 0 or K <= 0 or sigma <= 0 or T <= 0:
        return out

    out["delta"] = delta(S, K, T, r, sigma, option_type)
    out["gamma"] = gamma(S, K, T, r, sigma)
    out["vega"] = vega(S, K, T, r, sigma, scale=vega_scale)
    out["vega_point"] = out["vega"]
    out["theta"] = theta(S, K, T, r, sigma, option_type, days_per_year=theta_days_per_year)
    out["rho"] = rho(S, K, T, r, sigma, option_type, scale=rho_scale, sign=rho_sign)
    out["vanna_point"] = vanna(S, K, T, r, sigma) / 100.0
    out["volga_point2"] = volga(S, K, T, r, sigma) / 10000.0

    dt = theta_fd_minutes / (365.0 * 24.0 * 60.0)
    t2 = max(T - dt, 1e-12)
    v1 = bs_price(S, K, T, r, sigma, option_type)
    v2 = bs_price(S, K, t2, r, sigma, option_type)
    out["theta_year"] = float((v2 - v1) / dt)
    out["theta_day"] = float(out["theta_year"] / 365.0)
    return out


def bsm_iv_greeks_point(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    trading_days_per_year: float = 252.0,
    vega_scale: float = 0.01,
    rho_scale: float = 0.01,
    rho_sign: float = 1.0,
) -> dict:
    out = {
        "price_model": float("nan"),
        "pricing_error": float("nan"),
        "iv": float("nan"),
        "delta": float("nan"),
        "gamma": float("nan"),
        "vega": float("nan"),
        "theta": float("nan"),
        "rho": float("nan"),
        "iv_valid": False,
        "greeks_valid": False,
        "row_status": "invalid_input",
    }

    values = (price, S, K, T, r)
    if not all(math.isfinite(x) for x in values):
        return out
    if price < 0 or S <= 0 or K <= 0 or T <= 0:
        return out

    sigma = implied_vol(price, S, K, T, r, option_type)
    if not math.isfinite(sigma) or sigma <= 0:
        out["row_status"] = "iv_nan"
        return out

    price_model = bs_price(S, K, T, r, sigma, option_type)
    out.update(
        {
            "price_model": float(price_model),
            "pricing_error": float(price_model - price),
            "iv": float(sigma),
            "delta": float(delta(S, K, T, r, sigma, option_type)),
            "gamma": float(gamma(S, K, T, r, sigma)),
            "vega": float(vega(S, K, T, r, sigma, scale=vega_scale)),
            "theta": float(theta(S, K, T, r, sigma, option_type=option_type, days_per_year=trading_days_per_year)),
            "rho": float(rho(S, K, T, r, sigma, option_type, scale=rho_scale, sign=rho_sign)),
            "iv_valid": True,
            "greeks_valid": True,
            "row_status": "ok",
        }
    )
    return out


def bsm_iv_greeks_point_forward(
    price: float,
    F: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    trading_days_per_year: float = 252.0,
    vega_scale: float = 0.01,
    rho_scale: float = 0.01,
) -> dict:
    out = {
        "price_model": float("nan"),
        "pricing_error": float("nan"),
        "iv": float("nan"),
        "delta": float("nan"),
        "gamma": float("nan"),
        "vega": float("nan"),
        "theta": float("nan"),
        "rho": float("nan"),
        "iv_valid": False,
        "greeks_valid": False,
        "row_status": "invalid_input",
    }

    values = (price, F, K, T, r)
    if not all(math.isfinite(x) for x in values):
        return out
    if price < 0 or F <= 0 or K <= 0 or T <= 0:
        return out

    sigma = implied_vol_forward(price, F, K, T, r, option_type)
    if not math.isfinite(sigma) or sigma <= 0:
        out["row_status"] = "iv_nan"
        return out

    sqrt_T = math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma**2 * T) / (sigma * sqrt_T)
    df = math.exp(-r * T)
    price_model = bs_price_forward(F, K, T, r, sigma, option_type)
    delta_value = df * norm.cdf(d1) if option_type == "call" else df * (norm.cdf(d1) - 1.0)
    gamma_value = df * norm.pdf(d1) / (F * sigma * sqrt_T)
    vega_value = df * F * norm.pdf(d1) * sqrt_T * vega_scale
    theta_value = (
        bs_price_forward(F, K, max(T - 1.0 / trading_days_per_year, 1e-12), r, sigma, option_type)
        - price_model
    )
    rho_value = -T * price_model * rho_scale

    out.update(
        {
            "price_model": float(price_model),
            "pricing_error": float(price_model - price),
            "iv": float(sigma),
            "delta": float(delta_value),
            "gamma": float(gamma_value),
            "vega": float(vega_value),
            "theta": float(theta_value),
            "rho": float(rho_value),
            "iv_valid": True,
            "greeks_valid": True,
            "row_status": "ok",
        }
    )
    return out


def bsm_iv_greeks_df(
    df: pd.DataFrame,
    *,
    price_col: str = "price",
    S_col: str = "S",
    K_col: str = "K",
    T_col: str = "T",
    r_col: str = "r",
    option_type_col: str = "option_type",
    trading_days_per_year: float = 252.0,
    vega_scale: float = 0.01,
    rho_scale: float = 0.01,
    rho_sign: float = 1.0,
) -> pd.DataFrame:
    work = df.copy()

    def _calc(row: pd.Series) -> pd.Series:
        return pd.Series(
            bsm_iv_greeks_point(
                price=float(row[price_col]),
                S=float(row[S_col]),
                K=float(row[K_col]),
                T=float(row[T_col]),
                r=float(row[r_col]),
                option_type=str(row[option_type_col]),
                trading_days_per_year=trading_days_per_year,
                vega_scale=vega_scale,
                rho_scale=rho_scale,
                rho_sign=rho_sign,
            )
        )

    state = work.apply(_calc, axis=1)
    return pd.concat([work.reset_index(drop=True), state.reset_index(drop=True)], axis=1)


def numerical_greeks(
    pricer: Callable,
    params: dict,
    option_type: str = "call",
    h_S: float = 0.01,
    h_sigma: float = 0.001,
    h_T: float = 1 / 365,
) -> dict:
    S, K, T, r, sigma = params["S"], params["K"], params["T"], params["r"], params["sigma"]
    base_params = {**params, "option_type": option_type}
    price_0 = pricer(**base_params)

    p_up = pricer(**{**base_params, "S": S * (1 + h_S)})
    p_dn = pricer(**{**base_params, "S": S * (1 - h_S)})
    dlt = (p_up - p_dn) / (2 * S * h_S)
    gma = (p_up - 2 * price_0 + p_dn) / (S * h_S) ** 2

    p_vu = pricer(**{**base_params, "sigma": sigma + h_sigma})
    p_vd = pricer(**{**base_params, "sigma": max(sigma - h_sigma, 1e-6)})
    vga = (p_vu - p_vd) / (2 * h_sigma) / 100.0

    if T > h_T:
        p_t = pricer(**{**base_params, "T": T - h_T})
        tht = (p_t - price_0) / 365.0
    else:
        tht = 0.0

    return {
        "Delta": float(dlt),
        "Gamma": float(gma),
        "Vega": float(vga),
        "Theta": float(tht),
        "Price": float(price_0),
    }
