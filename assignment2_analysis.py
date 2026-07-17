"""Reproduce Assignment 2 figures and numerical summaries."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from correlation_trends.correlation import (
    autocorr,
    cross_correlation,
    effective_dof,
    integral_timescale,
)
from correlation_trends.data_io import load_amoc, load_ts_gridded
from correlation_trends.geostrophy import interior_geostrophic_transport
from correlation_trends.seasonal import remove_seasonal_cycle, seasonal_climatology
from correlation_trends.trends import trend_with_significance


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIGURE_DIR = ROOT / "figures"
OUTPUT_DIR = ROOT / "outputs"

DAYS_PER_YEAR = 365.25


def finite_da(time: np.ndarray, values: np.ndarray, name: str) -> xr.DataArray:
    da = xr.DataArray(values, coords={"TIME": time}, dims="TIME", name=name)
    return da.where(np.isfinite(da), drop=False).interpolate_na("TIME")


def time_years(time: np.ndarray) -> np.ndarray:
    t = pd.to_datetime(time)
    return ((t - t[0]) / pd.Timedelta(days=DAYS_PER_YEAR)).to_numpy(dtype=float)


def describe_series(da: xr.DataArray) -> dict[str, float | str | int]:
    t = pd.to_datetime(da["TIME"].values)
    dt_days = float(np.median(np.diff(t.values)) / np.timedelta64(1, "D"))
    return {
        "start": str(t[0].date()),
        "end": str(t[-1].date()),
        "n": int(da.size),
        "dt_days": dt_days,
        "missing": int(np.isnan(da.values).sum()),
        "mean_sv": float(da.mean()),
        "std_sv": float(da.std()),
    }


def paired(a: xr.DataArray, b: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    a2, b2 = xr.align(a, b, join="inner")
    good = np.isfinite(a2.values) & np.isfinite(b2.values)
    return a2.isel(TIME=good), b2.isel(TIME=good)


def monthly_series(da: xr.DataArray) -> xr.DataArray:
    return da.resample(TIME="MS").mean().interpolate_na("TIME")


def save_part1(rapid_time: np.ndarray, trans_umo: np.ndarray) -> dict[str, float]:
    ts = load_ts_gridded(data_dir=str(DATA_DIR))
    geo = interior_geostrophic_transport(ts, z_max=1100.0)
    umo = finite_da(rapid_time, trans_umo, "Published TRANS_UMO")
    geo, umo = paired(geo, umo)

    x = geo.values
    y = umo.values
    r = float(np.corrcoef(x, y)[0, 1])
    slope, intercept = np.polyfit(x, y, 1)
    offset = float(np.mean(x - y))

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(umo.TIME, umo, color="#1f77b4", lw=1.1, label="Published TRANS_UMO")
    ax.plot(geo.TIME, geo, color="#b9312b", lw=0.9, alpha=0.9, label="This geostrophic estimate")
    ax.set_title("Upper mid-ocean geostrophic transport at RAPID 26N")
    ax.set_ylabel("Transport (Sv)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "assignment2_part1_transport_overlay.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 5.3))
    ax.scatter(x, y, s=10, alpha=0.25, color="#2b6f9f")
    xx = np.linspace(np.nanmin(x), np.nanmax(x), 100)
    ax.plot(xx, slope * xx + intercept, color="#b9312b", lw=2, label=f"fit: r={r:.2f}")
    ax.axline((0, 0), slope=1, color="0.45", lw=1, ls="--", label="1:1")
    ax.set_xlabel("This geostrophic estimate (Sv)")
    ax.set_ylabel("Published TRANS_UMO (Sv)")
    ax.set_title("Part 1 comparison")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "assignment2_part1_scatter.png", dpi=180)
    plt.close(fig)

    sensitivity = {}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(umo.TIME, umo, color="0.25", lw=1.2, label="TRANS_UMO")
    for zmax, color in [(700.0, "#6a9f58"), (1000.0, "#b58b2a"), (1100.0, "#b9312b")]:
        tr = interior_geostrophic_transport(ts, z_max=zmax)
        tr, umo_i = paired(tr, umo)
        sensitivity[str(int(zmax))] = {
            "mean_sv": float(tr.mean()),
            "corr_with_TRANS_UMO": float(np.corrcoef(tr.values, umo_i.values)[0, 1]),
        }
        ax.plot(tr.TIME, tr, lw=0.9, alpha=0.85, label=f"zmax={int(zmax)} m")
    ax.set_title("Depth sensitivity of the geostrophic estimate")
    ax.set_ylabel("Transport (Sv)")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "assignment2_part3_depth_sensitivity.png", dpi=180)
    plt.close(fig)

    return {
        "part1_correlation": r,
        "part1_regression_slope": float(slope),
        "part1_regression_intercept_sv": float(intercept),
        "part1_mean_offset_this_minus_published_sv": offset,
        "part1_std_this_sv": float(np.std(x)),
        "part1_std_published_sv": float(np.std(y)),
        "depth_sensitivity": sensitivity,
    }


def plot_single_series(name: str, da: xr.DataArray) -> dict[str, float]:
    monthly = monthly_series(da)
    des = remove_seasonal_cycle(monthly)
    t = time_years(monthly.TIME.values)
    dt_years = float(np.median(np.diff(t)))
    trend = trend_with_significance(t, des.values, dt=dt_years)

    fit = trend.slope * t + trend.intercept
    ac = autocorr((des - des.mean()).values)
    lags_years = np.arange(ac.size) * dt_years
    tstar = integral_timescale((des - des.mean()).values, dt=dt_years)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    clim = seasonal_climatology(monthly)
    ax.plot(np.arange(1, 13), clim, marker="o", color="#1f77b4")
    ax.set_title(f"{name}: monthly climatology")
    ax.set_xlabel("Month")
    ax.set_ylabel("Transport (Sv)")
    ax.grid(True, alpha=0.25)

    ax = axes[0, 1]
    ax.plot(monthly.TIME, monthly, color="0.75", lw=0.8, label="Raw monthly")
    ax.plot(des.TIME, des, color="#1f77b4", lw=1.6, label="Deseasonalised")
    ax.set_title(f"{name}: seasonal cycle removed")
    ax.set_ylabel("Transport (Sv)")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(lags_years[: min(120, len(lags_years))], ac[: min(120, len(ac))], color="#1f77b4")
    ax.axvline(tstar, color="#b9312b", ls="--", label=f"T*={tstar:.2f} yr")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_title(f"{name}: autocorrelation")
    ax.set_xlabel("Lag (years)")
    ax.set_ylabel("Autocorrelation")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(des.TIME, des, color="#1f77b4", lw=1.1, label="Deseasonalised")
    ax.plot(des.TIME, fit, color="#b9312b", lw=2, label="Trend")
    ax.set_title(f"{name}: trend ({trend.slope:.3f} Sv/yr, p={trend.p_eff:.3f})")
    ax.set_ylabel("Transport (Sv)")
    ax.grid(True, alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"assignment2_part2a_{name.lower()}_season_trend.png", dpi=180)
    plt.close(fig)

    return {
        "slope_sv_per_year": float(trend.slope),
        "se_eff": float(trend.se_eff),
        "sigma_from_zero": float(trend.t_eff),
        "p_eff": float(trend.p_eff),
        "n_eff": float(trend.n_eff),
        "decorrelation_years": float(tstar),
    }


def save_cross_correlation(moc: xr.DataArray, umo: xr.DataArray) -> dict[str, float]:
    a = monthly_series(moc)
    b = monthly_series(umo)
    a, b = paired(a, b)
    ad = remove_seasonal_cycle(a)
    bd = remove_seasonal_cycle(b)
    dt_months = 1.0

    lags_raw, r_raw = cross_correlation(a.values, b.values)
    lags_des, r_des = cross_correlation(ad.values, bd.values)
    peak = int(np.argmax(np.abs(r_des)))
    peak_lag = int(lags_des[peak])
    peak_r = float(r_des[peak])

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(lags_raw * dt_months, r_raw, color="0.65", lw=1.0, label="Raw")
    ax.plot(lags_des * dt_months, r_des, color="#1f77b4", lw=1.4, label="Deseasonalised")
    ax.axvline(peak_lag, color="#b9312b", ls="--", label=f"Peak lag = {peak_lag} months")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xlim(-72, 72)
    ax.set_title("Cross-correlation: MOC vs TRANS_UMO")
    ax.set_xlabel("Lag of TRANS_UMO relative to MOC (months)")
    ax.set_ylabel("Correlation")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "assignment2_part2b_cross_correlation.png", dpi=180)
    plt.close(fig)

    if peak_lag < 0:
        x = ad.values[:peak_lag]
        y = bd.values[-peak_lag:]
    elif peak_lag > 0:
        x = ad.values[peak_lag:]
        y = bd.values[:-peak_lag]
    else:
        x = ad.values
        y = bd.values
    slope, intercept = np.polyfit(x, y, 1)

    fig, ax = plt.subplots(figsize=(5.8, 5.3))
    ax.scatter(x, y, s=18, alpha=0.45, color="#2b6f9f")
    xx = np.linspace(np.nanmin(x), np.nanmax(x), 100)
    ax.plot(xx, slope * xx + intercept, color="#b9312b", lw=2)
    ax.set_title(f"Peak-lag scatter (lag {peak_lag} months, r={peak_r:.2f})")
    ax.set_xlabel("MOC deseasonalised (Sv)")
    ax.set_ylabel("TRANS_UMO deseasonalised (Sv)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "assignment2_part2b_peak_lag_scatter.png", dpi=180)
    plt.close(fig)

    edof = effective_dof(ad.values, dt=1.0)
    return {
        "peak_lag_months": peak_lag,
        "peak_r": peak_r,
        "peak_r2": peak_r**2,
        "approx_effective_samples_moc": float(edof),
    }


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    time, dt_days, series = load_amoc(data_dir=str(DATA_DIR))
    moc = finite_da(time, series["MOC"], "MOC")
    umo = finite_da(time, series["TRANS_UMO"], "TRANS_UMO")

    summary: dict[str, object] = {
        "MOC": describe_series(moc),
        "TRANS_UMO": describe_series(umo),
        "sampling_days": dt_days,
    }
    try:
        summary.update(save_part1(time, series["TRANS_UMO"]))
    except Exception as exc:
        summary["part1_error"] = str(exc)
        print(f"Part 1 geostrophy skipped: {exc}")
    summary["MOC_trend"] = plot_single_series("MOC", moc)
    summary["TRANS_UMO_trend"] = plot_single_series("TRANS_UMO", umo)
    summary["cross_correlation"] = save_cross_correlation(moc, umo)

    with (OUTPUT_DIR / "assignment2_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
