"""Global gradient boosting model across all Statistics Canada retail series.

Trains one HistGradientBoostingRegressor (L1 loss, depth 3) on all store types and places
in Statistics Canada table 20-10-0056-01, predicting the log ratio to the same month last
year for horizons h = 1..6 directly. Excludes COVID shock target months (2020-03 to
2021-06) during training, a choice made on pre-backtest origins (2022-12 to 2023-11).

Also provides circular block bootstrap 95% intervals, Diebold-Mariano HAC paired tests,
and validation-only ensemble selection on the first 12 origins.

Run: python global_model.py
"""
import argparse
import calendar
import datetime
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

import forecast as fc

HERE = Path(__file__).parent
RAW_CSV = HERE / "raw_statcan_20100056.csv"
NAICS_COL = "North American Industry Classification System (NAICS)"
HORIZON = fc.HORIZON
N_ORIGINS = fc.N_ORIGINS
COVID_START = pd.Period("2020-03", "M")
COVID_END = pd.Period("2021-06", "M")

MODEL_PARAMS = {
    "loss": "absolute_error",
    "max_depth": 3,
    "learning_rate": 0.05,
    "max_iter": 150,
    "min_samples_leaf": 100,
    "l2_regularization": 1.0,
    "max_bins": 128,
    "random_state": 0,
}


def easter_date(year):
    """Anonymous Gregorian algorithm for Easter Sunday."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return datetime.date(year, month, day)


def month_calendar_counts(period):
    """Deterministic calendar counts for one month: days, Fri+Sat, Sun, Easter flag."""
    y, m = period.year, period.month
    ndays = calendar.monthrange(y, m)[1]
    cnt = [0] * 7
    for day in range(1, ndays + 1):
        cnt[datetime.date(y, m, day).weekday()] += 1
    e = easter_date(y)
    return (float(ndays), float(cnt[4] + cnt[5]), float(cnt[6]), float(e.month == m))


def load_panel_all(path=RAW_CSV):
    """Load all unadjusted total retail sales series into a wide (period x series) matrix."""
    cols = ["REF_DATE", "GEO", NAICS_COL, "Sales", "Adjustments", "VALUE"]
    raw = pd.read_csv(path, encoding="utf-8-sig", usecols=cols)
    d = raw[(raw.Adjustments == "Unadjusted") & (raw.Sales == "Total retail sales")
            & (raw.VALUE > 0)].copy()
    del raw
    gc.collect()
    d["naics_code"] = d[NAICS_COL].str.extract(r"\[([0-9A-Z-]+)\]$")
    d["period"] = pd.PeriodIndex(pd.to_datetime(d["REF_DATE"]), freq="M")
    d["sales"] = d["VALUE"] / 1000.0

    store_map = (d.drop_duplicates("naics_code")
                  .set_index("naics_code")[NAICS_COL].to_dict())
    piv = d.pivot(index="period", columns=["GEO", "naics_code"], values="sales").sort_index()
    del d
    gc.collect()

    periods = piv.index
    full_span = pd.period_range(periods[0], periods[-1], freq="M")
    if len(full_span) != len(periods):
        piv = piv.reindex(full_span)
        periods = piv.index

    y_arr = piv.to_numpy(dtype=np.float64)
    log_y = np.log(y_arr)
    series_cols = list(piv.columns)
    full_mask = np.isfinite(y_arr).all(axis=0)
    full_series = [series_cols[i] for i in np.where(full_mask)[0]]

    # Causal YoY features (each row t uses only observations <= t)
    yoy = np.full_like(log_y, np.nan)
    yoy[12:] = log_y[12:] - log_y[:-12]
    ydf = pd.DataFrame(yoy)
    yoy_m3 = ydf.rolling(3, min_periods=2).mean().to_numpy()
    yoy_m6 = ydf.rolling(6, min_periods=3).mean().to_numpy()
    yoy_m12 = ydf.rolling(12, min_periods=6).mean().to_numpy()
    yoy_sd12 = ydf.rolling(12, min_periods=6).std().to_numpy()
    log_scale = pd.DataFrame(log_y).rolling(24, min_periods=6).mean().to_numpy()

    can_tot = series_cols.index(("Canada", "44-45"))
    code_to_can = {c: series_cols.index(("Canada", c))
                   for _, c in series_cols if ("Canada", c) in series_cols}
    sc_idx = np.array([code_to_can.get(c, can_tot) for _, c in series_cols])
    geo_to_tot = {g: series_cols.index((g, "44-45"))
                  for g, _ in series_cols if (g, "44-45") in series_cols}
    sg_idx = np.array([geo_to_tot.get(g, can_tot) for g, _ in series_cols])

    all_p = pd.period_range(periods[0], periods[-1] + 12, freq="M")
    cm = {p: month_calendar_counts(p) for p in all_p}
    cal_diff = {
        p: tuple(a - b for a, b in zip(cm[p], cm[p - 12])) if (p - 12) in cm else (0.0,) * 4
        for p in all_p
    }

    return {
        "periods": periods,
        "cols": series_cols,
        "y_arr": y_arr,
        "log_y": log_y,
        "yoy": yoy,
        "yoy_m3": yoy_m3,
        "yoy_m6": yoy_m6,
        "yoy_m12": yoy_m12,
        "yoy_sd12": yoy_sd12,
        "log_scale": log_scale,
        "can_tot": can_tot,
        "sc_idx": sc_idx,
        "sg_idx": sg_idx,
        "cal_diff": cal_diff,
        "store_map": store_map,
        "full_mask": full_mask,
        "full_series": full_series,
    }


def _feature_block(panel, t, h, iv):
    """Build 24 strictly causal features for origin index t, horizon h, series indices iv."""
    n = len(iv)
    bt = t + h - 12
    log_y = panel["log_y"]
    base_yoy = log_y[bt, iv] - log_y[bt - 12, iv] if bt >= 12 else np.full(n, np.nan)
    base_anom = log_y[bt, iv] - 0.5 * (log_y[bt - 1, iv] + log_y[bt + 1, iv])
    m3 = panel["yoy_m3"][t, iv]
    m6 = panel["yoy_m6"][t, iv]
    m12 = panel["yoy_m12"][t, iv]
    p_tgt = panel["periods"][t] + h
    cd = panel["cal_diff"][p_tgt]
    can_tot = panel["can_tot"]
    sc_idx = panel["sc_idx"]
    sg_idx = panel["sg_idx"]

    feats = [
        panel["yoy"][t, iv],
        panel["yoy"][t - 1, iv],
        panel["yoy"][t - 2, iv],
        m3,
        m6,
        m12,
        m3 - m6,
        m3 - m12,
        panel["yoy_sd12"][t, iv],
        base_yoy,
        base_anom,
        panel["log_scale"][t, iv],
        np.full(n, h, dtype=np.float64),
        np.full(n, p_tgt.month, dtype=np.float64),
        np.full(n, panel["yoy_m3"][t, can_tot], dtype=np.float64),
        np.full(n, panel["yoy_m6"][t, can_tot], dtype=np.float64),
        panel["yoy_m3"][t, sc_idx[iv]],
        panel["yoy_m6"][t, sc_idx[iv]],
        panel["yoy_m3"][t, sg_idx[iv]],
        panel["yoy_m6"][t, sg_idx[iv]],
        np.full(n, cd[0], dtype=np.float64),
        np.full(n, cd[1], dtype=np.float64),
        np.full(n, cd[2], dtype=np.float64),
        np.full(n, cd[3], dtype=np.float64),
    ]
    return np.column_stack(feats).astype(np.float32)


def build_training_data(panel, cut_idx, horizon=HORIZON, exclude_covid=True):
    """Build training (X, y) strictly from target months <= cut_idx (zero leakage)."""
    log_y = panel["log_y"]
    yoy = panel["yoy"]
    periods = panel["periods"]
    Xs, ys = [], []
    for t in range(24, cut_idx):
        for h in range(1, horizon + 1):
            tgt = t + h
            if tgt > cut_idx:
                continue
            p_tgt = periods[tgt]
            if exclude_covid and (COVID_START <= p_tgt <= COVID_END):
                continue
            bt = tgt - 12
            target = log_y[tgt] - log_y[bt]
            valid = np.isfinite(target) & np.isfinite(yoy[t]) & np.isfinite(log_y[bt])
            if not valid.any():
                continue
            iv = np.where(valid)[0]
            Xs.append(_feature_block(panel, t, h, iv))
            ys.append(target[iv].astype(np.float32))
    return np.vstack(Xs), np.concatenate(ys)


def fit_origin_model(panel, cut_idx, horizon=HORIZON):
    """Fit the global model using only months <= cut_idx."""
    X_tr, y_tr = build_training_data(panel, cut_idx, horizon=horizon)
    model = HistGradientBoostingRegressor(**MODEL_PARAMS)
    model.fit(X_tr, y_tr)
    del X_tr, y_tr
    gc.collect()
    return model


def predict_from_origin(panel, model, cut_idx, series_indices=None, horizon=HORIZON):
    """Predict sales (millions) for steps h=1..horizon from origin index cut_idx.

    Returns dict mapping (series_idx, step) -> (pred_millions, baseline_millions).
    """
    y_arr = panel["y_arr"]
    yoy = panel["yoy"]
    if series_indices is None:
        series_indices = np.arange(len(panel["cols"]))
    else:
        series_indices = np.asarray(series_indices, dtype=int)

    out = {}
    for h in range(1, horizon + 1):
        bt = cut_idx + h - 12
        valid = np.isfinite(yoy[cut_idx, series_indices]) & np.isfinite(y_arr[bt, series_indices])
        iv = series_indices[valid]
        if not len(iv):
            continue
        X_te = _feature_block(panel, cut_idx, h, iv)
        pred_lr = model.predict(X_te)
        base = y_arr[bt, iv]
        pred = base * np.exp(pred_lr)
        for j, si in enumerate(iv):
            out[(int(si), h)] = (float(pred[j]), float(base[j]))
    return out


def backtest_origins(panel, n_origins=N_ORIGINS, horizon=HORIZON):
    """Return the exact 24 origin indices matching forecast.py."""
    last = len(panel["periods"])
    # forecast.py: cut = last - HORIZON - (N_ORIGINS - 1) + k; origin is index[cut - 1]
    return [last - horizon - (n_origins - 1) + k - 1 for k in range(n_origins)]


def run_global_backtest(panel, origin_indices=None, horizon=HORIZON):
    """Run rolling backtest for the global model across all full-history series.

    Returns a DataFrame with columns:
    origin, geo, naics_code, month, step, actual, pred, baseline, ape, baseline_ape.
    """
    if origin_indices is None:
        origin_indices = backtest_origins(panel, horizon=horizon)
    full_idx = np.where(panel["full_mask"])[0]
    periods = panel["periods"]
    cols = panel["cols"]
    y_arr = panel["y_arr"]

    rows = []
    for cut_idx in origin_indices:
        model = fit_origin_model(panel, cut_idx, horizon=horizon)
        preds = predict_from_origin(panel, model, cut_idx, series_indices=full_idx, horizon=horizon)
        orig_str = str(periods[cut_idx])
        for h in range(1, horizon + 1):
            tgt_idx = cut_idx + h
            tgt_str = str(periods[tgt_idx])
            for si in full_idx:
                key = (int(si), h)
                if key not in preds:
                    continue
                pred_v, base_v = preds[key]
                act_v = float(y_arr[tgt_idx, si])
                geo, code = cols[si]
                rows.append({
                    "origin": orig_str,
                    "geo": geo,
                    "naics_code": code,
                    "month": tgt_str,
                    "step": h,
                    "actual": act_v,
                    "pred": pred_v,
                    "baseline": base_v,
                    "ape": abs(pred_v - act_v) / act_v,
                    "baseline_ape": abs(base_v - act_v) / act_v,
                })
        del model
        gc.collect()
    return pd.DataFrame(rows)


def forecast_next_all(panel, horizon=HORIZON):
    """Fit on all available history and predict the next `horizon` months for all full-history series."""
    last_idx = len(panel["periods"]) - 1
    full_idx = np.where(panel["full_mask"])[0]
    model = fit_origin_model(panel, last_idx, horizon=horizon)
    preds = predict_from_origin(panel, model, last_idx, series_indices=full_idx, horizon=horizon)
    last_period = panel["periods"][last_idx]
    cols = panel["cols"]
    store_map = panel["store_map"]

    rows = []
    for si in full_idx:
        geo, code = cols[si]
        for h in range(1, horizon + 1):
            pred_v, base_v = preds[(int(si), h)]
            rows.append({
                "data_through": str(last_period),
                "geo": geo,
                "naics_code": code,
                "store_type": store_map[code],
                "month": str(last_period + h),
                "step": h,
                "forecast_millions": pred_v,
                "baseline_forecast_millions": base_v,
            })
    return pd.DataFrame(rows)


def block_bootstrap_ci(values, block_len=6, n_boot=10000, seed=0):
    """Circular block bootstrap 95% interval for an ordered series of origin scores.

    Blocks wrap around the end, so every origin is equally likely to be drawn. Without the
    wrap, the first and last origins are drawn less often and the interval drifts off the mean.
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    L = max(1, min(int(block_len), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(L)
    idx = ((starts[:, :, None] + offsets[None, None, :]) % n).reshape(n_boot, n_blocks * L)[:, :n]
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def diebold_mariano_hac(diff_series, max_lag=5):
    """Two-sided Diebold-Mariano paired test with Newey-West (Bartlett) HAC variance."""
    d = np.asarray(diff_series, dtype=float)
    n = len(d)
    mean_d = float(d.mean())
    dc = d - mean_d
    L = min(int(max_lag), max(0, n - 2))
    gamma0 = float(np.dot(dc, dc) / n)
    lrv = gamma0
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gamma_k = float(np.dot(dc[lag:], dc[:-lag]) / n)
        lrv += 2.0 * w * gamma_k
    # Guard against tiny/negative finite-sample HAC estimate by falling back to gamma0
    lrv = max(lrv, gamma0 * 1e-6, 1e-18)
    se = float(np.sqrt(lrv / n))
    t_stat = mean_d / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(1, n - 1)))
    return float(t_stat), p_val


def paired_summary(model_origin_apes, naive_origin_apes, block_len=6, max_lag=5, seed=0):
    """Summarize average miss with 95% block-bootstrap CI and paired comparison vs baseline."""
    m = np.asarray(model_origin_apes, dtype=float) * 100.0
    b = np.asarray(naive_origin_apes, dtype=float) * 100.0
    d = m - b
    mean_m = float(m.mean())
    ci_lo, ci_hi = block_bootstrap_ci(m, block_len=block_len, seed=seed)
    diff_mean = float(d.mean())
    d_lo, d_hi = block_bootstrap_ci(d, block_len=block_len, seed=seed + 1)
    t_stat, p_val = diebold_mariano_hac(d, max_lag=max_lag)
    return {
        "mape_pct": round(mean_m, 2),
        "ci95_pct": [round(ci_lo, 2), round(ci_hi, 2)],
        "diff_vs_naive_pp": round(diff_mean, 2),
        "diff_ci95_pp": [round(d_lo, 2), round(d_hi, 2)],
        "dm_t_stat": round(t_stat, 2),
        "dm_p_value": round(p_val, 4),
        "origins_beating_naive": int((d < 0).sum()),
        "n_origins": int(len(m)),
    }


def choose_ensemble_weights(val_preds_dict, val_actual, step=0.05):
    """Choose convex ensemble weights on a grid, minimizing MAPE strictly on validation data."""
    names = list(val_preds_dict.keys())
    mat = np.vstack([np.asarray(val_preds_dict[k], dtype=float) for k in names])
    act = np.asarray(val_actual, dtype=float)
    n_models = len(names)
    units = int(round(1.0 / step))

    best_mape = float("inf")
    best_w = None

    def search(idx, rem, cur):
        nonlocal best_mape, best_w
        if idx == n_models - 1:
            w = np.array(cur + [rem], dtype=float) / units
            pred = w @ mat
            mape = float(np.mean(np.abs(pred - act) / act))
            if mape < best_mape - 1e-12:
                best_mape = mape
                best_w = w
            return
        for u in range(rem + 1):
            search(idx + 1, rem - u, cur + [u])

    search(0, units, [])
    return {name: round(float(w), 4) for name, w in zip(names, best_w)}, round(best_mape * 100.0, 2)


def _baseline_can444_backtest(panel):
    """Run Same month last year and Holt-Winters on Canada 444 across the 24 origins."""
    s, _ = fc.ingest("Canada", "444")
    fast = {"Same month last year": fc.seasonal_naive, "Holt-Winters smoothing": fc.ets}
    return fc.backtest(s, fast)


def evaluate_all(arima_csv=HERE / "gcp/out/arima_plus_backtest.csv", write_path=HERE / "results_global.json"):
    """Run the single final evaluation on Canada 444 and all 350 full-history series.

    Ensemble weights are selected strictly on the first 12 origins (2024-05 to 2025-04).
    The held-out last 12 origins (2025-05 to 2026-04) are scored once at the end.
    """
    panel = load_panel_all()
    gb_df = run_global_backtest(panel)
    arima_df = pd.read_csv(arima_csv, dtype={"naics_code": str})
    base_df = _baseline_can444_backtest(panel)

    # Align Canada 444 across all 24 origins x 6 steps = 144 forecasts
    can_gb = (gb_df[(gb_df.geo == "Canada") & (gb_df.naics_code == "444")]
              .sort_values(["origin", "step"]).reset_index(drop=True))
    can_ar = (arima_df[(arima_df.geo == "Canada") & (arima_df.naics_code == "444")]
              .sort_values(["origin", "step"]).reset_index(drop=True))
    can_nv = (base_df[base_df.model == "Same month last year"]
              .sort_values(["origin", "step"]).reset_index(drop=True))
    can_hw = (base_df[base_df.model == "Holt-Winters smoothing"]
              .sort_values(["origin", "step"]).reset_index(drop=True))

    assert len(can_gb) == 144 and len(can_ar) == 144 and len(can_nv) == 144 and len(can_hw) == 144
    assert list(can_gb.origin) == list(can_nv.origin) == list(can_ar.origin)
    assert list(can_gb.step) == list(can_nv.step) == list(can_ar.step)

    origins = sorted(can_gb.origin.unique())
    first12 = set(origins[:12])
    last12 = set(origins[12:])

    frame = pd.DataFrame({
        "origin": can_gb.origin,
        "month": can_gb.month,
        "cal_month": pd.PeriodIndex(can_gb.month, freq="M").month,
        "step": can_gb.step,
        "actual": can_gb.actual,
        "Same month last year": can_nv.pred,
        "Holt-Winters smoothing": can_hw.pred,
        "Global gradient boosting": can_gb.pred,
        "BigQuery ML ARIMA_PLUS": can_ar.pred_millions,
    })

    # Step 1: Choose ensemble weights ONLY on the first 12 origins (72 forecasts)
    val_mask = frame.origin.isin(first12)
    cand_names = [
        "Same month last year",
        "Holt-Winters smoothing",
        "Global gradient boosting",
        "BigQuery ML ARIMA_PLUS",
    ]
    val_preds = {k: frame.loc[val_mask, k].to_numpy() for k in cand_names}
    weights, val_ens_mape = choose_ensemble_weights(val_preds, frame.loc[val_mask, "actual"].to_numpy())

    # Apply frozen ensemble weights across all 24 origins
    ens_pred = sum(weights[k] * frame[k].to_numpy() for k in cand_names)
    frame["Validation-chosen ensemble"] = ens_pred

    all_models = cand_names + ["Validation-chosen ensemble"]

    def summarize_split(sub_df, block_len=6, max_lag=5):
        out = {}
        naive_orig = (sub_df.assign(ape=(sub_df["Same month last year"] - sub_df.actual).abs() / sub_df.actual)
                      .groupby("origin").ape.mean().sort_index())
        for name in all_models:
            apes = (sub_df[name] - sub_df.actual).abs() / sub_df.actual
            orig_apes = apes.groupby(sub_df.origin).mean().sort_index()
            peak_mape = float(apes[sub_df.cal_month.isin([4, 5, 6, 7])].mean() * 100.0)
            info = paired_summary(orig_apes.to_numpy(), naive_orig.to_numpy(),
                                  block_len=block_len, max_lag=max_lag)
            info["peak_season_mape_pct"] = round(peak_mape, 2)
            out[name] = info
        return out

    # Step 2: Score splits (held-out last 12 origins scored ONCE here)
    full_24 = summarize_split(frame, block_len=6, max_lag=5)
    first_12 = summarize_split(frame[val_mask], block_len=6, max_lag=5)
    last_12 = summarize_split(frame[frame.origin.isin(last12)], block_len=6, max_lag=5)

    # All-series summary across all 350 full-history series (50,400 forecasts each)
    def all_series_stats(df, ape_col="ape", base_col="baseline_ape"):
        per_s = df.groupby(["geo", "naics_code"])[[ape_col, base_col]].mean()
        diff_s = (per_s[ape_col] - per_s[base_col]) * 100.0
        wins = int((per_s[ape_col] < per_s[base_col]).sum())
        n_s = int(len(per_s))
        # Series-level bootstrap CI (series are distinct geographies/industries)
        rng = np.random.default_rng(0)
        arr_m = per_s[ape_col].to_numpy() * 100.0
        arr_d = diff_s.to_numpy()
        idx = rng.integers(0, n_s, size=(10000, n_s))
        m_lo, m_hi = np.percentile(arr_m[idx].mean(axis=1), [2.5, 97.5])
        d_lo, d_hi = np.percentile(arr_d[idx].mean(axis=1), [2.5, 97.5])
        # Also origin-level block bootstrap across the 24 origins (mean over 350 series per origin)
        orig_m = df.groupby("origin")[ape_col].mean().sort_index().to_numpy()
        orig_b = df.groupby("origin")[base_col].mean().sort_index().to_numpy()
        orig_pair = paired_summary(orig_m, orig_b, block_len=6, max_lag=5)
        return {
            "series_count": n_s,
            "forecasts_total": int(len(df)),
            "mean_mape_pct": round(float(arr_m.mean()), 2),
            "baseline_mean_mape_pct": round(float(per_s[base_col].mean() * 100.0), 2),
            "median_mape_pct": round(float(np.median(arr_m)), 2),
            "baseline_median_mape_pct": round(float(np.median(per_s[base_col] * 100.0)), 2),
            "series_beating_naive": wins,
            "share_series_beating_naive_pct": round(wins / n_s * 100.0, 1),
            "series_ci95_pct": [round(float(m_lo), 2), round(float(m_hi), 2)],
            "series_diff_ci95_pp": [round(float(d_lo), 2), round(float(d_hi), 2)],
            "origin_level": orig_pair,
        }

    # Per-series 80th percentile APE for the global model (used for series-specific ranges)
    gb_widths = (gb_df.groupby(["geo", "naics_code"]).ape.quantile(0.8)
                 .mul(100.0).round(1).to_dict())
    widths_out = {f"{g}|{c}": float(w) for (g, c), w in gb_widths.items()}
    out_dir = HERE / "gcp/out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "global_series_widths.json").write_text(
        json.dumps(widths_out, indent=2) + "\n", encoding="utf-8"
    )
    # Also save Canada 444 per-origin predictions for full reproducibility
    frame.to_csv(out_dir / "canada_444_backtest_compare.csv", index=False)

    # Save per-series 80th percentile APE into a committed JSON so refresh.py can use it offline
    (HERE / "series_range_widths.json").write_text(
        json.dumps(widths_out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Range coverage of Global gradient boosting on Canada 444 (80th pct width)
    gb_can_err80 = float(can_gb.ape.quantile(0.8))
    gb_can_cov = fc.range_coverage(can_gb[["origin", "step", "actual", "pred"]], round(gb_can_err80 * 100, 1) / 100)

    results = {
        "backtest_origins_all": [origins[0], origins[-1]],
        "validation_origins_first_12": [origins[0], origins[11]],
        "test_origins_last_12": [origins[12], origins[-1]],
        "test_set_evaluations": 1,
        "global_model_params": MODEL_PARAMS,
        "global_model_excludes_covid_targets": [str(COVID_START), str(COVID_END)],
        "ensemble_weights_chosen_on_first_12": weights,
        "ensemble_validation_mape_pct": val_ens_mape,
        "canada_444_full_24_origins": full_24,
        "canada_444_first_12_origins": first_12,
        "canada_444_last_12_origins_held_out": last_12,
        "canada_444_global_range_coverage": gb_can_cov,
        "all_series_full_24_origins": {
            "Global gradient boosting": all_series_stats(gb_df, "ape", "baseline_ape"),
            "BigQuery ML ARIMA_PLUS": all_series_stats(arima_df, "ape", "baseline_ape"),
        },
        "all_series_last_12_origins": {
            "Global gradient boosting": all_series_stats(
                gb_df[gb_df.origin.isin(last12)], "ape", "baseline_ape"),
            "BigQuery ML ARIMA_PLUS": all_series_stats(
                arima_df[arima_df.origin.isin(last12)], "ape", "baseline_ape"),
        },
    }
    Path(write_path).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arima-csv", default=str(HERE / "gcp/out/arima_plus_backtest.csv"))
    ap.add_argument("--out", default=str(HERE / "results_global.json"))
    a = ap.parse_args()
    res = evaluate_all(Path(a.arima_csv), Path(a.out))
    print(json.dumps(res, indent=2))
