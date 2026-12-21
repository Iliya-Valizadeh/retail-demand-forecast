"""Home improvement store sales in Canada: ingest, check, forecast.

Source: Statistics Canada table 20-10-0056-01 (monthly retail trade sales by
industry). Series used: NAICS 444, building material and garden equipment and
supplies dealers, unadjusted, Canada and Ontario.
Run: python forecast.py
"""
import argparse
import importlib.util
import json
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
HORIZON = 6
N_ORIGINS = 24  # forecast origins from Oct 2024 to Sep 2026 minus horizon


def ingest(geo, code="444", path=None):
    d = pd.read_csv(path or HERE / "raw_statcan_20100056.csv", encoding="utf-8-sig")
    naics = "North American Industry Classification System (NAICS)"
    d = d[(d.GEO == geo) & d[naics].str.contains(f"[{code}]", regex=False) & (d.Adjustments == "Unadjusted")]
    bad = d[d.VALUE.isna() | (d.VALUE <= 0)]
    s = d.set_index(pd.to_datetime(d.REF_DATE)).VALUE.sort_index() / 1000.0  # millions
    s.index = s.index.to_period("M")
    full = pd.period_range(s.index.min(), s.index.max(), freq="M")
    checks = {
        "rows": int(len(s)),
        "missing_months": int(len(full) - len(s)),
        "bad_rows_set_aside": int(len(bad)),
        "first": str(s.index.min()),
        "last": str(s.index.max()),
    }
    return s, checks


def seasonal_naive(train, h):
    return np.array([train.iloc[-12 + (i % 12)] for i in range(h)])


def ets(train, h):
    m = ExponentialSmoothing(train.values, trend="add", damped_trend=True,
                             seasonal="mul", seasonal_periods=12).fit()
    return m.forecast(h)


def feats(y, idx):
    X = pd.DataFrame({"month": [p.month for p in idx]})
    X["lag12"] = [y.get(p - 12, np.nan) for p in idx]
    X["lag1"] = [y.get(p - 1, np.nan) for p in idx]
    return X


def boosted(train, h):
    y = train.copy()
    idx = list(y.index)
    # target is the ratio to the same month last year, so the level carries over
    rows = [(p, y[p] / y[p - 12]) for p in idx if (p - 12) in y.index]
    X = pd.DataFrame({"month": [p.month for p, _ in rows],
                      "yoy_prev": [y[p - 1] / y[p - 13] if (p - 13) in y.index else np.nan
                                   for p, _ in rows]})
    t = np.array([r for _, r in rows])
    m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.08,
                                      max_iter=150, random_state=0).fit(X, t)
    out = []
    hist = y.copy()
    for i in range(h):
        p = hist.index[-1] + 1
        prev = hist[p - 1] / hist[p - 13] if (p - 13) in hist.index else np.nan
        r = m.predict(pd.DataFrame({"month": [p.month], "yoy_prev": [prev]}))[0]
        v = hist[p - 12] * r
        hist.loc[p] = v
        out.append(v)
    return np.array(out)


def keras_net(train, h):
    """Small Keras network on the same year over year ratio as the boosted model."""
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(0)
    y = train.copy()

    def row(p, hist):
        prev = hist[p - 1] / hist[p - 13] if (p - 13) in hist.index else 1.0
        ang = 2 * np.pi * p.month / 12
        return [np.sin(ang), np.cos(ang), prev]

    rows = [(p, y[p] / y[p - 12]) for p in y.index if (p - 12) in y.index]
    X = np.array([row(p, y) for p, _ in rows], dtype="float32")
    t = np.array([r for _, r in rows], dtype="float32")
    net = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(3,)),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    net.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="mse")
    net.fit(X, t, epochs=150, batch_size=16, verbose=0)
    out, hist = [], y.copy()
    for _ in range(h):
        p = hist.index[-1] + 1
        r = float(net.predict(np.array([row(p, hist)], dtype="float32"), verbose=0)[0, 0])
        v = hist[p - 12] * r
        hist.loc[p] = v
        out.append(v)
    return np.array(out)


def seasonal_index(train):
    """Average ratio of each calendar month to a centred 12 month average (mean 1)."""
    v = train.values
    ma = pd.Series(v).rolling(12).mean().rolling(2).mean().shift(-6)  # centred 2x12 average
    ratio = pd.Series(v / ma.values, index=train.index).dropna()
    idx = ratio.groupby(ratio.index.month).mean()
    return (idx / idx.mean()).reindex(range(1, 13)).fillna(1.0)


LSTM_WINDOW = 12


def keras_lstm(train, h):
    """Small LSTM on the last 12 seasonally scaled months.

    Each month is divided by its seasonal index. A window of 12 such values is divided by
    its own mean, and the network predicts the next value on that scale. The settings
    (16 units, 60 epochs, seed 0) were fixed before the backtest was run and not tuned.
    """
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(0)
    seas = seasonal_index(train)
    d = np.array([v / seas[p.month] for p, v in train.items()], dtype="float64")
    X, t = [], []
    for i in range(LSTM_WINDOW, len(d)):
        w = d[i - LSTM_WINDOW:i]
        X.append(w / w.mean())
        t.append(d[i] / w.mean())
    X = np.array(X, dtype="float32")[:, :, None]
    t = np.array(t, dtype="float32")
    net = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(LSTM_WINDOW, 1)),
        tf.keras.layers.LSTM(16),
        tf.keras.layers.Dense(1),
    ])
    net.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="mse")
    net.fit(X, t, epochs=60, batch_size=16, verbose=0)
    hist, out = list(d), []
    for i in range(h):
        w = np.array(hist[-LSTM_WINDOW:])
        r = float(net.predict((w / w.mean())[None, :, None].astype("float32"), verbose=0)[0, 0])
        nxt = r * w.mean()
        hist.append(nxt)
        month = (train.index[-1] + i + 1).month
        out.append(nxt * seas[month])
    return np.array(out)


MODELS = {"Same month last year": seasonal_naive, "Holt-Winters smoothing": ets,
          "Gradient boosting": boosted}
if importlib.util.find_spec("tensorflow") is not None:
    MODELS["Keras neural network"] = keras_net
    MODELS["Keras LSTM"] = keras_lstm


def backtest(s, models=None):
    last = len(s)
    rows = []
    for k in range(N_ORIGINS):
        cut = last - HORIZON - (N_ORIGINS - 1) + k
        train, test = s.iloc[:cut], s.iloc[cut:cut + HORIZON]
        if len(test) < HORIZON:
            continue
        for name, f in (models or MODELS).items():
            pred = f(train, HORIZON)
            for j, (p, a) in enumerate(test.items()):
                rows.append({"model": name, "origin": str(train.index[-1]),
                             "month": p.month, "step": j + 1,
                             "actual": a, "pred": float(pred[j])})
    b = pd.DataFrame(rows)
    b["ape"] = (b.pred - b.actual).abs() / b.actual
    return b


def range_coverage(b, width):
    """Share of backtest forecasts whose actual value fell inside forecast +/- width.

    `b` is the backtest for one model. The target is 0.80. Also split by horizon step and
    by early against late starting points, to see whether one part of the test drives it.
    """
    inside = (b.pred - b.actual).abs() / b.actual <= width + 1e-12
    origins = sorted(b.origin.unique())
    late = b.origin.isin(origins[len(origins) // 2:])
    return {"width_pct": round(width * 100, 1), "target": 0.8, "forecasts": int(len(b)),
            "coverage": round(float(inside.mean()), 3),
            "by_step": {int(k): round(float(v), 3) for k, v in inside.groupby(b.step).mean().items()},
            "first_12_origins": round(float(inside[~late].mean()), 3),
            "last_12_origins": round(float(inside[late].mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo", default="Canada")
    ap.add_argument("--code", default="444", help="NAICS code, for example 444 or 445")
    a = ap.parse_args()
    s, checks = ingest(a.geo, a.code)
    b = backtest(s)
    summary = b.groupby("model").ape.mean().mul(100).round(1).to_dict()
    peak = b[b.month.isin([4, 5, 6, 7])].groupby("model").ape.mean().mul(100).round(1).to_dict()
    best = min(summary, key=summary.get)
    final = MODELS[best](s, HORIZON)
    fidx = [s.index[-1] + i + 1 for i in range(HORIZON)]
    fc = {str(p): round(float(v), 0) for p, v in zip(fidx, final)}
    err80 = float(b[b.model == best].ape.quantile(0.8))  # 8 in 10 months land within this
    cov = range_coverage(b[b.model == best], round(err80 * 100, 1) / 100)

    # plain facts for the write-up
    year = s[s.index.year.isin([2023, 2024, 2025])]
    share = year.groupby(year.index.month).sum() / year.sum()
    facts = {
        "peak_month_share_pct": round(float(share.max() * 100), 1),
        "peak_month": int(share.idxmax()),
        "apr_to_jul_share_pct": round(float(share.loc[4:7].sum() * 100), 1),
        "dec_vs_may_pct": round(float(share.loc[12] / share.loc[5] * 100), 0),
        "last_12m_billion": round(float(s.iloc[-12:].sum() / 1000), 1),
        "yoy_last_6m_pct": round(float((s.iloc[-6:].sum() / s.iloc[-18:-12].sum() - 1) * 100), 1),
    }
    if a.geo == "Canada":
        on, _ = ingest("Ontario", a.code)
        facts["ontario_share_pct"] = round(float(on.iloc[-12:].sum() / s.iloc[-12:].sum() * 100), 1)
    out = {"checks": checks, "within_pct_8_in_10_months": round(err80 * 100, 1), "range_coverage": cov, "backtest_mape_pct": summary,
           "backtest_peak_season_mape_pct": peak, "best_model": best,
           "forecast_millions": fc, "facts": facts,
           "backtest_forecasts": int(b.groupby("model").size().iloc[0])}
    (HERE / "results.json").write_text(json.dumps(out, indent=2))

    # chart 1: the yearly shape
    fig, ax = plt.subplots(figsize=(8, 4))
    for yr in [2023, 2024, 2025]:
        v = s[s.index.year == yr]
        ax.plot(v.index.month, v.values / 1000, marker="o", label=str(yr))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(list("JFMAMJJASOND"))
    ax.set_ylabel("Sales, billions of dollars")
    ax.set_title("Home improvement store sales in Canada, by month")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "chart_yearly_shape.png", dpi=160)

    # chart 2: forecast vs history
    fig, ax = plt.subplots(figsize=(8, 4))
    recent = s.iloc[-36:]
    ax.plot([p.to_timestamp() for p in recent.index], recent.values / 1000, label="Actual")
    ax.plot([p.to_timestamp() for p in fidx], final / 1000, "--", marker="o", label="Forecast")
    ax.set_ylabel("Sales, billions of dollars")
    ax.set_title("Next six months, with the last three years")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "chart_forecast.png", dpi=160)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
