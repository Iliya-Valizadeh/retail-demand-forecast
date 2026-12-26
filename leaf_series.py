"""Does the shared model still win when no sale is counted twice, and when big stores count more?

The 350 series overlap: Canada holds its provinces and total retail holds its store types. Here
only the smallest pieces are kept: one province, one store type that no other kept series is
part of. The model and its forecasts are the same as in global_model.py.

Two scores for each method:
  average miss  every series counts the same
  dollar miss   all missed dollars divided by all dollars sold, so big stores count more

Run: python leaf_series.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import global_model as gm

HERE = Path(__file__).parent
ARIMA = HERE / "gcp/out/arima_plus_backtest.csv"
OUT = HERE / "results_leaf_series.json"
CITIES = ("Montréal", "Toronto", "Vancouver", "Winnipeg", "Montreal")


def leaves(keys):
    """Keep provinces only, and store types that hold no other kept store type."""
    out = []
    for geo, code in keys:
        if geo == "Canada" or geo.startswith(CITIES) or "-" in code:
            continue
        inside = [c for g, c in keys if g == geo and c != code and c.startswith(code)]
        if not inside:
            out.append((geo, code))
    return sorted(out)


def scores(table):
    """Average miss and dollar miss of the model and of the simple rule, in percent."""
    miss, simple = (table.pred - table.actual).abs(), (table.baseline - table.actual).abs()
    return {
        "average_miss": 100 * float((miss / table.actual).mean()),
        "simple_average_miss": 100 * float((simple / table.actual).mean()),
        "dollar_miss": 100 * float(miss.sum() / table.actual.sum()),
        "simple_dollar_miss": 100 * float(simple.sum() / table.actual.sum()),
    }


def ranges(table, draws=2000, seed=0):
    """95% ranges of both gains, drawing whole series again, and starting points in blocks of 6."""
    rng = np.random.default_rng(seed)
    t = table.assign(key=table.geo + "|" + table.naics_code, miss=(table.pred - table.actual).abs(),
                     simple=(table.baseline - table.actual).abs())
    t = t.assign(rate_gain=(t.simple - t.miss) / t.actual, dollar_gain=t.simple - t.miss)
    grid = {c: t.pivot_table(index="key", columns="origin", values=c, aggfunc="sum").to_numpy()
            for c in ("rate_gain", "dollar_gain", "actual")}
    n, k = grid["actual"].shape
    steps = t.step.nunique()
    average, dollars = [], []
    for _ in range(draws):
        rows = rng.integers(0, n, n)
        cols = np.concatenate([(s + np.arange(6)) % k for s in rng.integers(0, k, k // 6)])
        pick = np.ix_(rows, cols)
        average.append(100 * grid["rate_gain"][pick].mean() / steps)
        dollars.append(100 * grid["dollar_gain"][pick].sum() / grid["actual"][pick].sum())
    return {"average_gain": [float(v) for v in np.percentile(average, [2.5, 97.5])],
            "dollar_gain": [float(v) for v in np.percentile(dollars, [2.5, 97.5])]}


def summary(table, keep):
    index = pd.MultiIndex.from_frame(table[["geo", "naics_code"]])
    table = table[index.isin(keep)]
    per = table.groupby(["geo", "naics_code"])[["ape", "baseline_ape"]].mean()
    s = scores(table)
    return s | {
        "average_gain": s["simple_average_miss"] - s["average_miss"],
        "dollar_gain": s["simple_dollar_miss"] - s["dollar_miss"],
        "ranges": ranges(table),
        "series": len(per),
        "series_ahead": int((per.ape < per.baseline_ape).sum()),
        "forecasts": len(table),
    }


def main():
    shared = gm.run_global_backtest(gm.load_panel_all())
    keep = leaves(list(dict.fromkeys(zip(shared.geo, shared.naics_code, strict=True))))
    arima = pd.read_csv(ARIMA, dtype={"naics_code": str}).rename(columns={"pred_millions": "pred"})
    arima = arima[["origin", "geo", "naics_code", "step", "pred"]].merge(
        shared[["origin", "geo", "naics_code", "step", "actual", "baseline", "baseline_ape"]],
        on=["origin", "geo", "naics_code", "step"])
    arima["ape"] = (arima.pred - arima.actual).abs() / arima.actual
    home = shared[shared.naics_code.str.startswith("444")]
    out = {
        "One shared model": summary(shared, keep),
        "BigQuery ML ARIMA_PLUS": summary(arima, keep),
        "provinces": sorted({g for g, _ in keep}),
        "store_types": sorted({c for _, c in keep}),
        "home_improvement_leaves": summary(home, [k for k in keep if k[1].startswith("444")]),
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
