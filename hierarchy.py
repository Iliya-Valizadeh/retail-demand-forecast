"""Forecast each province and make the pieces add up to Canada.

Bottom series: eight provinces with complete data plus "Rest of Canada", which is Canada
minus those eight. It holds Newfoundland and Labrador, Saskatchewan and the territories,
where Statistics Canada hides some months. Canada is the sum of the nine.

Three ways to get a Canada forecast and a forecast for each part:
  base       forecast every series on its own (the parts will not add up)
  bottom-up  forecast the nine parts and add them up
  optimal    least squares combination of all ten base forecasts (Hyndman et al., 2011),
             which projects them onto forecasts that add up.
Run: python hierarchy.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import forecast as fc

HERE = Path(__file__).parent
PROVINCES = ["Prince Edward Island", "Nova Scotia", "New Brunswick", "Quebec", "Ontario",
             "Manitoba", "Alberta", "British Columbia"]
BOTTOM = PROVINCES + ["Rest of Canada"]
ALL = ["Canada"] + BOTTOM
BASE_METHODS = {"Holt-Winters smoothing": fc.ets, "Gradient boosting": fc.boosted,
                "Same month last year": fc.seasonal_naive}


def summing_matrix(n_bottom=len(BOTTOM)):
    """Rows: Canada, then each bottom series. Canada is the sum of all bottom series."""
    return np.vstack([np.ones(n_bottom), np.eye(n_bottom)])


def bottom_up(base, S):
    """base has shape (series, horizon) in the order of ALL. Keep the bottom rows and add up."""
    return S @ base[1:]


def optimal(base, S):
    """Least squares reconciliation: S (S'S)^-1 S' applied to the base forecasts."""
    return S @ np.linalg.solve(S.T @ S, S.T @ base)


def load_panel():
    """Return a DataFrame of monthly sales (millions), one column per series in ALL."""
    cols = {g: fc.ingest(g)[0] for g in ["Canada", *PROVINCES]}
    p = pd.DataFrame(cols)
    p["Rest of Canada"] = p["Canada"] - p[PROVINCES].sum(axis=1)
    return p[ALL]


def run_backtest(panel):
    S = summing_matrix()
    n, last = len(panel), len(panel)
    rows = []
    for k in range(fc.N_ORIGINS):
        cut = last - fc.HORIZON - (fc.N_ORIGINS - 1) + k
        train, test = panel.iloc[:cut], panel.iloc[cut:cut + fc.HORIZON]
        for mname, f in BASE_METHODS.items():
            base = np.vstack([np.asarray(f(train[c], fc.HORIZON), dtype=float) for c in ALL])
            for aname, approach in {"base": base, "bottom-up": bottom_up(base, S),
                                    "optimal combination": optimal(base, S)}.items():
                for i, c in enumerate(ALL):
                    for j in range(fc.HORIZON):
                        a = float(test[c].iloc[j])
                        rows.append({"method": mname, "approach": aname, "series": c,
                                     "step": j + 1, "ape": abs(approach[i, j] - a) / a})
    return pd.DataFrame(rows)


def summarize(b):
    g = b.groupby(["method", "approach", "series"]).ape.mean().mul(100).unstack("series")
    out = {}
    for (m, a), r in g.iterrows():
        out.setdefault(m, {})[a] = {"Canada": round(r["Canada"], 1), "Ontario": round(r["Ontario"], 1),
                                    "average_over_all_series": round(r.mean(), 1)}
    return out


def main():
    panel = load_panel()
    b = run_backtest(panel)
    out = {"bottom_series": BOTTOM, "forecasts_per_series": int(len(b) / (len(BASE_METHODS) * 3 * len(ALL))),
           "mape_pct": summarize(b)}
    # next six months for every series, using the method that did best for Canada
    nxt = {c: [round(float(v)) for v in fc.seasonal_naive(panel[c], fc.HORIZON)] for c in ALL}
    out["forecast_millions_same_month_last_year"] = {"first_month": str(panel.index[-1] + 1), **nxt}
    (HERE / "results_hierarchy.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
