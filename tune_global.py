"""Compare settings for the global model on earlier starting points only.

Uses the 12 starting points from December 2022 to November 2023, which end before the
24-point backtest in results_global.json begins. Writes tuning_global.json.

Run: python tune_global.py
"""
import json
from pathlib import Path

import global_model as gm

HERE = Path(__file__).parent
FIRST, LAST = "2022-12", "2023-11"

VARIANTS = {
    "chosen settings": {},
    "squared error loss": {"loss": "squared_error"},
    "depth 4": {"max_depth": 4},
    "depth 5": {"max_depth": 5},
    "keep the 2020 to 2021 shock months": {"exclude_covid": False},
}


def average_miss(panel, origins, change):
    """Average miss in percent over every full-history series, model and baseline."""
    change = dict(change)
    exclude = change.pop("exclude_covid", True)
    old_params, old_build = dict(gm.MODEL_PARAMS), gm.build_training_data
    gm.MODEL_PARAMS.update(change)
    gm.build_training_data = lambda p, c, horizon=gm.HORIZON: old_build(p, c, horizon, exclude)
    try:
        df = gm.run_global_backtest(panel, origins)
    finally:
        gm.MODEL_PARAMS.clear()
        gm.MODEL_PARAMS.update(old_params)
        gm.build_training_data = old_build
    return round(float(df.ape.mean()) * 100, 2), round(float(df.baseline_ape.mean()) * 100, 2)


def main():
    panel = gm.load_panel_all()
    periods = [str(p) for p in panel["periods"]]
    origins = list(range(periods.index(FIRST), periods.index(LAST) + 1))
    assert max(origins) < min(gm.backtest_origins(panel))
    out = {"starting_points": [FIRST, LAST], "count": len(origins), "average_miss_pct": {}}
    for name, change in VARIANTS.items():
        miss, base = average_miss(panel, origins, change)
        out["average_miss_pct"][name] = miss
        out["average_miss_pct"]["same month last year"] = base
        print(name, miss, base, flush=True)
    (HERE / "tuning_global.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
