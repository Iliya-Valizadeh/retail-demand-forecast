import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hierarchy  # noqa: E402

S = hierarchy.summing_matrix()


def test_bottom_up_adds_to_canada():
    base = np.random.default_rng(0).uniform(50, 100, size=(10, 6))
    out = hierarchy.bottom_up(base, S)
    assert np.allclose(out[0], out[1:].sum(axis=0))


def test_optimal_adds_to_canada_and_keeps_coherent_input():
    rng = np.random.default_rng(1)
    base = rng.uniform(50, 100, size=(10, 6))
    out = hierarchy.optimal(base, S)
    assert np.allclose(out[0], out[1:].sum(axis=0))
    coherent = hierarchy.bottom_up(base, S)
    assert np.allclose(hierarchy.optimal(coherent, S), coherent)


def test_panel_provinces_add_to_canada():
    p = hierarchy.load_panel()
    assert np.allclose(p[hierarchy.BOTTOM].sum(axis=1), p["Canada"])
    assert (p["Rest of Canada"] > 0).all()
