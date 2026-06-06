import os
from rl_foundations.core.types import History
from rl_foundations.utils.plotting import plot_learning_curves


def test_plot_saves_png(tmp_path):
    h1 = History()
    [h1.add(float(i), i) for i in range(10)]
    h2 = History()
    [h2.add(float(i) * 0.5, i) for i in range(10)]
    out = tmp_path / "curves.png"
    plot_learning_curves({"A": h1, "B": h2}, out_path=str(out), window=3)
    assert os.path.exists(out)
    assert os.path.getsize(out) > 0
