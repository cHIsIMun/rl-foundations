import numpy as np
from rl_foundations.utils.seeding import set_global_seed


def test_set_global_seed_makes_numpy_deterministic():
    set_global_seed(42)
    a = np.random.rand(3)
    set_global_seed(42)
    b = np.random.rand(3)
    assert np.allclose(a, b)
