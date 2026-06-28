from time import perf_counter

import numpy as np

from algo.bocs.hlr import HorseshoeGibbsSampler


def test_horseshoe_gibbs_sampler_python_and_rustpy_timing() -> None:
    rng = np.random.default_rng(0)
    train_x = rng.normal(size=(300, 100))
    train_y = rng.normal(size=300)
    initial_weight = np.zeros(train_x.shape[1], dtype=np.float64)
    initial_lamb2 = np.ones(train_x.shape[1], dtype=np.float64)
    num_mcs = 200

    sampler_python = HorseshoeGibbsSampler(
        train_x,
        train_y,
        weight=initial_weight.copy(),
        lamb2=initial_lamb2.copy(),
    )
    start = perf_counter()
    weight_python = sampler_python.sample_python(
        num_mcs=num_mcs,
        show_progress_bar=False,
    )
    python_elapsed = perf_counter() - start

    sampler_rustpy = HorseshoeGibbsSampler(
        train_x,
        train_y,
        weight=initial_weight.copy(),
        lamb2=initial_lamb2.copy(),
    )
    start = perf_counter()
    weight_rustpy = sampler_rustpy.sample(
        num_mcs=num_mcs,
        show_progress_bar=False,
    )
    rustpy_elapsed = perf_counter() - start

    print(f"python sample_python: {python_elapsed:.6f}s")
    print(f"rustpy sample: {rustpy_elapsed:.6f}s")

    assert weight_python.shape == (train_x.shape[1],)
    assert weight_rustpy.shape == (train_x.shape[1],)
    assert np.isfinite(weight_python).all()
    assert np.isfinite(weight_rustpy).all()

if __name__ == "__main__":
    test_horseshoe_gibbs_sampler_python_and_rustpy_timing()
