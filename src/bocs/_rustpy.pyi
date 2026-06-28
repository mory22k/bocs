import numpy as np
from numpy.typing import NDArray


def hello_from_rust() -> str: ...


def horseshoe_gibbs_sample(
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    weight: NDArray[np.float64],
    sigma2: float,
    tau2: float,
    lamb2: NDArray[np.float64],
    a_sigma2: float,
    b_sigma2: float,
    num_mcs: int,
    continue_after_failure: bool,
) -> tuple[NDArray[np.float64], float, float, NDArray[np.float64]]: ...
