"""Checks for the discrete Kalman filter in ``core/kalman.py``.

Run with ``python tests/test_kalman.py``. Same self-contained runner as
``test_core.py``: no pytest, just NumPy and fixed random seeds so the
numbers are reproducible.

Each case states what it proves. The filter is only useful if it (1) finds
the true state when the measurements are clean, (2) stays bounded and
actually filters when they are noisy, and (3) keeps its covariance matrix
symmetric and positive semi-definite while doing so.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.kalman import KalmanFilter, steady_state_kalman_gain  # noqa: E402
from core.linalg import dare  # noqa: E402
from core.models import get_plant  # noqa: E402
from server.engine import TS  # noqa: E402

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


def _run_open_loop(plant_key, sigma_w, sigma_v, steps, seed, x0_true=None):
    """Simulate a plant under noise and return (x_true, y_meas, kf, err).

    The true state is driven by process noise ``w ~ N(0, sigma_w^2 I)`` and
    the measurements carry ``v ~ N(0, sigma_v^2 I)``. The filter is built
    with the true Q and R, i.e. it knows exactly how much to trust each
    source -- the honest baseline for every comparison below.
    """
    plant = get_plant(plant_key)
    Ad, Bd, C, _ = plant.discrete(TS)
    n, p = plant.n_states, plant.n_outputs
    Q = (sigma_w ** 2) * np.eye(n)
    R = (sigma_v ** 2) * np.eye(p)

    rng = np.random.default_rng(seed)
    x = np.array(plant.x0 if x0_true is None else x0_true, dtype=float)
    kf = KalmanFilter(Ad, Bd, C, Q, R, x0=np.zeros(n), P0=np.eye(n))

    errs = np.zeros((steps, n))
    y_errs = np.zeros((steps, p))
    for k in range(steps):
        w = sigma_w * rng.standard_normal(n) if sigma_w > 0 else np.zeros(n)
        x = Ad @ x + w                       # open loop: u = 0
        y = C @ x + sigma_v * rng.standard_normal(p) if sigma_v > 0 else C @ x
        x_hat = kf.step(np.zeros(plant.n_inputs), y)
        errs[k] = x_hat - x
        y_errs[k] = y - C @ x
    return plant, Ad, Bd, C, kf, errs, y_errs


def _rmse(errs):
    return float(np.sqrt(np.mean(errs ** 2)))


# ------------------------------------------------------------------ converge
@case
def test_kalman_converges_without_noise():
    """近乎干净的量测、精确的模型：估计必须找到真实状态。

    注意这里用的是微小而非严格为零的噪声：标准卡尔曼滤波要求 R 正定；
    R = 0 时协方差一旦缩到零，S = C·P·C' + R 就奇异，更新无解。
    1e-3 的量测噪声已经比传感器的量级小两个数量级，足够说明问题。
    """
    _, _, _, _, _, errs, _ = _run_open_loop(
        "mass_spring", sigma_w=1e-6, sigma_v=1e-3, steps=300, seed=1)
    # 无噪声时滤波器应精确到舍入误差量级（这里受 1e-3 量测噪声限制）。
    assert np.max(np.abs(errs[-1])) < 1e-3, errs[-1]
    assert _rmse(errs[-50:]) < 1e-4, _rmse(errs[-50:])


@case
def test_kalman_error_bounded_with_noise():
    """Noisy measurements: the error must stay bounded and below the raw noise."""
    _, _, _, _, _, errs, y_errs = _run_open_loop(
        "mass_spring", sigma_w=0.005, sigma_v=0.05, steps=1000, seed=2)
    assert _rmse(errs) < 0.05, _rmse(errs)          # better than the sensor
    assert _rmse(errs) < _rmse(y_errs), (_rmse(errs), _rmse(y_errs))
    assert np.max(np.abs(errs[-100:])) < 0.1, np.max(np.abs(errs[-100:]))


@case
def test_kalman_estimates_the_unmeasured_velocity():
    """Only position is measured; velocity must still be recovered."""
    _, _, _, _, _, errs, _ = _run_open_loop(
        "mass_spring", sigma_w=0.005, sigma_v=0.05, steps=1000, seed=3)
    vel_rmse = _rmse(errs[:, 1])
    assert vel_rmse < 0.1, vel_rmse


# ---------------------------------------------------------------- covariance
@case
def test_kalman_covariance_stays_symmetric_psd():
    """Joseph form + symmetrisation must keep P a valid covariance."""
    _, _, _, _, kf, _, _ = _run_open_loop(
        "mass_spring", sigma_w=0.005, sigma_v=0.05, steps=500, seed=4)
    P = kf.P
    assert np.max(np.abs(P - P.T)) < 1e-12, np.max(np.abs(P - P.T))
    assert np.min(np.linalg.eigvalsh(P)) >= -1e-12, np.linalg.eigvalsh(P)


@case
def test_kalman_gain_matches_steady_state_dare():
    """After many steps the time-varying gain must settle on the DARE gain."""
    plant = get_plant("mass_spring")
    Ad, Bd, C, _ = plant.discrete(TS)
    Q = (0.005 ** 2) * np.eye(2)
    R = (0.05 ** 2) * np.eye(1)
    kf = KalmanFilter(Ad, Bd, C, Q, R)
    rng = np.random.default_rng(5)
    x = plant.x0.copy()
    for _ in range(2000):
        x = Ad @ x + 0.005 * rng.standard_normal(2)
        y = C @ x + 0.05 * rng.standard_normal(1)
        kf.step(np.zeros(1), y)
    K_ss, _, _ = steady_state_kalman_gain(Ad, C, Q, R)
    rel = np.linalg.norm(kf.K - K_ss) / np.linalg.norm(K_ss)
    assert rel < 5e-3, (rel, kf.K, K_ss)


# ------------------------------------------------------------------ compare
@case
def test_kalman_beats_luenberger_on_the_same_noise():
    """Same noise realisation: the optimal filter must not lose to Luenberger.

    The Luenberger gain is built exactly as ``server/engine.py`` does it --
    dual Riccati with Q = I -- which implicitly assumes far more process
    noise than is actually present, so it over-trusts the measurements.
    """
    plant = get_plant("mass_spring")
    Ad, Bd, C, _ = plant.discrete(TS)
    sigma_w, sigma_v = 0.005, 0.05
    Q = (sigma_w ** 2) * np.eye(2)
    R = (sigma_v ** 2) * np.eye(1)

    _, K_dual, _ = dare(Ad.T, C.T, np.eye(2), R)
    L = K_dual.T

    rng = np.random.default_rng(6)
    steps = 1000
    x = plant.x0.copy()
    x_lue = np.zeros(2)
    kf = KalmanFilter(Ad, Bd, C, Q, R, x0=np.zeros(2), P0=np.eye(2))
    err_kf = np.zeros((steps, 2))
    err_lue = np.zeros((steps, 2))
    for k in range(steps):
        x = Ad @ x + sigma_w * rng.standard_normal(2)
        y = C @ x + sigma_v * rng.standard_normal(1)
        x_hat = kf.step(np.zeros(1), y)
        # Luenberger with the same measurement: x_hat += L (y - C x_hat),
        # prediction x_hat = Ad x_hat (u = 0), same order as the filter.
        x_lue = Ad @ x_lue + L @ (y - C @ (Ad @ x_lue))
        err_kf[k] = x_hat - x
        err_lue[k] = x_lue - x
    assert _rmse(err_kf) <= _rmse(err_lue), (_rmse(err_kf), _rmse(err_lue))


def main():
    failures = []
    for fn in CASES:
        name = fn.__name__
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failures.append((name, exc or "assertion failed"))
            print(f"  FAIL  {name}: {exc or 'assertion failed'}")
        except Exception as exc:          # noqa: BLE001 - report, keep going
            failures.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  ERROR {name}: {type(exc).__name__}: {exc}")

    print()
    if failures:
        print(f"{len(failures)} of {len(CASES)} checks failed")
        return 1
    print(f"all {len(CASES)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
