"""卡尔曼滤波 vs Luenberger 观测器：同一噪声下的估计误差对比。

跑两个场景，都是真实算出来的数字：

1. 弹簧振子开环：同一个初始位移、同一组噪声，比较"直接用量测"、
   Luenberger 和卡尔曼滤波的估计均方根误差。
2. 倒立摆闭环：LQR 控制器分别吃两种估计器的输出，比较估计误差
   和最终稳住的效果。

方法上的三个要点（不注意它们，对比的数字会失真）：

- **P0 要取稳态协方差 P⁻**，而不是单位阵。P0 = I 表示"对初值
  完全没把握"，初增益会过大：开环里前几百步都在吃量测噪声，
  闭环里甚至会把不稳定对象的控制打饱和、直接发散。
  P⁻ 由 ``steady_state_kalman_gain`` 给出，是"已知噪声水平时
  应有的不确定度"。
- **丢掉前 200 步瞬态**：协方差从初值收敛到稳态需要时间，
  只统计收敛后的误差。
- **两种估计器各用合适的形式**：开环里两者都用 predictor 形式
  （先预测再用同一拍量测修正），保证看到的量测完全相同；
  闭环里 Luenberger 与界面 ``server/engine.py`` 完全相同，是
  current-observer 形式（用当拍量测修正预测），卡尔曼则用其
  自然的 predictor 形式。增益同样由对偶 Riccati 求出（Q = I）。
  两个 run 用同一个随机种子。

用法：``python tools/kalman_demo.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.controllers import build_controller  # noqa: E402
from core.kalman import KalmanFilter, steady_state_kalman_gain  # noqa: E402
from core.linalg import dare  # noqa: E402
from core.models import get_plant  # noqa: E402
from server.engine import TS  # noqa: E402

BURN_IN = 200


def _rmse(errs):
    return float(np.sqrt(np.mean(np.asarray(errs) ** 2)))


def _luenberger_gain(Ad, C, measure_var):
    """与 server/engine.py 完全相同的增益：对偶 Riccati，Q = I。"""
    _, K_dual, _ = dare(Ad.T, C.T, np.eye(Ad.shape[0]),
                        np.eye(C.shape[0]) * measure_var)
    return K_dual.T


def open_loop(steps=2000, sigma_w=0.005, sigma_v=0.05, seed=11):
    """弹簧振子开环：u = 0，自由振动 40 秒，统计收敛后的误差。"""
    plant = get_plant("mass_spring")
    Ad, Bd, C, _ = plant.discrete(TS)
    n, p = plant.n_states, plant.n_outputs
    Q = (sigma_w ** 2) * np.eye(n)
    R = (sigma_v ** 2) * np.eye(p)
    L = _luenberger_gain(Ad, C, sigma_v ** 2)
    _, P_minus, _ = steady_state_kalman_gain(Ad, C, Q, R)

    rng = np.random.default_rng(seed)
    x = plant.x0.copy()
    x_lue = plant.x0.copy()
    kf = KalmanFilter(Ad, Bd, C, Q, R, x0=plant.x0.copy(), P0=P_minus)

    err_raw, err_lue, err_kf = [], [], []
    for k in range(steps):
        x = Ad @ x + sigma_w * rng.standard_normal(n)
        y = C @ x + sigma_v * rng.standard_normal(p)
        x_hat = kf.step(np.zeros(plant.n_inputs), y)
        # Luenberger，predictor 形式，与卡尔曼用同一拍量测。
        x_pred = Ad @ x_lue
        x_lue = x_pred + L @ (y - C @ x_pred)
        if k >= BURN_IN:
            err_raw.append(y - C @ x)
            err_lue.append(x_lue - x)
            err_kf.append(x_hat - x)

    return {
        "raw_rmse": _rmse(err_raw),
        "luenberger_rmse": _rmse(err_lue),
        "kalman_rmse": _rmse(err_kf),
        "kalman_per_state": [round(_rmse(np.array(err_kf)[:, i]), 4) for i in range(n)],
        "luenberger_per_state": [round(_rmse(np.array(err_lue)[:, i]), 4) for i in range(n)],
        "kalman_gain_norm": round(float(np.linalg.norm(kf.K)), 4),
        "luenberger_gain_norm": round(float(np.linalg.norm(L)), 4),
    }


def closed_loop(steps=500, sigma_w=0.002, sigma_v=0.02, seed=12):
    """倒立摆 + LQR 输出反馈：控制器分别吃两种估计器的输出。

    两个 run 用同一个种子、同一个初值，只差在估计器；真实对象
    各自独立演化，所以比较的是"估计器 + 控制器"整条链路。
    卡尔曼用 predictor 形式，Luenberger 用与 engine.py 相同的
    current-observer 形式。
    """
    plant = get_plant("inverted_pendulum")
    Ad, Bd, C, _ = plant.discrete(TS)
    n, p = plant.n_states, plant.n_outputs
    Q = (sigma_w ** 2) * np.eye(n)
    R = (sigma_v ** 2) * np.eye(p)
    L = _luenberger_gain(Ad, C, sigma_v ** 2)
    _, P_minus, _ = steady_state_kalman_gain(Ad, C, Q, R)

    results = {}
    for name in ("kalman", "luenberger"):
        rng = np.random.default_rng(seed)
        x = plant.x0.copy()
        x_hat = plant.x0.copy()
        ctrl = build_controller("lqr", plant, TS, {})
        kf = KalmanFilter(Ad, Bd, C, Q, R, x0=plant.x0.copy(), P0=P_minus) \
            if name == "kalman" else None
        errs = []
        for _ in range(steps):
            if name == "kalman":
                # predictor 形式：用当前估计算控制，推进后用新量测修正。
                u, _ = ctrl.compute(x_hat, np.zeros(p))
                x = Ad @ x + Bd @ u + sigma_w * rng.standard_normal(n)
                y = C @ x + sigma_v * rng.standard_normal(p)
                x_hat = kf.step(u, y)
            else:
                # current-observer 形式，与 server/engine.py 的 step 顺序一致：
                # 先量测当拍状态，再算控制、推进对象，最后修正估计。
                y = C @ x + sigma_v * rng.standard_normal(p)
                u, _ = ctrl.compute(x_hat, np.zeros(p))
                x = Ad @ x + Bd @ u + sigma_w * rng.standard_normal(n)
                x_hat = Ad @ x_hat + Bd @ u + L @ (y - C @ x_hat)
            errs.append(x_hat - x)
        results[name] = {
            "rmse": round(_rmse(errs), 4),
            "final_theta": round(float(abs(x[2])), 4),
            "final_x": round(float(abs(x[0])), 4),
        }
    return results


def main():
    print("卡尔曼滤波 vs Luenberger 观测器（同一噪声，真实运行）")
    print("=" * 64)

    o = open_loop()
    print("\n[1] 弹簧振子开环 40 s：过程噪声 σw=0.005，量测噪声 σv=0.05")
    print("    （前 200 步瞬态已丢弃；P0 取稳态协方差 P⁻）")
    print(f"    直接用量测的 RMSE : {o['raw_rmse']:.4f} m")
    print(f"    Luenberger  RMSE   : {o['luenberger_rmse']:.4f} m "
          f"(分状态 {o['luenberger_per_state']})，增益范数 {o['luenberger_gain_norm']}")
    print(f"    卡尔曼滤波 RMSE   : {o['kalman_rmse']:.4f} m "
          f"(分状态 {o['kalman_per_state']})，增益范数 {o['kalman_gain_norm']}")
    print(f"    卡尔曼相对 Luenberger 降低 "
          f"{100 * (1 - o['kalman_rmse'] / o['luenberger_rmse']):.1f}%")

    c = closed_loop()
    print("\n[2] 倒立摆 + LQR 输出反馈 10 s：σw=0.002，σv=0.02")
    for name in ("kalman", "luenberger"):
        r = c[name]
        print(f"    {name:11s} 估计 RMSE {r['rmse']:.4f}，"
              f"终态 |θ|={r['final_theta']:.4f} rad，|x|={r['final_x']:.4f} m")
    print("\n结论：知道真实噪声水平（Q、R）时，卡尔曼滤波的估计误差"
          "小于按 Q=I 固定增益的 Luenberger；闭环下两者都能稳住倒立摆，"
          "卡尔曼的小车终态位置更接近 0。")
    print("提醒：P0 不能乱取。P0 = I 时初增益过大，开环前几百步全是"
          "量测噪声，闭环甚至会把不稳定对象打发散——"
          "P0 应该取稳态协方差 P⁻，即滤波器实际的不确定度。")


if __name__ == "__main__":
    main()
