"""离散卡尔曼滤波：带噪声量测的状态估计。

README 里已有的 Luenberger 观测器是确定性的：增益由对偶 Riccati 方程
一次算好，不随量测质量变化。卡尔曼滤波是它的随机版本——增益每拍都
根据"模型有多可信、量测有多可信"重新算：

    预测 : x⁻ = Ad·x + Bd·u            P⁻ = Ad·P·Ad' + Q
    更新 : K  = P⁻C' (C·P⁻C' + R)⁻¹
           x  = x⁻ + K (y − C·x⁻)
           P  = (I − KC) P⁻ (I − KC)' + K·R·K'

其中 Q 是过程噪声协方差（模型有多不可信），R 是量测噪声协方差
（传感器有多不可信）。Q 越大，滤波器越相信量测；R 越大，越相信模型。

实现要点：

- 协方差更新用 Joseph 形式 ``(I−KC)P(I−KC)' + KRK'``，数值上保持
  P 对称半正定；普通形式 ``(I−KC)P`` 在有限精度下会慢慢丢对称性。
- 每步之后把 P 对称化一次（``0.5·(P+P')``），抵消舍入误差。
- 稳态增益由对偶 Riccati 方程求出：估计的 Riccati 方程与控制的 DARE
  是对偶的，对 ``(Ad', C')`` 解一次 ``dare`` 即可，见
  :func:`steady_state_kalman_gain`。README 里的 Luenberger 增益就是
  Q = I 时的同一公式——两者只差在 Q、R 的取法。
"""

from __future__ import annotations

import numpy as np

from .linalg import dare


class KalmanFilter:
    """标准离散卡尔曼滤波器。

    模型：x_{k+1} = Ad·x_k + Bd·u_k + w_k，w ~ N(0, Q)
         y_k     = C·x_k + v_k，             v ~ N(0, R)

    Parameters
    ----------
    Ad, Bd, C:
        离散化后的系统矩阵，直接用 ``Plant.discrete(Ts)`` 的返回值。
    Q:
        过程噪声协方差，形状 ``(n, n)``，对称半正定。
    R:
        量测噪声协方差，形状 ``(p, p)``，对称正定。
    x0:
        初始状态估计，默认全零。
    P0:
        初始估计误差协方差，默认单位阵——"对初值没什么把握"。
    """

    def __init__(self, Ad, Bd, C, Q, R, x0=None, P0=None):
        self.Ad = np.asarray(Ad, dtype=float)
        self.Bd = np.asarray(Bd, dtype=float)
        self.C = np.asarray(C, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)

        if self.Ad.ndim != 2 or self.Ad.shape[0] != self.Ad.shape[1]:
            raise ValueError("Ad must be square")
        self.n = self.Ad.shape[0]
        if self.Bd.shape[0] != self.n or self.C.shape[1] != self.n:
            raise ValueError("Bd/C dimensions do not match Ad")
        if self.Q.shape != (self.n, self.n):
            raise ValueError(f"Q must be ({self.n}, {self.n})")
        if self.R.shape != (self.C.shape[0], self.C.shape[0]):
            raise ValueError("R must be (n_outputs, n_outputs)")

        self.x = (np.zeros(self.n) if x0 is None
                  else np.asarray(x0, dtype=float).reshape(self.n).copy())
        self.P = (np.eye(self.n) if P0 is None
                  else np.asarray(P0, dtype=float).copy())
        self._symmetrise()
        # 最近一次更新算出的增益；收敛后它会趋近稳态增益。
        self.K = np.zeros((self.n, self.C.shape[0]))

    def _symmetrise(self):
        self.P = 0.5 * (self.P + self.P.T)

    def predict(self, u):
        """一步预测：用输入 u 把估计和协方差推到下一拍。"""
        u = np.asarray(u, dtype=float).reshape(-1)
        self.x = self.Ad @ self.x + self.Bd @ u
        self.P = self.Ad @ self.P @ self.Ad.T + self.Q
        self._symmetrise()
        return self.x.copy()

    def update(self, y):
        """一次量测更新：用 y 修正预测，返回修正后的估计。"""
        y = np.asarray(y, dtype=float).reshape(-1)
        S = self.C @ self.P @ self.C.T + self.R
        # K = P C' S^{-1}，用线性求解而不是显式求逆。
        self.K = np.linalg.solve(S.T, (self.P @ self.C.T).T).T
        innovation = y - self.C @ self.x
        self.x = self.x + self.K @ innovation
        # Joseph 形式：即使 K 不是最优的，P 也保持对称半正定。
        I_KC = np.eye(self.n) - self.K @ self.C
        self.P = I_KC @ self.P @ I_KC.T + self.K @ self.R @ self.K.T
        self._symmetrise()
        return self.x.copy()

    def step(self, u, y):
        """一拍：先预测（用 u），再更新（用量测 y）。"""
        self.predict(u)
        return self.update(y)

    def reset(self, x0=None, P0=None):
        """把估计和协方差打回初值，增益清零。"""
        self.x = (np.zeros(self.n) if x0 is None
                  else np.asarray(x0, dtype=float).reshape(self.n).copy())
        self.P = (np.eye(self.n) if P0 is None
                  else np.asarray(P0, dtype=float).copy())
        self._symmetrise()
        self.K = np.zeros((self.n, self.C.shape[0]))


def steady_state_kalman_gain(Ad, C, Q, R):
    """由对偶 Riccati 方程求稳态卡尔曼增益。

    估计的 Riccati 方程与控制的 DARE 是对偶的：把 ``dare`` 用在
    ``(Ad', C')`` 上，得到的 P 就是稳态先验协方差 P⁻，再由
    ``K = P⁻C' (C·P⁻C' + R)⁻¹`` 得增益。

    注意这与 README 里 Luenberger 观测器的增益不是同一个量：
    Luenberger 用的是 current-observer 形式
    ``x̂ₖ₊₁ = Ad·x̂ₖ + Bd·u + L(yₖ − C·x̂ₖ)``，增益多一个 Ad 因子，
    ``L = Ad·P⁻C' (C·P⁻C' + R)⁻¹``；而卡尔曼滤波是 predictor 形式，
    先预测再用新量测修正，增益就是 ``P⁻C' (C·P⁻C' + R)⁻¹``。
    两者稳定的是不同的误差动态，不能直接互换。
    （``dare`` 返回的对偶增益转置后正是 Luenberger 的 L，这里不用它，
    而是直接从 P⁻ 算卡尔曼增益。）

    Returns
    -------
    (K, P_minus, iters):
        稳态增益、稳态先验协方差、Riccati 迭代次数。
    """
    Ad = np.asarray(Ad, dtype=float)
    C = np.asarray(C, dtype=float)
    P_minus, _, iters = dare(Ad.T, C.T, Q, R)
    S = C @ P_minus @ C.T + np.asarray(R, dtype=float)
    K = np.linalg.solve(S.T, (P_minus @ C.T).T).T
    return K, P_minus, iters
