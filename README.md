# Control Lab

[![CI](https://github.com/zjsnaaonb/control-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/zjsnaaonb/control-lab/actions/workflows/ci.yml)

**一个能动手的控制理论实验台：PID / LQR / MPC 在同一个扰动下，各自会怎么反应。**

打开浏览器，调参数、施加扰动，看曲线和倒立摆一起动。没有 MATLAB，没有 Simulink，`pip install` 两条命令就能跑。

![MPC 稳定倒立摆](docs/shot-mpc.png)

---

## 为什么做这个

《自动控制原理》里 Riccati 方程和滚动优化通常停留在黑板公式上：会推、会算，但没见过它在一个真实闭环里长什么样。反过来，网上现成的仿真工具大多要许可证，或者只能给出结果曲线，看不到"约束、预测时域、权重"这些参数一动，闭环行为怎么变。

这个项目把三件事放在同一条时间轴上：

- **同一个被控对象**（倒立摆 / 双积分器 / 弹簧振子 / 直流电机），同一个初始状态；
- **三种控制器**随时切换，切过去时对象状态保留，可以直接看到交接瞬间；
- **每一个控制决策的开销都如实显示**——MPC 每步几次迭代、多少毫秒，不是"实时"两个字带过。

## 快速开始

```bash
git clone https://github.com/zjsnaaonb/control-lab.git
cd control-lab
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

浏览器会自动打开 <http://127.0.0.1:8000/>。没有前端构建步骤，改完 `web/` 里的文件刷新即可。

跑测试（26 项检查，不需要 pytest）：

```bash
python tests/test_core.py
python tests/test_kalman.py
```

## 界面上有什么

| 区域 | 内容 |
|---|---|
| 场景 | 倒立摆的实时动画，包含推力方向箭头、倾角弧线 |
| 时序曲线 | 每个信号一个独立子图（位置、角度、控制量），控制量子图上画出限幅线 |
| 控制器 | PID / LQR / MPC 一键切换，参数滑杆实时生效 |
| 执行机构限幅 | 拖动 `|u| ≤` 立刻改变闭环行为，用来复现"饱和" |
| 操作 | 施加扰动（给小车一个力脉冲）、重置、暂停、0.5×–4× 倍速 |

右上角常驻显示**单步求解耗时和迭代次数**——这是判断 MPC 是否真的在算，还是只是画了个动画的地方。

## 一个具体的对比

同样从 θ = 0.15 rad 的初始倾斜出发，三种控制器跑 16 秒：

| | 摆角 θ | 小车位置 x | 控制量 |
|---|---|---|---|
| **PID**（只看角度） | 约 2 s 回到 0 | **漂到 20 m 且仍在加速** | 饱和后回落 |
| **LQR**（全状态反馈） | 回到 0 | 回到 0 | 从不越限 |
| **MPC**（带约束优化） | 回到 0 | 回到 0 | 从不越限，且稳态中位约 10 次迭代 |

![PID 只稳住了摆角](docs/shot-pid.png)

这张图是项目的核心论点：**单回路 PID 没有"小车在哪"这个概念**，它能看见的只有角度，于是把角度调好就成了唯一目标。这不是 PID 调得不好，是结构决定的。

> 需要说清楚：倒立摆是**线性化模型**，小车跑到 20 m 时这个模型其实早就失效了。所以这张图证明的是"单回路只盯着一个量"这个结构性缺陷，不是"PID 在真实台架上一定会这样"。真实装置里小车会跑出导轨，然后一切结束。

扰动下 MPC 的表现：

![MPC 抗扰动](docs/shot-disturbance.png)

## 内置对象

| 对象 | 阶数 | 特征 |
|---|---|---|
| 倒立摆（小车-摆杆） | 4 | 开环不稳定，极点约 ±5.4 rad/s，倒下的倍增时间约 0.13 s |
| 双积分器 | 2 | 无阻尼纯积分，考验阻尼设计 |
| 弹簧-质量-阻尼 | 2 | 欠阻尼振子，ω ≈ 1 rad/s |
| 直流电机（位置伺服） | 2 | 一阶速度滞后 + 位置积分 |

所有模型都以连续状态空间形式写在 `core/models.py`，系数可以直接对照教材核验。

## 算法实现

全部自己实现，只依赖 NumPy——这样每个数字都能追溯到一行代码，而不是"某个库算的"。

**离散化** `core/linalg.py::expm`
增广矩阵 `[[A, B], [0, 0]]` 做矩阵指数。缩放-平方 + 20 阶泰勒，双精度下误差约 1e-15。

**Riccati 方程** `core/linalg.py::dare`
值迭代求 `P`，收敛后重算增益 `K`，保证 `P` 和 `K` 自洽。不可稳的 (A,B) 对会抛异常而不是返回垃圾——测试里专门验证了这一点。

**box 约束 QP** `core/qp.py`
ADMM，分裂成"光滑二次部分"和"盒约束"：

```
x-更新 : (P + ρI) x = ρ(z − u) − q
z-更新 : z = clip(x + u, lb, ub)
u-更新 : u = u + x − z
```

`P + ρI` 在 MPC 里是常量，所以 Cholesky 分解只做一次，每步控制只需要几次三角回代。实测中位耗时见[基准](#基准)：N=30 时约 0.6 ms。

**MPC** `core/controllers.py`
condensed 形式：预测状态 `X = F·x₀ + G·U`，于是 `H = G'QG + R̄` 是常量，只有线性项 `q = G'Q(F·x)` 随状态变化。终端代价用 LQR 的 `P`，这让预测时域只有 0.6 s 时闭环依然稳。

**warm start**：上一拍的解右移一位作为下一步 QP 的初值。实测效果不大：
中位迭代本来就只有 10 次左右，warm start 平均只省约 3 次（22~23 → 25~26，
见[基准](#基准））——它不是这个项目的性能瓶颈，写出来是为了不夸大。

**观测器**（可选，默认关闭）
Luenberger 增益由对偶 Riccati 求出：对 `(A', C')` 解一次 DARE。开启后测量噪声不再直接进入控制器。

**卡尔曼滤波** `core/kalman.py`
标准离散卡尔曼滤波（预测/更新两步），直接接 `core/models.py` 的状态空间模型，
协方差用 Joseph 形式更新、每步对称化。稳态增益 `steady_state_kalman_gain`
由对偶 DARE 求出——注意它和 Luenberger 增益长得不一样：Luenberger 增益是
`A·P·C'·S⁻¹`（current-observer 形式），卡尔曼增益是 `P⁻·C'·S⁻¹`（predictor 形式），
两者不能互换（测试里专门验证了时变增益收敛到 DARE 给出的稳态值）。

知道真实噪声水平（Q、R）时卡尔曼明显更准：弹簧振子开环 40 s，量测噪声 σv=0.05，
卡尔曼估计 RMSE 0.0248 m，Luenberger 0.0499 m，直接用量测是 0.0505 m
（`python tools/kalman_demo.py`，前 200 步瞬态已丢弃，P0 取稳态协方差 P⁻）。
倒立摆 + LQR 输出反馈 10 s，两者都能稳住，卡尔曼估计 RMSE 0.0295、
终态 |x|=0.0661 m；Luenberger 0.0338、终态 |x|=0.2188 m。

一个容易踩的坑：**P0 不能乱取**。P0 = I 表示"对初值完全没把握"，初增益会过大：
开环前几百步全是量测噪声，闭环甚至会把不稳定对象打发散。P0 应该取稳态协方差 P⁻，
即滤波器实际的不确定度——演示脚本里就是这么做的。

## 基准

`python tools/benchmark.py`：倒立摆闭环 200 步，MPC 单步求解耗时与 QP 迭代次数。
在 x86_64 / Python 3.12.3 的共享虚拟机上实测，换机器数字会变；中位数稳定，
最大值随机器负载波动。

| N | 变量数 | 求解耗时中位 (ms) | 迭代次数（均值/中位/最大） | 顶到 150 上限的步数 | 冷启动迭代均值 | 终态 \|θ\| (rad) |
|---|---|---|---|---|---|---|
| 10 | 10 | 0.42 | 23.2 / 11 / 150 | 15 | 25.9 | 0.0085 |
| 20 | 20 | 0.49 | 23.1 / 10 / 150 | 15 | 25.4 | 0.0084 |
| 30 | 30 | 0.63 | 22.9 / 10 / 150 | 15 | 25.0 | 0.0084 |
| 50 | 50 | 1.16 | 22.6 / 10 / 150 | 15 | 25.3 | 0.0084 |
| 80 | 80 | 2.83 | 22.1 / 10 / 150 | 15 | 25.0 | 0.0084 |

怎么读这张表：

- **中位耗时随 N 增长很慢**（0.42 → 2.83 ms）：Cholesky 因子只在建控制器时算一次，每步只是几次三角回代。稳态单步远小于 20 ms 控制周期。
- **顶到 150 次上限的步都是启动瞬态**（前 15 步，θ=0.15、控制饱和在 ±2 N）：ADMM 在约束激活时收敛慢，150 次内到不了 1e-7 容差，返回近似解——但闭环照样稳住了，说明近似解在那时够用。
- **最坏情况要老实说**：启动瞬态最慢的一步 N=80 时约 40–55 ms，超过了一个 20 ms 周期——N 大时启动那几步会超时；稳态步不会。
- **warm start 平均只省约 3 次迭代**（22~23 → 25~26），因为中位本来就只有 10 次左右。

## 验证

```
$ python tests/test_core.py
  PASS  test_expm_matches_known_values
  PASS  test_expm_of_zero_and_diagonal
  PASS  test_discretisation_preserves_eigenvalues
  PASS  test_dare_satisfies_the_riccati_equation
  PASS  test_lqr_closed_loop_is_stable
  PASS  test_dare_reports_failure_on_unstabilisable_pair
  PASS  test_box_qp_interior_solution
  PASS  test_box_qp_respects_and_activates_bounds
  PASS  test_box_qp_mixed_active_set
  PASS  test_box_qp_scales_to_a_control_horizon
  PASS  test_box_qp_handles_a_fixed_variable
  PASS  test_lqr_stabilises_the_cart_pole
  PASS  test_mpc_stabilises_the_cart_pole_within_the_input_bound
  PASS  test_pid_holds_the_angle_but_loses_the_cart
  PASS  test_mpc_tracks_a_reference_on_the_double_integrator
  PASS  test_pid_defaults_exist_for_every_plant
  PASS  test_simulation_stream_shape_and_bounds
  PASS  test_simulation_survives_a_hostile_configuration
  PASS  test_observer_converges_under_measurement_noise
  PASS  test_disturbance_pulse_decays
  ...
all 20 checks passed

$ python tests/test_kalman.py
  PASS  test_kalman_converges_without_noise
  PASS  test_kalman_error_bounded_with_noise
  PASS  test_kalman_estimates_the_unmeasured_velocity
  PASS  test_kalman_covariance_stays_symmetric_psd
  PASS  test_kalman_gain_matches_steady_state_dare
  PASS  test_kalman_beats_luenberger_on_the_same_noise
  ...
all 6 checks passed
```

合计 26 项检查。卡尔曼测试覆盖：无噪声时收敛到真值、有噪声时误差有界且小于直接量测、
未量测的速度能被估计出来、协方差保持对称正定、时变增益收敛到 DARE 稳态增益、
同一噪声下卡尔曼优于 Luenberger。

几条值得单独说明的检查：

- **QP 的 KKT 条件**被逐坐标验证，不只是"解看起来合理"。包括混合活跃集、上下界相等的固定变量、30 维控制时域问题。
- **PID 的"失败"被写成了断言**（`test_pid_holds_the_angle_but_loses_the_cart`）：摆角必须收敛、小车必须漂走。哪天这个行为变了，测试会立刻告诉你演示的前提被动摇了。
- **发散保护**被验证：故意给一个反向增益的 PID，仿真应记录发散次数并重置，而不是把 `NaN` 灌进数据流。

## 已知限制

写出来是为了不被误用：

1. **倒立摆是线性化模型**，只在 θ ≈ 0 附近有效。小车跑到 20 m 那张图，物理上已经不成立。
2. **MPC 只有输入硬约束**（QP 求解器是 box 型）。状态约束、软约束还没做——想加的话需要换成能处理一般线性不等式的 QP（Dykstra 投影或内点法）。
3. **没有多输入多输出耦合**。所有对象都是单输入，分支没有 `MIMO`。
4. **观测器没有界面开关**，只能在 `Simulation` 的配置里打开。
5. **仿真不是硬实时的**：Python 单进程、50 Hz 控制频率。卡顿时会丢弃模拟时间而不是追帧（`MAX_STEPS` 上限）。

## 目录结构

```
control-lab/
├── .github/workflows/ci.yml   # Python 3.11 / 3.12，push 与 PR 触发
├── core/                 # 纯算法，不依赖 Web 框架
│   ├── linalg.py         # expm、DARE
│   ├── models.py         # 四个被控对象 + ZOH 离散化
│   ├── controllers.py    # PID / LQR / MPC
│   ├── kalman.py         # 离散卡尔曼滤波 + 稳态增益
│   └── qp.py             # box-QP（ADMM）
├── server/
│   ├── engine.py         # 一个仿真会话
│   └── app.py            # FastAPI + WebSocket
├── web/                  # 无构建步骤的前端
│   ├── index.html
│   ├── app.js
│   └── style.css
├── tools/
│   ├── screenshot.py     # 用 headless Chrome 复现 docs/ 里的图
│   ├── kalman_demo.py    # 卡尔曼 vs Luenberger 估计误差对比
│   └── benchmark.py      # MPC 求解耗时 / QP 迭代次数基准
└── tests/
    ├── test_core.py      # 20 项自检
    └── test_kalman.py    # 6 项卡尔曼滤波自检
```

`core` 完全不认识 FastAPI，可以单独 `import` 出来做离线仿真：

```python
from core.models import get_plant
from core.controllers import build_controller

plant = get_plant("inverted_pendulum")
ctrl = build_controller("mpc", plant, 0.02, {"horizon": 30})
Ad, Bd, _, _ = plant.discrete(0.02)

x = plant.x0
for _ in range(500):
    u, info = ctrl.compute(x, [0.0, 0.0])
    x = Ad @ x + Bd @ u
print(f"求解 {info['solve_ms']:.2f} ms / {info['iters']} 次迭代")
```

## Roadmap

- [ ] 一般线性状态约束（Dykstra 投影版本的 ADMM）
- [ ] 观测器与噪声的界面开关
- [ ] 双输入对象（例如带横向力的四旋翼简化模型）
- [ ] 记录/回放一次会话的参数与轨迹，便于对比两次调参
- [ ] 把 `dare` 换成结构化迭代，处理高维稀疏系统

## License

MIT
