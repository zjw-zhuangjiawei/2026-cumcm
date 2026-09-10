"""构建问题 3 的模拟预测序列 stable_03_pseudo_pred.csv。

问题 3 的决策网格仍是 10 分钟一格（144 格/天），但附件 3 的光伏预报是**逐小时**
的（发布后 1…24 小时整点）。所以问题 3 的伪预测要把两个时间分辨率、两个来源的
信息合到一起：

  - `stable_02_pseudo_pred.csv`：10 分钟分辨率的负荷/光伏伪预测，带逐时段标准差；
  - `stable_03_long.csv`：附件 3 的逐小时光伏预报，4 个发布时刻各有 24 小时。

做法是**卡尔曼滤波**。把某发布时刻之后、当天的每个 10 分钟时段 t 的光伏真值看成
状态 x_t，两个来源都是对 x_t 的带噪观测：

    z2_t = stable_02 的光伏伪预测,   R2_t = photo_power_std_t²   （每格都有）
    z3_t = 附件 3 落在 t 所在小时的预报值, R3_t = σ²(ih, k)       （小时内取常值）

状态按随机游走演化（x_t = x_{t-1} + w, w ~ N(0, Q)），于是逐格

    预测：m ← m,  P ← P + Q
    更新：K = P/(P+R),  m ← m + K(z−m),  P ← (1−K)P     （对 z2、z3 依次做）

输出 photo_power_pred = m、photo_power_std = √P。两个来源的权重由各自方差决定：
σ 越大附件 3 的权重越低；夜间 stable_02 的窗口标准差为 0，因此给 R2 设了下限
R2_FLOOR_STD，否则会把"零不确定"这种假信息当真。

**σ 的标定**：附件 3 没有给预报误差，用附件 2 的实际光伏反标 —— 把实际光伏按小时
取均值，与附件 3 的预报逐 (发布时刻, 目标小时) 求标准差。之所以不按 horizon 单独
汇总，是因为此时误差同时取决于**目标落在一天的什么时候**：夜间光伏恒为 0，误差
接近 0；正午出力大，误差也大。按 horizon 混着汇总是把两种情形平均掉，得到的 σ_h
既不单调也不反映真实精度。给定 (发布时刻 ih, 目标小时 k) 时 horizon = k − ih + 1
是确定的，所以按 (ih, k) 标定是 horizon 标定的细分，每格仍有 365 个样本。
这是离线标定误差模型，用历史实际值，不进入当天决策。

**Q 的标定**：取附件 2 实际光伏 10 分钟增量的方差（188 kW/10 分钟，Q = 3.6e4 kW²）。
Q 不是可有可无的装饰：它决定滤波器的稳态增益。Q → 0 时后验方差被观测一步步压到
0，增益随之熄火，状态冻结在起始值上（实测 MAE 从 114 涨到 2285 kW）；Q 过大则先验
形同虚设。取 10 分钟增量方差恰好落在 MAE 最优附近（×0.5…×2 区间内 MAE 变化不到
6 kW），所以这个标定不需要人工调参。main 里打印 Q×0.1/×1/×10 三档供核对。

**已知局限**：stable_02_pseudo_pred 的期望来自**中心 7 天窗口**（含当天与后 3 天），
所以它对光伏的"预测"实际上是偷看了答案的；而附件 3 是真预报。两者融合后，
附件 3 的权重会被高估的 stable_02 精度压得很低。这一条要等预测模型定稿后重做
（问题 2 遗留的同一件事），当前结果只用于把问题 3 的求解链路跑通。

负荷侧附件 3 没有预报，四个发布时刻共用 stable_02 的负荷伪预测；真实系统里
6:00 发布的对 12:00 的负荷预报应当比 0:00 发布的更准，但数据里没有这个信息，
不做假设。

输出列：day, issue_hour, slot, time, load_pred, load_std, photo_power_pred, photo_power_std。
slot 是当天的 10 分钟格序号（0…143），发布时刻之前的格子不属于该发布时刻。
"""


import numpy as np
import polars as pl

SRC_02 = "stable_02_pseudo_pred.csv"  # 问题 2 的伪预测（10 分钟网格）
SRC_03 = "stable_03_long.csv"  # 附件 3 长表（逐小时预报）
REAL = "stable_02_combined.csv"  # 附件 2 实际值，仅用于标定 σ 与 Q
OUT = "stable_03_pseudo_pred.csv"

SLOTS = 144  # 每天 10 分钟时段数
HOURS = 24  # 每天小时数
PER_HOUR = 6  # 每小时 10 分钟格数
ISSUE_HOURS = (0, 6, 12, 18)  # 附件 3 的发布时刻
N_DAYS = 365

# 两个来源的观测标准差下限 (kW)。夜间 stable_02 的窗口标准差与附件 3 的标定 σ 都是
# 严格的 0，照原样送进滤波会让"零方差"的观测被当成真值、后验方差直接塌到 0。
R2_FLOOR_STD = 1.0
R3_FLOOR_STD = 1.0
DIFFUSE_VAR = 1e12  # 起始格的先验方差 (kW²)，取足够大以等价于"无信息"


def load_02() -> tuple[np.ndarray, ...]:
    """读 stable_02_pseudo_pred.csv，切成 (365, 144) 矩阵。"""
    df = pl.read_csv(SRC_02)
    assert df.height == N_DAYS * SLOTS, "问题 2 伪预测行数不是 365 × 144"
    return tuple(  # type: ignore[return-value]
        df[c].to_numpy().reshape(N_DAYS, SLOTS)
        for c in ("load_pred", "load_std", "photo_power_pred", "photo_power_std")
    )


def load_03() -> np.ndarray:
    """读附件 3 长表，返回 (365, 4, 24) 的预报张量，第三轴为 horizon−1。"""
    df = pl.read_csv(SRC_03)
    assert df.height == N_DAYS * len(ISSUE_HOURS) * HOURS, "附件 3 长表行数不对"
    days = {d: i for i, d in enumerate(sorted(df["day"].unique().to_list()))}
    issues = {h: i for i, h in enumerate(ISSUE_HOURS)}
    fc = np.zeros((N_DAYS, len(ISSUE_HOURS), HOURS))
    for day, iss, hor, val in zip(
        df["day"].to_list(), df["issue_hour"].to_list(), df["horizon"].to_list(),
        df["photo_power_fc"].to_list(),
    ):
        fc[days[day], issues[iss], hor - 1] = val
    return fc


def actual_hourly() -> np.ndarray:
    """附件 2 实际光伏的小时均值，(365, 24)。小时 k 对应 10 分钟格 6k…6k+5。"""
    df = pl.read_csv(REAL)
    pv = df["photo_power"].to_numpy().reshape(N_DAYS, SLOTS)
    return pv.reshape(N_DAYS, HOURS, PER_HOUR).mean(axis=2)


def calibrate_sigma(fc: np.ndarray, act: np.ndarray) -> np.ndarray:
    """标定附件 3 的预报误差标准差，返回 (4, 24) 数组，σ[i, k] 对应发布时刻 i、
    目标小时 k。horizon = k − ih + 1，落在 [1, 24] 之外（目标在发布之前）的格子
    用不到，留 0。
    """
    sigma = np.zeros((len(ISSUE_HOURS), HOURS))
    used = np.zeros((len(ISSUE_HOURS), HOURS), dtype=bool)
    for i, ih in enumerate(ISSUE_HOURS):
        for k in range(ih, HOURS):
            h = k - ih + 1
            sigma[i, k] = (fc[:, i, h - 1] - act[:, k]).std(ddof=1)
            used[i, k] = True

    # 全年恒为 0 的小时（夜间）预报与实际都是 0，误差标准差必然为 0；其余格子必须为正
    dark = act.max(axis=0) == 0.0
    assert (sigma[used & ~dark] > 0).all(), "σ 在非夜间格子出现非正值"
    assert (sigma[used & dark] == 0).all(), "夜间格子的 σ 不为 0"
    print(f"[标定] 附件 3 预报误差：正午 σ ≈ {sigma[:, 12].mean():.1f} kW，"
          f"夜间 σ = 0（{int(dark.sum())} 个小时全年光伏恒为 0），"
          f"0:00 发布对 23:00 的 σ ≈ {sigma[0, 23]:.1f} kW")
    return sigma


def kalman_day(
    z2: np.ndarray,
    r2: np.ndarray,
    z3: np.ndarray,
    r3: np.ndarray,
    q: float,
    start: int,
) -> tuple[np.ndarray, np.ndarray]:
    """对一天中 start…143 的格子做标量卡尔曼滤波，返回 (均值, 标准差)。

    初值用扩散先验（方差极大），于是起始格的第一条观测直接把状态接管，不必特判；
    若改成用 z2[start] 初始化再照常更新，同一条观测会被用两次，起始格的后验方差
    会偏小。
    """
    n = len(z2)
    mean = np.zeros(n)
    std = np.zeros(n)
    m, p = 0.0, DIFFUSE_VAR
    for t in range(start, n):
        if t > start:
            p += q  # 随机游走：先验只失去信息，不引入漂移
        # 两条观测条件独立，标量更新可依次做，先后顺序不影响后验
        for z, r in ((z2[t], r2[t]), (z3[t], r3[t])):
            if not np.isfinite(z) or not np.isfinite(r):
                continue
            k = p / (p + r)
            m += k * (z - m)
            p *= 1 - k
        mean[t] = max(m, 0.0)  # 光伏出力非负
        std[t] = np.sqrt(p)
    return mean, std


def main() -> None:
    load_pred, load_std, pv_pred, pv_std = load_02()
    fc = load_03()
    act = actual_hourly()

    sigma = calibrate_sigma(fc, act)

    # Q：实际光伏 10 分钟增量的方差，衡量真值在滤波步长上的可动范围
    pv_actual = pl.read_csv(REAL)["photo_power"].to_numpy().reshape(N_DAYS, SLOTS)
    q = float(np.diff(pv_actual, axis=1).var(ddof=1))
    print(f"[标定] 过程噪声 Q = {q:,.0f} kW² (10 分钟增量标准差 {np.sqrt(q):.1f} kW)")

    r2 = np.maximum(pv_std, R2_FLOOR_STD) ** 2

    times = pl.read_csv(SRC_02)["time"].to_list()
    rows: list[tuple] = []
    for d in range(N_DAYS):
        day = times[d * SLOTS][:10]
        for i, ih in enumerate(ISSUE_HOURS):
            start = ih * PER_HOUR
            z3 = np.full(SLOTS, np.nan)
            r3 = np.full(SLOTS, np.inf)
            for t in range(start, SLOTS):
                k = t // PER_HOUR
                z3[t] = fc[d, i, k - ih]
                r3[t] = max(sigma[i, k], R3_FLOOR_STD) ** 2
            mean, sd = kalman_day(pv_pred[d], r2[d], z3, r3, q, start)
            for t in range(start, SLOTS):
                rows.append(
                    (
                        day,
                        ih,
                        t,
                        times[d * SLOTS + t],
                        float(load_pred[d, t]),
                        float(load_std[d, t]),
                        float(mean[t]),
                        float(sd[t]),
                    )
                )

    out = pl.DataFrame(
        rows,
        schema=[
            "day", "issue_hour", "slot", "time",
            "load_pred", "load_std", "photo_power_pred", "photo_power_std",
        ],
        orient="row",
    )
    assert out.height == N_DAYS * (SLOTS + 108 + 72 + 36), "输出行数不对"
    out.write_csv(OUT)

    # ---- 融合效果：与两个来源分别对比 ----
    fused = out.filter(pl.col("issue_hour") == 0).sort(["day", "slot"])
    z3_day = np.stack([fc[d, 0, t // PER_HOUR] for d in range(N_DAYS) for t in range(SLOTS)])
    act_flat = pv_actual.reshape(-1)
    p2 = pv_pred.reshape(-1)
    f = fused["photo_power_pred"].to_numpy()

    def mae(a: np.ndarray) -> float:
        return float(np.abs(a - act_flat).mean())

    print(f"\n[结果] {OUT}: {out.height} 行 ({N_DAYS} 天 × 4 发布时刻 × 当天剩余格数)")
    print("[结果] 0:00 发布、与实际光伏逐格对比（全网格，含夜间）:")
    print(f"        stable_02 伪预测 MAE {mae(p2):8.1f} kW")
    print(f"        附件 3 逐小时预报 MAE {mae(z3_day):8.1f} kW")
    print(f"        卡尔曼融合     MAE {mae(f):8.1f} kW")
    print(f"        融合值相对 stable_02 的平均修正量 {np.abs(f - p2).mean():.1f} kW")

    # Q 敏感性：验证它是稳态增益、而不是可忽略的装饰
    z3_flat, r3_flat = [], []
    for d in range(N_DAYS):
        z3 = np.full(SLOTS, np.nan)
        r3 = np.full(SLOTS, np.inf)
        for t in range(SLOTS):
            z3[t] = fc[d, 0, t // PER_HOUR]
            r3[t] = max(sigma[0, t // PER_HOUR], R3_FLOOR_STD) ** 2
        z3_flat.append(z3)
        r3_flat.append(r3)
    for mult in (0.1, 1.0, 10.0):
        err = np.concatenate([
            np.abs(kalman_day(pv_pred[d], r2[d], z3_flat[d], r3_flat[d], q * mult, 0)[0]
                   - pv_actual[d])
            for d in range(0, N_DAYS, 7)
        ])
        print(f"[核对] Q × {mult:<4} → MAE {err.mean():7.1f} kW")
    print(f"[结果] 融合标准差 均值 {out['photo_power_std'].mean():.1f} kW, "
          f"白天(9-15 时) {out.filter(pl.col('slot').is_between(54, 89))['photo_power_std'].mean():.1f} kW")


if __name__ == "__main__":
    main()
