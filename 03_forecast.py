"""2026 年 CUMCM C 题 问题 3：把附件 3 的光伏预报并进我们自己的滚动预测。

问题 3 的信息节奏是：0:00 用当时的预报定计划，6:00 / 12:00 / 18:00 各拿到一份新的
光伏预报（附件 3），可以改还没执行的时段。我们自己的 02_forecast.py 每天只在 0:00
发布一次，这份脚本回答的是：**新预报值不值得并进来，并多少**。

输出 03_forecast.csv，按 (day, issue_hour) 分组，每组给出当天剩余格子的分位数：

    day, issue_hour, slot, time,
    load_q16, load, load_q84,                       # 负荷 3 个分位（原样取自 02_forecast）
    photo_power_q05, _q16, _q30, _q70, _q84, _q95, photo_power   # 光伏 7 个分位

不给 (μ, σ)：σ = (q84−q16)/2 只在正态假设下才是标准差，光伏的分布有界、右偏，拿 σ
去拟合等于把正态假设叠进去。消费端见 03_pe_forecast.py / 03_quantile_forecast.py /
03_saa_forecast.py，它们按 (天数, 4, 144) 读成张量后喂给 03_pe.run()。

**负荷不动**：附件 3 只报光伏，负荷没有第二个信息源。当天已实测的那部分负荷当然可以
拿来做日内修正，但实测收益很小——用逐格因果 OLS 量过"今天已测窗口相对近 7 天同窗口的
偏离"能解释多少剩余误差：6:00 赚 2.3 kW、12:00 赚 2.1 kW、18:00 赚 2.0 kW（MAE 的 1.5%
左右）。这个量级不值得为它引入一次日内重训，所以负荷直接取 02_forecast.csv 的 h=1 中位数，
标准差取 (q84 − q16)/2，不做任何修正。

**附件 3 是整点上的点值，不是整小时的平均**。horizon = h 给的是时刻 (发布时刻 + h):00
那一个整点的瞬时出力，仓库早期版本把它当小时均值摊到整小时上，等于整条曲线提前了半小时。
按整点取值核验（334 天全样本，MAE/kW）：

    对整小时均值（早期口径）      308.8      白天 455.7，偏倚 −106.4
    对整点线性插值                138.1      白天 203.8，偏倚   −2.4
    对该小时最后 10 分钟           117.2      白天 172.9，偏倚  −18.6

白天偏倚 −2.4 ≈ 0 是点值的特征：若它真是小时均值，插值到整点反而会引入偏差。

**于是逐格观测要插值**。节点取在整点上（V[m] = horizon m − ih 的值），格心偏移
x = (j + 0.5)/6 ∈ (0, 1)，格值 = V[k] + (V[k+1] − V[k])·x，见 hour_ramp。发布时刻那个整点
不在**本档**的 horizon 里（它从 1 起），但两档发布间隔正好 6 小时，所以它**落在上一档的
horizon = 6 上**（0:00 那档取前一日 18:00，其余取同日上一档），左节点就用它，见
prev_issue_node。只有全年第一天（2025-01-01 的 0:00 那档）真的没有上一档，那 6 格才退化为
V[ih+1] 平推。不做三次样条：光伏日内曲线本就近线性，
实测逐格相对小时均值的偏离只有 1…2 kW，样条只多带振荡。只做零阶保持（早期版本）的代价是
逐格 MAE 361.6 / 407.2 / 281.0 / 17.8（四个发布时刻），插值后降到 201.3 / 200.3 / 106.0 / 17.8。

左节点是否跨档取自上一档，命中"发布时刻所在小时"这 6 格。同一份代码、同一 334 天、同一
预热段，只换这一条规则（融合 MAE/kW）：

    发布 6:00   该小时 83.2 → 66.3    全档 139.6 → 138.7
    发布 12:00  该小时 294.3 → 258.2  全档  87.2 →  84.2
    发布 18:00  该小时 11.3 → 12.2    全档   1.9 →   2.1
    发布 0:00   该小时光伏恒 0，无差别

18:00 那 6 格是唯一变差的，36 格、光伏接近 0，0.15 kW 是噪声量级。平推本身在附件 3 单独
看是 575.7 kW 的误差（6:00 那档），只是被融合里的 z1 抵掉大半，所以全档增益摊到 6/108 格
后就只剩不到 1 kW。

**光伏做逐格反方差融合**。两个来源都是同一个待估量的带噪观测：

    z1_t = 我们自己的 h=1 中位数,        r1_t = 历史逐格 MSE
    z3_t = 附件 3 整点值在 t 处的线性插值, r3_t = σ²(ih, k)

融合就是 m_t = (z1_t/r1_t + z3_t/r3_t) / (1/r1_t + 1/r3_t)，见 fuse_day。

**谁更可靠由历史数据定，不手工设权重**：r1 与 r3 都用**该日之前**的历史残差按扩张窗口
逐日重估。附件 3 的 σ 按 (发布时刻, 目标小时) 分格而不是按 horizon——误差同时取决于目标
落在一天的什么时候，夜间光伏恒为 0、误差也是 0，正午出力大、误差也大，混着汇总会把两种
情形平均掉。全年核对（发布日期之后所有格子，MAE/kW）：

    发布 0:00   融合 130.0   我们自己 151.9   附件 3 206.6
    发布 6:00   融合 138.7   我们自己 201.5   附件 3 180.1
    发布 12:00  融合  84.2   我们自己 147.0   附件 3 105.6
    发布 18:00  融合   2.1   我们自己   1.9   附件 3  15.9

四个发布时刻融合都优于两个来源各自，12:00 最明显（84.2 对 147.0 / 105.6）——那一档附件 3
已经比我们自己准，融合把两者的信息都吃到了。18:00 只剩 36 格、光伏已归零，三者无差别。

**早期版本在融合之上挂了一条随机游走先验**（x_t = x_{t−1} + w，Q 取实际值 10 分钟增量的
方差），想借"发布时刻之前已经实测的格子"改善发布之后的格子。这条路是负收益，已删：
把 Q 逐档调小，融合 MAE 单调变好（0:00 一档：Q×1 = 174.8、Q×0.1 = 413.9、Q×0.01 = 1028.9，
Q → ∞ 即现在 = 130.0），最优就在"先验无信息"这个端点。原因是我们自己的预测误差在时间上
强相关，用随机游走先验去平滑它既压不掉误差、又带来滞后；光伏真值本身光滑，z1 已经把
事情说清楚了。换句话说：Q 存在的唯一理由是搬运实测信息，而实测信息对发布之后的格子
没有净价值。

**输出的分位数不是正态的**：我们自己的光伏分位来自 7 个 LightGBM 分位数回归，右偏、有界、
夜间恒 0，融合只把它们**整体平移**（中心换成融合均值），形状与尺度都不动。用高斯后验标准差
去缩放那套看着更"融合"，实测反而差：白天 [q16, q84] 覆盖率 0.40…0.46，只平移是 0.44…0.52
——光伏误差厚尾，高斯区间按构造就偏窄。融合里因此只剩附件 3 的观测方差这一处高斯假设
（它只给一个点值 + 标定 σ，没有别的可写）。

标定打印里的 σ1 是全格平均（含夜间恒 0 的格子），白天逐格的 r1 才是融合实际用的量。

**信息泄露**：三条硬约束。

  1. 只用 02_forecast.csv 的 h=1 行——发布日即目标日，正是当天 0:00 手上那一份。h=2 是
     前一天发的、更差的版本，这里用不着。
  2. 跨档左节点只取**上一档**的 horizon 6：上一档发布在前，它的预报在发行时刻就已到手，
     没有多看一眼未来。
  3. r1 / r3 的扩张窗口截至**发布日之前**，当期数据不参与定权。已用扰动法核验：把某日
     第 0 / 72 / 108 格之后的实际光伏全部加 5000 kW，**该日 360 行输出一格都不变**，
     更早的日期也不变，只有更晚的日期变（那天的实际值成了它们的历史，本来就该看得到）。

融合去掉随机游走之后不再读任何当期实测，所以约束比早期版本更干净——早期版本还要额外
保证"发布时刻之前的实测只喂到第 6·ih−1 格"。

**覆盖范围**：2025-02-01 ~ 2025-12-31，共 334 天，每天 4 个发布时刻 × 当天剩余格数 =
360 行。02_forecast.csv 从 **2025-01-16** 起，比本窗口早 16 天，那 16 天只喂 calibrate 的
扩张窗口、不进输出（见 OUT_START）：没有它，2025-02-01 的 r1 会落到兜底值
R_FLOOR_STD² = 1.0，等于开窗头几天把附件 3 的权重抬得过高。下游的规划窗口仍是 02-01 起。

03_pe.py / 03_quantile.py 按 365 天断言，读不了这份只有 334 天的表；消费端是另写的三个
脚本（03_pe_forecast.py / 03_quantile_forecast.py / 03_saa_forecast.py），它们自带按
日期对齐的读取器。02_forecast.csv 多出来的那 16 天由 02_pe_forecast.WINDOW_START 裁掉。

**已知局限**：

  - 两个来源按独立观测相加，实际它们共享季节/天气信号，附件 3 的独立信息比假设的少，
    权重偏大。
  - 附件 3 假设无偏（只在 z 上加了零均值噪声）。若它有系统性偏差，融合会把它带进来。
  - 负荷侧完全没有日内修正，6:00 / 12:00 / 18:00 三个时刻的负荷估计与 0:00 相同。
  - **我们自己的光伏区间偏窄**：白天 [q16, q84] 只覆盖 0.50（理想 0.68）。这是 02_forecast
    的分位数本身就窄（全年覆盖率看着接近 0.68，是被夜间恒 0 的格子拉上去的），不是这里
    引入的。要修得在 02 那边做分位重标定，或在 03 里按历史残差的经验分位数重定标。

用法（先跑这一份，再跑下面三个消费端）：

    uv run python 03_forecast.py            # 写 03_forecast.csv
    uv run python 03_pe_forecast.py         # 点估计策略
    uv run python 03_quantile_forecast.py   # 负荷 80% 分位策略
    uv run python 03_saa_forecast.py        # 分阶段随机规划
"""

import numpy as np
import polars as pl

SRC_OWN = "02_forecast.csv"  # 我们自己的滚动预测（问题 2 的 LightGBM）
SRC_03 = "stable_03_long.csv"  # 附件 3：每天 0/6/12/18 发布的未来 24 小时光伏预报
SRC_REAL = "stable_02_combined.csv"  # 附件 2 实际负荷/光伏
OUT = "03_forecast.csv"

SLOTS = 144  # 每天 10 分钟格数
HOURS = 24
PER_HOUR = 6  # 每小时 10 分钟格数
ISSUE_HOURS = (0, 6, 12, 18)  # 附件 3 的发布时刻
N_DAYS = 365

# 输出起点。02_forecast.csv 从 2025-01-16 起，比它早的 16 天只喂 calibrate 的扩张窗口，
# 不进输出——下游的规划窗口一律从 02-01 起，行数与列数都不动。
OUT_START = "2025-02-01"

ZERO_KW = 1e-3  # 低于它就当 0：夜里两个来源都是 1e-9 量级的浮点残渣，留着没意义
R_FLOOR_STD = 1.0  # 观测标准差下限 (kW)：光伏夜间两个来源的标准差都是 0


def lead_mean(x: np.ndarray) -> np.ndarray:
    """沿第 0 轴的前缀均值（不含当期）：out[d] = nanmean(x[:d])，d=0 给 NaN。"""
    ok = np.isfinite(x)
    cum = np.nancumsum(np.where(ok, x, 0.0), axis=0)
    cnt = np.cumsum(ok, axis=0)

    def prev(a: np.ndarray) -> np.ndarray:  # 不含当期 = 整体后移一格
        return np.concatenate([np.zeros_like(a[:1]), a[:-1]])

    out = np.full(x.shape, np.nan)
    np.divide(prev(cum), prev(cnt), out=out, where=prev(cnt) > 0)
    return out


def or_cold(x: np.ndarray, cold: float) -> np.ndarray:
    """把扩张窗口里"还没有历史"的 NaN 换成兜底值。"""
    return np.where(np.isfinite(x), x, cold)


X_SUB = (np.arange(PER_HOUR) + 0.5) / PER_HOUR  # 格心相对整点的偏移（小时）


def hour_ramp(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """整点线性插值：把相邻整点 k:00 / (k+1):00 上的两个值摊到该小时 6 个格心的值。

    lo / hi 形状 (...,)，返回 (..., 6)。格心偏移 X_SUB ∈ (0, 1) 是凸组合，所以两个节点
    非负时插值也不会为负，不必再截断。
    """
    return lo[..., None] + (hi - lo)[..., None] * X_SUB


def prev_issue_node(fc3: np.ndarray) -> np.ndarray:
    """上一档发布的 horizon=6 值 = 本档发布整点的出力，返回 (365, 4)。

    两档发布间隔 6 小时，所以上一档的 horizon 6 正好落在本档的发布整点上——本档的 horizon
    从 1 起，拿不到自己那个整点（见模块说明）。把发布时刻的轴展平后整体后移一格，0:00 那档
    自然接到前一日 18:00。全年第一天没有上一档，留 NaN，调用方兜底。
    """
    h6 = fc3.reshape(-1, HOURS)[:, 5]  # horizon 6 → 索引 5
    prev = np.full_like(h6, np.nan)
    prev[1:] = h6[:-1]
    return prev.reshape(fc3.shape[:2])


def load_own() -> tuple[list[str], dict[str, tuple[tuple[float, ...], np.ndarray]]]:
    """读 02_forecast.csv 的 h=1 行。返回 (日期, {序列: (分位表, 分位数组 (K, 天数, 144))})。

    分位表从列名里读（`photo_power_q30` → 0.30），预测端改分位配置不用动这里。
    """
    df = pl.read_csv(SRC_OWN).filter(pl.col("horizon") == 1)
    days = df["day"].unique(maintain_order=True).to_list()
    assert df.height == len(days) * SLOTS, "同一目标日不是恰好 144 行"
    assert (df["slot"].to_numpy().reshape(-1, SLOTS) == np.arange(SLOTS)).all(), "时段不是逐格排列"

    def grid(col: str) -> np.ndarray:
        v = df[col].to_numpy()
        assert np.isfinite(v).all(), f"{col} 含缺失值"
        return v.reshape(-1, SLOTS)

    out = {}
    for name in ("load", "photo_power"):
        cols = {0.50: name}  # 中位数不带分位后缀
        cols.update(
            {int(c.split("_q")[1]) / 100: c for c in df.columns if c.startswith(f"{name}_q")}
        )
        levels = tuple(sorted(cols))
        assert 0.16 in levels and 0.84 in levels, f"{name} 缺 q16 / q84"
        out[name] = (levels, np.stack([grid(cols[lv]) for lv in levels]))
    return days, out


def load_real() -> tuple[list[str], dict[str, np.ndarray]]:
    """读附件 2 实际值，切 (365, 144)。日期取每块首行的时间戳（它落在当天）。"""
    df = pl.read_csv(SRC_REAL)
    assert df.height == N_DAYS * SLOTS, "实际值不是 365 × 144"
    days = df["time"].gather_every(SLOTS).str.slice(0, 10).to_list()
    return days, {c: df[c].to_numpy().reshape(N_DAYS, SLOTS) for c in ("load", "photo_power")}


def load_pv3() -> np.ndarray:
    """读附件 3 长表，返回 (365, 4, 24)，第 2 轴为发布时刻序号，第 3 轴为 horizon−1。"""
    df = pl.read_csv(SRC_03)
    assert df.height == N_DAYS * len(ISSUE_HOURS) * HOURS, "附件 3 长表行数不对"
    days = {d: i for i, d in enumerate(sorted(df["day"].unique().to_list()))}
    issue = {h: i for i, h in enumerate(ISSUE_HOURS)}
    fc = np.zeros((N_DAYS, len(ISSUE_HOURS), HOURS))
    for d, ih, hor, val in zip(
        df["day"].to_list(), df["issue_hour"].to_list(),
        df["horizon"].to_list(), df["photo_power_fc"].to_list(),
    ):
        fc[days[d], issue[ih], hor - 1] = val
    return fc


def calibrate(
    own: np.ndarray, real: np.ndarray, j_of: list[int], fc3: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """三个方差都用**该日之前**的历史做扩张窗口估出，返回 (r1, r3, q)。

    r1[d, t]：我们自己的 h=1 预测在 (天 d, 格 t) 的 MSE —— 这个来源准不准，逐格看，
               白天和夜间的误差量级差得远。
    r3[d, i, k]：附件 3 在 (发布时刻 i, 目标小时 k) 的误差方差 —— 按这个分格而不是按
               horizon，理由见模块说明。量的是**线性插值之后**的逐格误差：附件 3 是整点
               上的点值，融合实际拿到的观测是插值结果，标定口径必须与之一致。
    """
    sq1 = np.full((N_DAYS, SLOTS), np.nan)
    sq1[j_of] = (own - real[j_of]) ** 2
    r1 = or_cold(lead_mean(sq1), R_FLOOR_STD**2)

    real_s = real.reshape(N_DAYS, HOURS, PER_HOUR)
    prev = prev_issue_node(fc3)  # 整点 k:00 在 k = ih 时取自上一档
    sq3 = np.full((N_DAYS, len(ISSUE_HOURS), HOURS), np.nan)
    for i, ih in enumerate(ISSUE_HOURS):
        for k in range(ih, HOURS):  # 目标落在发布之前的小时没有预报，留 NaN
            hi = fc3[:, i, k - ih]  # 整点 (k+1):00 的值
            # 整点 k:00：k > ih 取本档的 horizon，k = ih 只能取上一档的 horizon 6
            lo = fc3[:, i, k - ih - 1] if k > ih else (
                np.where(np.isfinite(prev[:, i]), prev[:, i], hi)
            )
            sq3[:, i, k] = ((hour_ramp(lo, hi) - real_s[:, k]) ** 2).mean(axis=1)
    # 夜间小时两个来源都是恒定的 0，残差也是 0；发布时刻之前的格子永远没有预报（留 NaN，
    # 用不到，不必兜底）
    r3 = or_cold(lead_mean(sq3), 0.0)
    for i, ih in enumerate(ISSUE_HOURS):
        assert np.isfinite(sq3[:, i, ih:]).all(), "附件 3 在发布之后的小时有缺格"

    return r1, r3


def fuse_day(own: np.ndarray, r1: np.ndarray, ext: np.ndarray, r3: np.ndarray) -> np.ndarray:
    """逐格反方差加权融合，返回 (144,) 的融合出力。

        m_t = (z1_t/r1_t + z3_t/r3_t) / (1/r1_t + 1/r3_t)

    这就是"两个条件独立的高斯观测、对同一个待估量"的极大似然解，也就是卡尔曼更新走到
    **先验无信息**那一端的结果：$P \\to \\infty$ 时后验只由观测决定。

    早期版本在这里挂了一条随机游走先验（x_t = x_{t−1} + w，Q 取实际值 10 分钟增量的方差），
    想借此把"发布时刻之前已经实测的格子"灌进状态。实测这条路是负收益：把 Q 逐档调小，
    融合 MAE 单调变好（0:00 的一档：Q×1 = 174.8、Q×0.1 = 413.9、Q×0.01 = 1028.9，
    而 Q → ∞ 即本函数 = 130.0），最优就在"先验无信息"这个端点上。原因是我们的预测误差
    在时间上强相关，用随机游走先验去平滑它既压不掉误差、又带来滞后（Q 小时状态被钉死在
    起始值上）；光伏真值本身是光滑的，z1 已经把事情说清楚了。

    只输出均值：后验方差是高斯假设下的东西，光伏误差右偏、有厚尾，拿它当分位数的尺度
    实测会低估覆盖率，所以分布形状交给我们自己的分位数（见 main）。
    """
    w1 = 1.0 / np.maximum(r1, R_FLOOR_STD**2)
    ok = np.isfinite(ext) & np.isfinite(r3)
    w3 = np.where(ok, 1.0 / np.maximum(np.where(ok, r3, 1.0), R_FLOOR_STD**2), 0.0)
    z3 = np.where(ok, ext, 0.0)  # 附件 3 没有预报的格子只有我们自己这一条观测
    return np.maximum((w1 * own + w3 * z3) / (w1 + w3), 0.0)


def main() -> None:
    own_days, own = load_own()
    real_days, real = load_real()
    fc3 = load_pv3()
    index = {d: i for i, d in enumerate(real_days)}
    j_of = [index[d] for d in own_days]
    assert all(np.diff(j_of) > 0), "我方预测的日期不在实际值日历里，或不是逐日递增"

    lv_load, q_load = own["load"]
    lv_pv, q_pv = own["photo_power"]
    k50, k16, k84 = (lv_pv.index(x) for x in (0.50, 0.16, 0.84))
    col = lambda name, lv: name if lv == 0.50 else f"{name}_q{round(lv * 100):02d}"

    r1, r3 = calibrate(q_pv[k50], real["photo_power"], j_of, fc3)
    # 跨档左节点：发布整点的出力取自上一档的 horizon 6（见模块说明与 prev_issue_node）
    prev = prev_issue_node(fc3)

    # 打印标定时跳过扩张窗口的冷启动段（r1 从我们自己的预测起始日算起，r3 从头算起）
    n_warm = sum(d < OUT_START for d in own_days)
    warm = slice(j_of[0], None)
    print(f"{SRC_OWN}: {len(own_days)} 天 {own_days[0]} ~ {own_days[-1]}（h=1），"
          f"前 {n_warm} 天只作 r1/r3 扩张窗口的预热，不进输出")
    print(f"[标定] 我们自己的光伏 σ1 ≈ {np.sqrt(r1[j_of]).mean():.0f} kW，"
          f"附件 3 白天 σ3 ≈ {np.sqrt(r3[warm][:, :, 9:15]).mean():.0f} kW")

    schema = ["day", "issue_hour", "slot", "time"]
    schema += [col("load", lv) for lv in lv_load]
    schema += [col("photo_power", lv) for lv in lv_pv]

    rows: list[tuple] = []
    err = {  # 发布时刻 -> [格数, Σ|融合−实际|, Σ|自预测−实际|, Σ|附件3−实际|]
        ih: [0, 0.0, 0.0, 0.0] for ih in ISSUE_HOURS
    }
    lit_err = {  # 同上，但只数白天格子（实际出力 > 0）
        ih: [0, 0.0, 0.0, 0.0] for ih in ISSUE_HOURS
    }
    cover = {ih: [0, 0, 0] for ih in ISSUE_HOURS}  # [在 [q16,q84] 内, > q50, 总数]

    for i_own, (day, j) in enumerate(zip(own_days, j_of)):
        if day < OUT_START:
            continue  # 预热日：已喂进 calibrate 的扩张窗口，不产生输出行
        act = real["photo_power"][j]
        med = q_pv[k50, i_own]
        ext = {ih: np.full(SLOTS, np.nan) for ih in ISSUE_HOURS}
        r3d = {ih: np.full(SLOTS, np.nan) for ih in ISSUE_HOURS}
        for t in range(SLOTS):
            k = t // PER_HOUR
            x = X_SUB[t % PER_HOUR]
            for i, ih in enumerate(ISSUE_HOURS):
                if k >= ih:  # 附件 3 只预报发布时刻之后的小时
                    hi = fc3[j, i, k - ih]  # 整点 (k+1):00 的值
                    # 整点 k:00：k > ih 取本档，k = ih 取上一档的 horizon 6（全年首日兜底）
                    lo = fc3[j, i, k - ih - 1] if k > ih else (
                        prev[j, i] if np.isfinite(prev[j, i]) else hi
                    )
                    ext[ih][t] = lo + (hi - lo) * x
                    r3d[ih][t] = r3[j, i, k]  # 方差（未开方）

        for ih in ISSUE_HOURS:
            start = ih * PER_HOUR
            mean = fuse_day(med, r1[j], ext[ih], r3d[ih])
            mean = np.where(mean < ZERO_KW, 0.0, mean)  # 夜里只剩两个来源的浮点残渣

            # 分位数：我们自己的 7 个分位整体平移 (融合均值 − 中位数)，**形状和尺度都不动**。
            # 光伏的分布本来就不是正态的（有界、右偏、昼夜突变），7 个 LightGBM 分位数把它
            # 描述得比任何参数分布都好，滤波只负责回答"整体偏了多少"。高斯后验标准差那套
            # 缩放看着更"融合"，实测反而更差：后验方差对应的高斯区间在白天只覆盖 0.40…0.46，
            # 而平移不动形状是 0.50（见模块说明）。
            shift = mean - med
            qs = np.maximum(q_pv[:, i_own, :] + shift[None, :], 0.0)
            qs = np.maximum.accumulate(qs, axis=0)  # 截到 0 之后仍要单调

            slots = np.arange(start, SLOTS)
            stamps = (
                np.datetime64(day, "us") + (slots + 1) * np.timedelta64(10, "m")
            ).astype(str)
            rows.extend(
                zip(
                    [day] * len(slots), [ih] * len(slots), slots.tolist(), stamps.tolist(),
                    *[q_load[k, i_own, start:].tolist() for k in range(len(lv_load))],
                    *[qs[k, start:].tolist() for k in range(len(lv_pv))],
                )
            )

            e, c = err[ih], cover[ih]
            a = act[start:]
            lit = a > 0.0  # 夜间真值恒 0，三种来源的误差也都是 0，只统计白天才有区分度
            for acc, msk in ((e, slice(None)), (lit_err[ih], lit)):
                aa = a[msk]
                acc[0] += len(aa)
                acc[1] += np.abs(mean[start:][msk] - aa).sum()
                acc[2] += np.abs(med[start:][msk] - aa).sum()
                acc[3] += np.abs(ext[ih][start:][msk] - aa).sum()
            # 覆盖率同样只在白天格上统计：夜间我们自己的分位数也恒 0，算进去只是把覆盖率
            # 往 1 拉，掩盖白天区间偏窄这件事。
            c[0] += int(((a >= qs[k16, start:]) & (a <= qs[k84, start:]))[lit].sum())
            c[1] += int((a > qs[k50, start:])[lit].sum())
            c[2] += int(lit.sum())

    n_out = len(own_days) - n_warm
    out = pl.DataFrame(rows, schema=schema, orient="row")
    assert out.height == n_out * (SLOTS + 108 + 72 + 36), "输出行数不对"
    vals = out.select(pl.selectors.numeric()).to_numpy()
    assert np.isfinite(vals).all(), "输出含缺失值"
    assert vals.min() >= 0, "输出出现负值"
    for ih in ISSUE_HOURS:  # 同一行内分位数必须单调
        sub = out.filter(pl.col("issue_hour") == ih).select([col("photo_power", lv) for lv in lv_pv])
        assert (np.diff(sub.to_numpy(), axis=1) >= -1e-9).all(), f"{ih}:00 光伏分位数不单调"
    out.write_csv(OUT)

    print(f"\n[结果] {OUT}: {out.height} 行（{n_out} 天 × 4 发布时刻 × 当天剩余格数）")
    print(f"       列：{', '.join(schema)}")
    print("[核对] 光伏在发布时刻之后所有格子的 MAE（kW）、[q16,q84] 覆盖率（理想 0.68）、"
          "P(y > q50)（理想 0.50）：")
    # 未融合的对照量也裁掉预热段，才有可比性（out 只有 02-01 之后）。
    # 融合只平移、不变尺度，所以中位数均值会动、[q16, q84] 半宽不会动。
    own_med = q_pv[k50, n_warm:]
    for ih in ISSUE_HOURS:
        n, fused, raw, ext_e = err[ih]
        ln, lf, lr, le = lit_err[ih]
        inside, above, cnt = cover[ih]
        print(f"  {ih:>2}:00  融合 {fused / n:7.1f}  我们自己 {raw / n:7.1f}  附件 3 {ext_e / n:7.1f}"
              f"  覆盖 {inside / cnt:.3f}  P>q50 {above / cnt:.3f}"
              f"   |白天 融合 {lf / ln:7.1f}  我们自己 {lr / ln:7.1f}  附件 3 {le / ln:7.1f}")
    day_slots = pl.col("slot").is_between(54, 89)  # 9:00—15:00
    fused_hw = out.filter(day_slots).select(
        ((pl.col("photo_power_q84") - pl.col("photo_power_q16")) / 2).mean()
    ).item()
    print(f"[结果] 光伏中位数均值 {out['photo_power'].mean():,.1f} kW"
          f"（未融合 {own_med.mean():,.1f}）；9:00—15:00 的 [q16, q84] 平均半宽 "
          f"融合 {fused_hw:,.1f} kW（未融合 {((q_pv[k84] - q_pv[k16]) / 2)[n_warm:, 54:90].mean():,.1f}，"
          f"只平移、不变尺度）")


if __name__ == "__main__":
    main()
