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

**光伏做卡尔曼融合**。逐格把真值当状态，两个来源都是它的带噪观测：

    z1_t = 我们自己的 h=1 中位数,  r1_t = 历史逐格 MSE
    z3_t = 附件 3 落在 t 所在小时的预报, r3_t = σ²(ih, k)

状态按随机游走演化（x_t = x_{t−1} + w，Q 取实际值 10 分钟增量的方差，都是历史标定），
逐格"预测 p += Q、更新 K = p/(p+r)"。发布时刻之前的格子只喂实测（那时它确实已知），
发布之后喂上面两条——所以每个发布时刻各跑一遍，各自的"已知实测"不同。

**谁更可靠由历史数据定，不手工设权重**：r1 与 r3 都用**该日之前**的历史残差按扩张窗口
逐日重估。附件 3 的 σ 按 (发布时刻, 目标小时) 分格而不是按 horizon——误差同时取决于目标
落在一天的什么时候，夜间光伏恒为 0、误差也是 0，正午出力大、误差也大，混着汇总会把两种
情形平均掉。实测 σ1 ≈ 198 kW、白天 σ3 ≈ 399 kW，于是反方差加权自动把权重压向自己这一侧
（附件 3 的权重 ≈ 0.2），不需要人工调。全年核对（发布日期之后所有格子）：

    发布 0:00   融合 153.4   我们自己 151.9   附件 3 371.2
    发布 6:00   融合 174.9   我们自己 201.5   附件 3 415.4
    发布 12:00  融合 109.8   我们自己 147.0   附件 3 286.2
    发布 18:00  融合   2.1   我们自己   1.9   附件 3  19.4

6:00 与 12:00 的增益来自"发布时刻之前已经实测的那些格子"——光伏的上午与下午强相关，
把实测灌进状态比任何预报都值钱。0:00 没有实测可喂，只剩"我们自己 + 附件 3"两条预报，
两者小幅打平（+1.5 kW，两个来源的误差相关，反方差权重略微高估了附件 3 的独立信息量）。

**输出的分位数不是正态的**：我们自己的光伏分位来自 7 个 LightGBM 分位数回归，右偏、有界、
夜间恒 0，滤波只把它们**整体平移**（中心换成融合均值），形状与尺度都不动。用高斯后验标准差
去缩放那套看着更"融合"，实测反而差：白天 [q16, q84] 覆盖率 0.40…0.46，只平移是 0.44…0.52
——光伏误差厚尾，高斯区间按构造就偏窄。滤波里因此只剩两处高斯假设：附件 3 的观测方差
（它只给一个点值 + 标定 σ，没有别的可写）与状态的随机游走。

标定打印里的 σ1 是全格平均（含夜间恒 0 的格子），白天逐格的 r1 才是滤波实际用的量。

**信息泄露**：三条硬约束。

  1. 只用 02_forecast.csv 的 h=1 行——发布日即目标日，正是当天 0:00 手上那一份。h=2 是
     前一天发的、更差的版本，这里用不着。
  2. 第 ih 次发布的"已知实测"只到第 6·ih−1 格（时间戳 ≤ 发布时刻）；发布时刻之后的实际
     值一格都不进滤波，连标定也不看当期。已用扰动法核验：把某日第 108 格之后的实际光伏
     全部加 5000 kW，该日四个发布时刻的输出一格都不变；改成污染第 72 格之后，只有 18:00
     那一档变（它本来就管得到 72…107 格），前面的档位不受影响。
  3. r1 / r3 / Q 的扩张窗口截至**发布日之前**，当期数据不参与定权。

**覆盖范围**：2025-02-01 ~ 2025-12-31（我们自己的预测从 2 月 1 日起），共 334 天，每天
4 个发布时刻 × 当天剩余格数 = 360 行。03_pe.py / 03_quantile.py 按 365 天断言，读不了
这份只有 334 天的表；消费端是另写的三个脚本（03_pe_forecast.py /
03_quantile_forecast.py / 03_saa_forecast.py），它们自带按日期对齐的读取器。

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

ZERO_KW = 1e-3  # 低于它就当 0：夜里滤波状态是指数收敛到 0，留一堆 1e-9 的浮点残渣没意义
R_ACT_STD = 1.0  # 实测当无噪声真值，留 1 kW 防止"零方差观测"把后验方差压到 0
R_FLOOR_STD = 1.0  # 观测标准差下限 (kW)：光伏夜间两个来源的标准差都是 0
Q_COLD = 200.0**2  # 还没有实际值历史时的过程方差 (kW²/10 分钟)，只用在 1 月 1 日
SIGMA3_COLD = 800.0  # 附件 3 误差标定还没有历史时的兜底标准差 (kW)，只用在 1 月 1 日
DIFFUSE_VAR = 1e12  # 每天起始格的先验方差 (kW²)：每天独立起算，不跨日承接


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
    own: np.ndarray, real: np.ndarray, j_of: list[int], fc3: np.ndarray, act_h: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """三个方差都用**该日之前**的历史做扩张窗口估出，返回 (r1, r3, q)。

    r1[d, t]：我们自己的 h=1 预测在 (天 d, 格 t) 的 MSE —— 这个来源准不准，逐格看，
               白天和夜间的误差量级差得远。
    r3[d, i, k]：附件 3 在 (发布时刻 i, 目标小时 k) 的误差方差 —— 按这个分格而不是按
               horizon，理由见模块说明。
    q[d]：实际光伏 10 分钟增量的方差 —— 决定滤波器稳态增益的过程噪声。Q → 0 时后验
               方差被观测一步步压到 0、增益熄火，状态冻结在起始值上；Q 过大则先验形同虚设。
    """
    sq1 = np.full((N_DAYS, SLOTS), np.nan)
    sq1[j_of] = (own - real[j_of]) ** 2
    r1 = or_cold(lead_mean(sq1), R_FLOOR_STD**2)

    sq3 = np.full((N_DAYS, len(ISSUE_HOURS), HOURS), np.nan)
    for i, ih in enumerate(ISSUE_HOURS):
        for k in range(ih, HOURS):  # 目标落在发布之前的小时没有预报，留 NaN
            sq3[:, i, k] = (fc3[:, i, k - ih] - act_h[:, k]) ** 2
    # 夜间小时两个来源都是恒定的 0，残差也是 0；发布时刻之前的格子永远没有预报（留 NaN，
    # 用不到，不必兜底）
    r3 = or_cold(lead_mean(sq3), 0.0)
    for i, ih in enumerate(ISSUE_HOURS):
        assert np.isfinite(sq3[:, i, ih:]).all(), "附件 3 在发布之后的小时有缺格"

    q = or_cold(lead_mean(np.diff(real, axis=1).var(axis=1)), Q_COLD)
    return r1, r3, q


def kalman_day(
    act: np.ndarray,
    own: np.ndarray,
    r1: np.ndarray,
    ext: np.ndarray,
    r3: np.ndarray,
    q: float,
    start: int,
) -> np.ndarray:
    """对一天中 start…143 的格子做标量卡尔曼滤波，返回后验均值 (144,)。

    start 之前只喂实测（第 ih 次发布时，那些格子的实际值已经知道），之后喂我们自己的
    预测与附件 3。初值用扩散先验（方差极大），于是起始格的第一条观测直接把状态接管，
    不必特判；若改成用第一条观测初始化再照常更新，同一条观测会被用两次，后验方差偏小。

    只输出均值：后验方差是高斯假设下的东西，光伏误差右偏、有厚尾，拿它当分位数的尺度
    实测会低估覆盖率，所以分布形状交给我们自己的分位数（见 main）。
    """
    mean = np.full(SLOTS, np.nan)
    m, p = 0.0, DIFFUSE_VAR
    for t in range(SLOTS):
        if t > 0:
            p += q  # 随机游走：先验只失去信息，不引入漂移
        if t < start:
            obs = [(float(act[t]), R_ACT_STD**2)]
        else:
            obs = [(float(own[t]), max(float(r1[t]), R_FLOOR_STD**2))]
            if np.isfinite(ext[t]) and np.isfinite(r3[t]):
                obs.append((float(ext[t]), max(float(r3[t]), R_FLOOR_STD**2)))
        for z, r in obs:  # 各观测条件独立，依次更新，先后顺序不影响后验
            gain = p / (p + r)
            m += gain * (z - m)
            p *= 1 - gain
        if t >= start:
            mean[t] = max(m, 0.0)  # 光伏出力非负
    return mean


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

    act_h = real["photo_power"].reshape(N_DAYS, HOURS, PER_HOUR).mean(axis=2)
    r1, r3, q = calibrate(q_pv[k50], real["photo_power"], j_of, fc3, act_h)

    # 打印标定时跳过扩张窗口的冷启动段（r1 从我们自己的预测起始日算起，r3/q 从头算起）
    warm = slice(j_of[0], None)
    print(f"{SRC_OWN}: {len(own_days)} 天 {own_days[0]} ~ {own_days[-1]}（h=1）")
    print(f"[标定] 我们自己的光伏 σ1 ≈ {np.sqrt(r1[j_of]).mean():.0f} kW，"
          f"附件 3 白天 σ3 ≈ {np.sqrt(r3[warm][:, :, 9:15]).mean():.0f} kW，"
          f"过程噪声 σ_Q ≈ {np.sqrt(q[warm]).mean():.0f} kW/10min")

    schema = ["day", "issue_hour", "slot", "time"]
    schema += [col("load", lv) for lv in lv_load]
    schema += [col("photo_power", lv) for lv in lv_pv]

    rows: list[tuple] = []
    err = {  # 发布时刻 -> [格数, Σ|融合−实际|, Σ|自预测−实际|, Σ|附件3−实际|]
        ih: [0, 0.0, 0.0, 0.0] for ih in ISSUE_HOURS
    }
    cover = {ih: [0, 0, 0] for ih in ISSUE_HOURS}  # [在 [q16,q84] 内, > q50, 总数]

    for i_own, (day, j) in enumerate(zip(own_days, j_of)):
        act = real["photo_power"][j]
        med = q_pv[k50, i_own]
        ext = {ih: np.full(SLOTS, np.nan) for ih in ISSUE_HOURS}
        r3d = {ih: np.full(SLOTS, np.nan) for ih in ISSUE_HOURS}
        for t in range(SLOTS):
            k = t // PER_HOUR
            for i, ih in enumerate(ISSUE_HOURS):
                if k >= ih:  # 附件 3 只预报发布时刻之后的小时
                    ext[ih][t] = fc3[j, i, k - ih]
                    r3d[ih][t] = r3[j, i, k]  # 方差（未开方）

        for ih in ISSUE_HOURS:
            start = ih * PER_HOUR
            mean = kalman_day(act, med, r1[j], ext[ih], r3d[ih], q[j], start)
            mean = np.where(mean < ZERO_KW, 0.0, mean)  # 夜里状态是指数收敛到 0 的浮点残渣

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
            e[0] += len(a)
            e[1] += np.abs(mean[start:] - a).sum()
            e[2] += np.abs(med[start:] - a).sum()
            e[3] += np.abs(ext[ih][start:] - a).sum()
            # 覆盖率只在实际出力为正的白天格上统计：夜间真值恒 0、我们自己的分位数也恒 0，
            # 算进去只是把覆盖率往 1 拉，掩盖白天区间偏窄这件事。
            lit = a > 0.0
            c[0] += int(((a >= qs[k16, start:]) & (a <= qs[k84, start:]))[lit].sum())
            c[1] += int((a > qs[k50, start:])[lit].sum())
            c[2] += int(lit.sum())

    out = pl.DataFrame(rows, schema=schema, orient="row")
    assert out.height == len(own_days) * (SLOTS + 108 + 72 + 36), "输出行数不对"
    vals = out.select(pl.selectors.numeric()).to_numpy()
    assert np.isfinite(vals).all(), "输出含缺失值"
    assert vals.min() >= 0, "输出出现负值"
    for ih in ISSUE_HOURS:  # 同一行内分位数必须单调
        sub = out.filter(pl.col("issue_hour") == ih).select([col("photo_power", lv) for lv in lv_pv])
        assert (np.diff(sub.to_numpy(), axis=1) >= -1e-9).all(), f"{ih}:00 光伏分位数不单调"
    out.write_csv(OUT)

    print(f"\n[结果] {OUT}: {out.height} 行（{len(own_days)} 天 × 4 发布时刻 × 当天剩余格数）")
    print(f"       列：{', '.join(schema)}")
    print("[核对] 光伏在发布时刻之后所有格子的 MAE（kW）、[q16,q84] 覆盖率（理想 0.68）、"
          "P(y > q50)（理想 0.50）：")
    own_med = q_pv[k50]
    for ih in ISSUE_HOURS:
        n, fused, raw, ext_e = err[ih]
        inside, above, cnt = cover[ih]
        print(f"  {ih:>2}:00  融合 {fused / n:7.1f}  我们自己 {raw / n:7.1f}  附件 3 {ext_e / n:7.1f}"
              f"  覆盖 {inside / cnt:.3f}  P>q50 {above / cnt:.3f}")
    day_slots = pl.col("slot").is_between(54, 89)  # 9:00—15:00
    fused_hw = out.filter(day_slots).select(
        ((pl.col("photo_power_q84") - pl.col("photo_power_q16")) / 2).mean()
    ).item()
    print(f"[结果] 光伏中位数均值 {out['photo_power'].mean():,.1f} kW"
          f"（未融合 {own_med.mean():,.1f}）；9:00—15:00 的 [q16, q84] 平均半宽 "
          f"融合 {fused_hw:,.1f} kW（未融合 {((q_pv[k84] - q_pv[k16]) / 2)[:, 54:90].mean():,.1f}，"
          f"只平移、不变尺度）")


if __name__ == "__main__":
    main()
