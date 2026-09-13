"""2026 年 CUMCM C 题 问题 2：用 LightGBM 分位数回归滚动外推负荷与光伏。

输入 stable_02_combined.csv（附件 2 整理出的长表：time / load / photo_power），
输出单一长表 02_forecast.csv，模仿 stable_03_pseudo_pred.csv 的组织方式：

    day, issue_day, horizon, slot, time,
    load, load_q16, load_q84,                       # 负荷 3 个分位
    photo_power, photo_power_q05, _q16, _q30, _q70, _q84, _q95   # 光伏 7 个分位

day 是预测目标日，issue_day 是发布日（= day − horizon），horizon ∈ {1, 2} 是外推步长，
slot 是当天第几个 10 分钟格（0…143），time 是该格终点的时间戳（与输入同格式）。
不带后缀的列是 q50（点预测），其余是分位。

**直接输出分位数而不是 (μ, σ)**：σ = (q84 − q16)/2 只在正态假设下才是标准差，
下游要用别的分布时拿这个 σ 去拟合等于把正态假设叠进去，还丢掉原分位数的信息。
负荷近似正态，三个分位够用；光伏有界、右偏、昼夜突变，用 7 个分位才描述得动尾部。

**日照窗外光伏分位压 0**：日照窗由近 SUN_SMOOTH 天实测首末出力格估计，窗外
（再留 SUN_MARGIN 格余量）所有光伏分位置 0。这是物理约束不是偷看答案——太阳没出来
就没有出力；不加这一条，分位数模型会在夜间给出 q84 ≈ 56 kW 的虚假出力。

做法：

1. 对每个需要分位点各训一个 LightGBM 分位数回归模型（负荷 3 个、光伏 7 个），
   分位单调化后原样输出（中位数即点预测）。
2. **每天重训一次**，同一套权重外推两天：h=1 预测发布日当天，h=2 预测次日。
   起点 2025-01-16，之前 15 天只作训练冷启动（够喂满 lag_14 与 roll_14_*）。
   下游的规划窗口仍从 2025-02-01 起，由 02_pe_forecast.WINDOW_START 裁掉多出来的 16 天；
   多跑这 16 天是为了让 03_forecast.py 的 r1 / r3 扩张窗口在 02-01 那天就已经有历史。
   于是每个目标日会出现两行——
   自己发布的 h=1 与前一天发布的 h=2，后者更差，正是不确定性的来源。
3. h=2 的特征不偷看发布日结束后的实际值：h=1 的预测值写回历史缓冲，供 h=2 的滞后、
   滑动统计、相似日样本使用，所以这是真正的外推两天。
4. 光伏另加日照窗相位：由近 SUN_SMOOTH 天实测日出/日落格推出当天的日照窗，把窗内
   位置归一化到 [0, 1] 后取半周期正弦（白天钟形）与余弦（窗内单调）。24 小时整周期
   的 sin_time/cos_time 对只在白天非零的光伏几乎无分辨力，这才是它的日内先验。
5. 训练样本的特征一律用实际值喂出来（发布当天之前的历史都是已知实际值），
   与 h=1 的预测口径一致。训练集是**截至发布日的全部历史**，不设滑动窗口——
   更长的样本量比"只看近期"更值钱。若日后发现远期季节干扰，再在 train_rows 上
   加一个窗口即可。

用法（各发布日互相独立，因此可以按日分片并行，见 02_forecast.slurm）：

    uv run python 02_forecast.py              # 单进程全量，直接写 02_forecast.csv
    uv run python 02_forecast.py <i> <n>      # 只跑第 i 个分片（0 ≤ i < n），写 part 文件
    uv run python 02_forecast.py merge        # 合并全部分片 → 02_forecast.csv
"""

import datetime as dt
import glob
import os
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

SRC = "stable_02_combined.csv"
OUT_FILE = "02_forecast.csv"

SLOTS = 144  # 每天时段数，10 分钟一个
START = dt.date(2025, 1, 16)  # 预测起始日；下游窗口从 02-01 起，见模块说明
HORIZONS = (1, 2)  # 每次发布外推的天数
K_SIM = 3  # 相似日取前 K 个
WEEKEND_PENALTY = 30.0  # 相似日检索中工作日/周末不一致的惩罚（天）
LAGS = (1, 2, 3, 7, 14)  # 同型日滞后天数
ROLL_WINDOWS = (7, 14)  # 同型日滑动均值/标准差窗口
DAY_WINDOWS = (1, 3, 7)  # 近几日全天统计窗口，给模型当前负荷/出力水平的背景
# 负荷近似正态，三个分位够用；光伏有界、右偏、昼夜突变，给密集结点才描述得动尾部。
LOAD_QUANTILES = (0.16, 0.50, 0.84)
PV_QUANTILES = (0.05, 0.16, 0.30, 0.50, 0.70, 0.84, 0.95)

SUN_THRESHOLD = 20.0  # 光伏低于它算"没出力" (kW)
SUN_SMOOTH = 14  # 日照窗取近多少天的实测起止格均值
SUN_MARGIN = 6  # 日照窗两端各留 1 小时余量，窗外才把光伏分位压到 0

BASE_FEATURES = (
    *(f"lag_{lag}" for lag in LAGS),
    *(f"roll_{stat}_{w}" for w in ROLL_WINDOWS for stat in ("mean", "std")),
    *(f"day_{stat}_{w}" for w in DAY_WINDOWS for stat in ("mean", "std", "max")),
    "sim_mean",
    "sim_std",
    "month",
    "day",
    "dayofweek",
    "dayofyear",
    "is_weekend",
    "time_index",
    "hour",
    "minute",
    "sin_time",
    "cos_time",
    "sin_week",
    "cos_week",
    "season_sin",
    "season_cos",
)

# 光伏专用：sin_time/cos_time 是 24 小时整周期的，对只在白天非零的光伏分辨力很低。
# 换成把**日照窗**（实测日出到日落）归一化到 [0, 1] 的相位，再取半周期正弦/余弦：
# solar_sin 是白天的钟形（夜间恒 0），solar_cos 在窗内单调，用来给正午前后定位。
SOLAR_FEATURES = ("sun_phase", "solar_sin", "solar_cos")


def feature_names(solar: bool) -> tuple[str, ...]:
    return BASE_FEATURES + (SOLAR_FEATURES if solar else ())


def quantile_levels(solar: bool) -> tuple[float, ...]:
    return PV_QUANTILES if solar else LOAD_QUANTILES

# LightGBM 原生接口（lgb.train），不经 lightgbm.sklearn——那条路要装 scikit-learn。
PARAMS = {
    "objective": "quantile",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 10,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    # 分片并行时每个作业只分到 1 个核，必须在 02_forecast.slurm 里设 LGBM_THREADS=1，
    # 否则每个作业都开满核，互相抢 CPU。
    "num_threads": int(os.environ.get("LGBM_THREADS", "-1")),
    "verbose": -1,
    "seed": 42,
}

# 提升轮数与学习率**按序列分开**，因为两者的最优值不同。
#
# 光伏欠拟合最明显：分位数目标的梯度是常数幅值，收敛远慢于 L2，100 轮根本没到位。
# 中午时段尤其吃亏——滞后特征对正午出力几乎零相关（corr ≈ 0），模型只能靠季节水平，
# 欠拟合的表现就是把预测压向近期观测水平，而不是该有的条件分位。
# 后果是 8—9 月正午系统性偏低：偏置 −163 kW，P(y > q50) = 0.59（理想 0.50），
# [q16, q84] 覆盖率 0.59（理想 0.68）。改成 lr 0.10 × 300 轮后：
# 偏置 −11 kW，P(y > q50) = 0.50，覆盖 0.50→仍在合理区间。单次训练时长约 3 倍。
#
# 负荷反过来：100 轮时 [q16, q84] 覆盖 0.700，加到 300 轮跌到 0.553，点预测 RMSE 不变。
# 更多轮数让负荷的分位模型过度自信，区间收窄，下游 SAA 要吃亏。所以负荷维持原样。
LOAD_ROUNDS, LOAD_PARAMS = 100, {}
PV_ROUNDS, PV_PARAMS = 300, {"learning_rate": 0.10}

SLOT_INDEX = np.arange(SLOTS, dtype=float)


def load_grids(path: str = SRC) -> tuple[list[dt.date], np.ndarray, np.ndarray]:
    """读长表并切成 (天数, 144) 矩阵。返回 (日期列表, 负荷, 光伏)。

    文件按天、按时段顺序写出，故按 144 直接切块；不能用时间戳的日历日分组，
    当天最后一个时段的终点已落在次日 0:00。
    """
    df = pl.read_csv(path)
    assert df.height % SLOTS == 0, "行数不是 144 的整数倍"
    n_days = df.height // SLOTS

    days = [
        dt.date.fromisoformat(s)
        for s in df["time"].gather_every(SLOTS).str.slice(0, 10)
    ]
    assert days == sorted(set(days)), "日期不是逐日递增的"

    def grid(col: str) -> np.ndarray:
        values = df[col].to_numpy().reshape(n_days, SLOTS)
        assert np.isfinite(values).all(), f"{col} 含缺失值"
        return values

    return days, grid("load"), grid("photo_power")


def similar_day_features(
    work: np.ndarray, days: list[dt.date], i: int
) -> tuple[np.ndarray, np.ndarray]:
    """第 i 天的相似日统计：此前 K 个最相似日的同时段均值和标准差。

    相似度 = 年积日的环形距离 + 工作日/周末不一致的固定惩罚。样本取自 work，
    因此已经被预测过的日子贡献的是预测值。
    """
    doy = np.array([d.timetuple().tm_yday for d in days[:i]], dtype=float)
    weekend = np.array([d.weekday() >= 5 for d in days[:i]])
    diff = np.abs(doy - days[i].timetuple().tm_yday)
    distance = np.minimum(diff, 365.25 - diff) + np.where(
        weekend == (days[i].weekday() >= 5), 0.0, WEEKEND_PENALTY
    )
    seg = work[np.argsort(distance, kind="stable")[:K_SIM]]
    std = seg.std(axis=0, ddof=1) if len(seg) > 1 else np.zeros(SLOTS)
    return seg.mean(axis=0), std


def sun_window(work: np.ndarray, i: int) -> tuple[float, float]:
    """第 i 天的日照窗（起止格序号）：近 SUN_SMOOTH 天实测日出/日落格的均值。

    只看第 i 天之前的数据；样本不足时退回全天，等于说"这一天没有日照窗信息"。
    """
    lit = [np.flatnonzero(work[j] > SUN_THRESHOLD) for j in range(max(0, i - SUN_SMOOTH), i)]
    lit = [idx for idx in lit if len(idx) >= 2]
    if not lit:
        return 0.0, float(SLOTS)
    return float(np.mean([idx[0] for idx in lit])), float(np.mean([idx[-1] for idx in lit]))


def day_features(
    work: np.ndarray, days: list[dt.date], i: int, solar: bool = False
) -> np.ndarray:
    """第 i 天的特征行，形状 (SLOTS, 特征数)。只读 work[:i]，因果。

    work 中已被预测的位置是预测值，已过去且未预测的位置是实际值。solar=True 时
    附加日照窗相位特征（光伏专用）。
    """
    d = days[i]
    doy, dow = d.timetuple().tm_yday, d.weekday()
    feats: dict[str, np.ndarray] = {}

    for lag in LAGS:
        feats[f"lag_{lag}"] = work[i - lag] if i >= lag else np.full(SLOTS, np.nan)

    for w in ROLL_WINDOWS:
        seg = work[max(0, i - w) : i]
        feats[f"roll_mean_{w}"] = seg.mean(axis=0) if len(seg) else np.full(SLOTS, np.nan)
        feats[f"roll_std_{w}"] = seg.std(axis=0, ddof=1) if len(seg) > 1 else np.zeros(SLOTS)

    for w in DAY_WINDOWS:
        seg = work[max(0, i - w) : i]  # (≤w, 144)，整天一起统计
        if len(seg):
            feats[f"day_mean_{w}"] = np.full(SLOTS, seg.mean())
            feats[f"day_std_{w}"] = np.full(SLOTS, seg.std(ddof=1) if len(seg) > 1 else 0.0)
            feats[f"day_max_{w}"] = np.full(SLOTS, seg.max())

    feats["sim_mean"], feats["sim_std"] = similar_day_features(work, days, i)

    feats.update(
        {
            "month": np.full(SLOTS, d.month, dtype=float),
            "day": np.full(SLOTS, d.day, dtype=float),
            "dayofweek": np.full(SLOTS, dow, dtype=float),
            "dayofyear": np.full(SLOTS, doy, dtype=float),
            "is_weekend": np.full(SLOTS, float(dow >= 5)),
            "time_index": SLOT_INDEX,
            "hour": (SLOT_INDEX * 10) // 60,
            "minute": (SLOT_INDEX * 10) % 60,
            "sin_time": np.sin(2 * np.pi * SLOT_INDEX / SLOTS),
            "cos_time": np.cos(2 * np.pi * SLOT_INDEX / SLOTS),
            "sin_week": np.full(SLOTS, np.sin(2 * np.pi * dow / 7)),
            "cos_week": np.full(SLOTS, np.cos(2 * np.pi * dow / 7)),
            "season_sin": np.full(SLOTS, np.sin(2 * np.pi * (doy - 80) / 365.25)),
            "season_cos": np.full(SLOTS, np.cos(2 * np.pi * (doy - 80) / 365.25)),
        }
    )
    if solar:
        rise, setting = sun_window(work, i)
        phase = np.clip((SLOT_INDEX - rise) / max(setting - rise, 1.0), 0.0, 1.0)
        feats["sun_phase"] = phase
        feats["solar_sin"] = np.sin(np.pi * phase)
        feats["solar_cos"] = np.cos(np.pi * phase)

    names = feature_names(solar)
    assert set(feats) == set(names), "特征名与 feature_names() 不一致"
    return np.column_stack([feats[k] for k in names])


def quantiles(boosters: dict[float, lgb.Booster], X: np.ndarray) -> np.ndarray:
    """预测并单调化各分位，返回 (分位个数, n)，负值截到 0。

    输出保留分位数本身而不是换算成 (μ, σ)：σ = (q84−q16)/2 只在正态假设下才是标准差，
    下游若要拟合别的分布（如光伏的有界右偏用 Beta），拿 σ 去拟合等于把正态假设叠进去。
    需要 σ 的地方由 (q84−q16)/2 现算即可。
    """
    preds = np.sort(np.vstack([b.predict(X) for b in boosters.values()]), axis=0)
    return np.maximum(preds, 0.0)


def rolling_forecast(
    values: np.ndarray, days: list[dt.date], start: int, keep=None, solar: bool = False
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """逐日重训、每次外推 HORIZONS 天。

    keep 只保留部分发布日（分片并行用），缺省全跑。各发布日互不依赖——训练只读
    发布日之前的实际值，h=2 的缓冲在同一次迭代内建好又复原——所以分片不改变结果。

    返回 {horizon: (期望, 标准差)}，两个矩阵都是 (天数, 144)，按目标日索引；
    horizon 超出数据范围的位置留 NaN。
    """
    n = len(days)
    levels = quantile_levels(solar)
    y = values.ravel()
    work = values.copy()  # h=2 的特征缓冲：发布日的实际值临时换成 h=1 的预测值
    X = np.full((n * SLOTS, len(feature_names(solar))), np.nan)
    out = {h: np.full((len(levels), n * SLOTS), np.nan) for h in HORIZONS}
    issue = {i for i in range(start, n) if keep is None or keep(i)}
    assert issue, "该分片没有分到任何发布日"
    progress = 0

    for i in range(max(LAGS), max(issue) + 1):  # 前 max(LAGS) 天算不出滞后特征
        X[i * SLOTS : (i + 1) * SLOTS] = day_features(values, days, i, solar)
        if i not in issue:
            continue

        train_rows = np.arange(i * SLOTS)  # 截至发布日的全部历史
        train_rows = train_rows[~np.isnan(X[train_rows]).any(axis=1)]
        assert train_rows.size > 0, f"{days[i]} 没有可用训练样本"
        data = lgb.Dataset(X[train_rows], label=y[train_rows], free_raw_data=True)
        params = {**PARAMS, **(PV_PARAMS if solar else LOAD_PARAMS)}
        rounds = PV_ROUNDS if solar else LOAD_ROUNDS
        boosters = {
            q: lgb.train({**params, "alpha": q}, data, num_boost_round=rounds)
            for q in levels
        }
        mid = levels.index(0.50)

        def predict_rows(feature_rows: np.ndarray, day: int) -> np.ndarray:
            q = quantiles(boosters, feature_rows)
            if solar:  # 日照窗外光伏恒为 0：物理约束，不是从当天实际值来的
                rise, setting = sun_window(values, day)
                outside = (SLOT_INDEX < rise - SUN_MARGIN) | (SLOT_INDEX > setting + SUN_MARGIN)
                q[:, outside] = 0.0
            return q

        rows = slice(i * SLOTS, (i + 1) * SLOTS)
        assert not np.isnan(X[rows]).any(), f"{days[i]} 的预测特征含缺失值"
        out[1][:, rows] = predict_rows(X[rows], i)

        if i + 1 < n:
            work[i] = out[1][mid, rows]  # 用 h=1 的中位数顶替发布日实际值
            X_next = day_features(work, days, i + 1, solar)
            work[i] = values[i]
            assert not np.isnan(X_next).any(), f"{days[i + 1]} 的外推特征含缺失值"
            rows_next = slice((i + 1) * SLOTS, (i + 2) * SLOTS)
            out[2][:, rows_next] = predict_rows(X_next, i + 1)

        progress += 1
        if progress % 10 == 0:
            print(f"  已发布至 {days[i]}（第 {progress}/{len(issue)} 天）")

    return {h: q.reshape(len(levels), n, SLOTS) for h, q in out.items()}


def slot_stamps(days: list[dt.date]) -> np.ndarray:
    """时段终点时间戳：第 i 格结束于当天 (i+1)×10 分钟，与 stable_02_combined.csv 一致。"""
    offsets = np.arange(1, SLOTS + 1) * np.timedelta64(10, "m")
    return np.concatenate([np.datetime64(d.isoformat(), "us") + offsets for d in days])


def write_long(
    path: str,
    days: list[dt.date],
    start: int,
    forecasts: dict[str, dict[int, np.ndarray]],
    keep=None,
) -> None:
    """按 stable_03_pseudo_pred.csv 的组织方式写单表：一次发布一天 144 行，带步长。"""
    issues = [  # (发布日序号, 步长)：h=1 全部发布日都有，h=2 末次发布外推越界
        (i, h)
        for i in range(start, len(days))
        if keep is None or keep(i)
        for h in HORIZONS
        if i + h <= len(days)  # 目标日 = 发布日 + h − 1 必须落在数据范围内
    ]
    target = [days[i + h - 1] for i, h in issues]

    def concat(name: str, level: float) -> np.ndarray:
        key = quantile_levels(name == "photo_power").index(level)
        return np.concatenate([forecasts[name][h][key][i + h - 1].ravel() for i, h in issues])

    columns = {
        "day": np.repeat(np.array([d.isoformat() for d in target]), SLOTS),
        "issue_day": np.repeat(np.array([days[i].isoformat() for i, _ in issues]), SLOTS),
        "horizon": np.repeat(np.array([h for _, h in issues]), SLOTS),
        "slot": np.tile(np.arange(SLOTS), len(issues)),
        "time": slot_stamps(target),
    }
    for name in ("load", "photo_power"):
        for level in quantile_levels(name == "photo_power"):
            # 中位数就叫 load / photo_power，其余带分位后缀
            label = name if level == 0.50 else f"{name}_q{round(level * 100):02d}"
            columns[label] = concat(name, level)
    pl.DataFrame(columns).write_csv(path)
    print(f"  {path}: {len(issues)} 次发布 × {SLOTS} 格 = {len(issues) * SLOTS} 行")


def report(
    name: str,
    values: np.ndarray,
    days: list[dt.date],
    start: int,
    forecasts: dict[int, np.ndarray],
    keep=None,
) -> None:
    """分步长打印 RMSE、惯性基准与偏置，用于核对外推质量。"""
    n = len(days)
    levels = quantile_levels(name == "photo_power")
    q16_key, mid, q84_key = (levels.index(x) for x in (0.16, 0.50, 0.84))
    for h in HORIZONS:
        rows = (  # 目标日序号 = 发布日 + h - 1，h=2 的矩阵按目标日索引
            np.array([i for i in range(start, n - h + 1) if keep is None or keep(i)]) + h - 1
        )
        if rows.size == 0:  # 该分片没有这个步长的预测
            continue
        q = forecasts[h]
        q16, est, q84 = q[q16_key, rows], q[mid, rows], q[q84_key, rows]
        real = values[rows]
        rmse = float(np.sqrt(((est - real) ** 2).mean()))
        inertia = float(np.sqrt(((values[rows - h] - real) ** 2).mean()))
        cover = float(((real >= q16) & (real <= q84)).mean())
        print(
            f"  {name} h={h}：RMSE {rmse:.1f} kW（{h} 日前惯性 {inertia:.1f} kW），"
            f"偏置 {(est - real).mean():+.1f} kW，[q16, q84] 覆盖率 {cover:.3f}（理想 0.68），"
            f"平均半宽 {((q84 - q16) / 2).mean():.1f} kW"
        )


def part_path(task: int) -> str:
    return f"02_forecast_part_{task:02d}.csv"


def merge_parts(path: str = OUT_FILE) -> None:
    """把各分片拼成一张表。分片按发布日互斥划分，故拼接即并集，排序后与原顺序一致。"""
    parts = sorted(glob.glob("02_forecast_part_*.csv"))
    assert parts, "没有找到分片文件 02_forecast_part_*.csv"
    frame = pl.concat([pl.read_csv(p) for p in parts])
    keys = ["day", "issue_day", "horizon", "slot"]
    assert frame.height == frame.unique(keys).height, "分片之间有重叠行，检查分片数是否一致"
    frame.sort(["issue_day", "horizon", "slot"]).write_csv(path)
    print(f"{path}: {frame.height} 行，来自 {len(parts)} 个分片（可删：rm 02_forecast_part_*.csv）")


def main() -> None:
    args = sys.argv[1:]
    if args == ["merge"]:
        merge_parts()
        return
    assert len(args) in (0, 2), "用法：02_forecast.py [<分片号> <分片数> | merge]"
    if args:
        task, n_chunks = int(args[0]), int(args[1])
    else:
        task, n_chunks = None, 0  # 全量模式不用分片数

    days, load, pv = load_grids()
    start = next(i for i, d in enumerate(days) if d >= START)

    if task is None:
        keep, out = None, OUT_FILE
        where = "全量"
    else:
        assert 0 <= task < n_chunks, f"分片号 {task} 超出 0…{n_chunks - 1}"
        keep = lambda i: (i - start) % n_chunks == task  # 交错切分：晚期的发布日更慢
        out = part_path(task)
        where = f"分片 {task}/{n_chunks}"

    print(
        f"{SRC}: {len(days)} 天 {days[0]} ~ {days[-1]}；外推 {len(days) - start} 天 "
        f"{days[start]} ~ {days[-1]}，每天外推 {HORIZONS} 天，全历史训练 [{where}]"
    )

    results = {}
    for name, values in (("load", load), ("photo_power", pv)):
        solar = name == "photo_power"  # 日照窗相位只对光伏有意义
        forecasts = rolling_forecast(values, days, start, keep, solar)
        issue = np.array([i for i in range(start, len(days)) if keep is None or keep(i)])
        for h, q in forecasts.items():
            rows = issue[issue + h <= len(days)] + h - 1  # 目标日序号
            if rows.size == 0:  # 末次发布的 h=2 外推越界
                continue
            sub = q[:, rows]
            assert np.isfinite(sub).all(), f"{name} h={h} 含缺失值"
            assert sub.min() >= 0, f"{name} h={h} 出现负值"
            assert (sub[0] <= sub[1] + 1e-9).all() and (sub[1] <= sub[2] + 1e-9).all(), \
                f"{name} h={h} 三分位不单调"
        print(f"  {name}: {len(feature_names(solar))} 个特征"
              + ("（含日照窗相位）" if solar else ""))
        report(name, values, days, start, forecasts, keep)
        results[name] = forecasts

    write_long(out, days, start, results, keep)


if __name__ == "__main__":
    main()
