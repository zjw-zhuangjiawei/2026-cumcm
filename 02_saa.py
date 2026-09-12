"""2026 年 CUMCM C 题 问题 2：样本均值近似（SAA）随机规划日前购电计划。

点估计把预测期望当作实际值，分位数把负荷整体上移到 80% 分位——两者都是人为
选定的估计值。SAA 不选估计值，而是直接对预测分布做**两阶段随机规划**：

  - 第一阶段（日前决策，全情景共享）：只有计划购电量 buy_t 必须在看到实际负荷
    之前定死；
  - 第二阶段（情景内补救）：给定 buy_t，情景 s 下的充放电 c_{s,t} / d_{s,t}、
    弃光 cur_{s,t}、储电量 E_{s,t} 与紧急购电 em_{s,t} 各自最优；
  - 目标：第一阶段的计划购电费 + 紧急购电费的**样本均值**。

    min  Σ_t price_t·buy_t·Δ
       + (5/S)·Σ_{s=1}^{S} Σ_t price_t·em_{s,t}
    s.t. em_{s,t} ≥ (load_{s,t} + c_{s,t} − pv_{s,t} − d_{s,t} − buy_t + cur_{s,t})·Δ
         E_{s,t} = E_{s,t-1} + (η c_{s,t} − d_{s,t}/η)Δ,  E_{s,0} = e_init
         1200 ≤ E_{s,t} ≤ 10800,  0 ≤ c_{s,t}, d_{s,t} ≤ 5000
         buy_t ≥ 0,  cur_{s,t} ≥ 0,  em_{s,t} ≥ 0

em_{s,t} 就是情景 s 下的紧急购电量（kWh）。目标中 em 的系数为正，求解器会把
它压到下界，即 em_{s,t} = max(0, 缺口)——无需再写 max。

**为什么储能放进第二阶段**：第一阶段决策是要拿去执行的，而储能不是——模型定死的
只能是"从外网买多少电"，充放电在实际运行中随时按实际值调整（见 02_pe.dispatch_
realized 的逐格反馈规则）。把 c/d 摆在第一阶段，等于假设储能会照一条固定曲线走，
而这条曲线根本不会被执行：模型据此评估出的紧急购电量偏小，买电量随之压得过低。
实测把储能挪进第二阶段后，计划购电从 2237.9 万 kWh 降到 2047.3 万 kWh、弃光从
330.3 万降到 153.2 万 kWh、全年总费用降 19.7 万元。

buy_t 出现在每个情景的平衡式里，所以"多买一点对冲预测误差"直接体现为各情景缺口
同时变小，不必再借弃光变量当垃圾桶。

不写"禁止同时充放电"的 0-1 约束（每情景 144 个），改用 THROUGHPUT_PENALTY 这个极小
的吞吐惩罚消解退化：`chg = dis = δ` 在平衡式里净贡献为 0、只让 SOC 掉 (η−1/η)·δ·Δ，
与"放电 + 弃光"在目标上完全等价，所以 LP 可能返回同充同放的顶点（实测换成 Beta
情景后确实出现过）。惩罚量级 1e-4 元/kWh，相对 5 倍紧急购电电价可忽略，不足以改变
有意义的决策，只把退化解推开。这样模型是纯 LP，单日约 1.3 s、全年（334 天）约 7 min。
模型内部的弃光同理：日末"充电"与"弃光"是同价解，但两者对 buy 与 em 的影响完全相同，
而真正被执行的只有 buy，实际弃光由 dispatch_realized 决定（有盈余先充、充不下才弃）。

情景按**分位数**抽样（预测表给的是 q16 / q50 / q84，不是 σ）：负荷用正态拟合
(q16, q84)，光伏在分位数函数上直接采样（分段线性，上端截到 PV_CAP）。不用 σ 是因为
σ = (q84−q16)/2 只在正态假设下成立，拿它去拟合别的分布等于把正态假设叠进去。
各时段独立抽样（预测序列只给了逐时段的边际分位，未给时段间相关结构）。情景数 S
越大，样本均值的近似越精确，求解也越慢。

分位数策略是两阶段模型的一个手工代理：它用"负荷上移 z_0.8 σ"近似最优对冲。
SAA 直接优化期望总费用，因此无需再猜分位点。

**求解器**：模型用 scipy.sparse 装配成稀疏矩阵，经 highspy 直连 HiGHS——不经 PuLP 的对象
层，也不经 `scipy.optimize.linprog` 的每次重建。变量数 144 + 5·144·S。矩阵结构逐日完全
不变（只有情景值、日初储电量与电价在变），所以模型按 (144, S) 只装配一次、逐日只改右端项
与电价系数，HiGHS 沿用上一次的基热启动。实测 S = 50 单日 2.5 s → 1.3 s，S = 200 单日
70 s → 24 s（每天序列的第一天仍是冷启动，没有热启动可言）。情景数越大，热启动省的越多。

**与 `linprog` 口径的差异**：同一个求解器、同一个模型，逐日目标值一致；热启动的枢轴路径
不同，退化顶点可能落在别处。附件 1 的电价里有重复值（0.4311、0.4333 各出现两次），同价
两个时段之间搬移电量不改变模型目标值，于是 LP 有整片等价最优面。实测全年 334 天里 4 天、
8 个时段落在另一个顶点：计划购电量与弃光量逐位相同，紧急购电 +0.17 kWh（+0.0001%），
全年总购电费 +0.8 元。要锁死顶点得给 buy 加一条按时间递增的 ε 微惩罚（同 THROUGHPUT_
PENALTY 的思路），本轮没加。

求解与评估复用 02_pe.run()，只有单日求解器不同。
"""

import importlib
import os
import time

import highspy
import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.stats import norm

pe = importlib.import_module("02_pe")

N_SCEN = 50  # 每天抽样情景数 S（须为偶数，对偶变量成对使用）
PV_CAP = 10216.0  # 附件 2 光伏出力的实测最大值 (kW)，作分位数采样上界
# 滚动预测支线不用上面的固定值，改用"发行时刻之前的历史最大实际出力 × 系数"：固定值
# 是全年实测极值，而滚动支线的信息集只到发布日，用它是偷看未来。系数 1.1 取的是覆盖
# 实测最大比值（外推端点 / 历史最大出力，03 支线为 1.073）的最小圆整值；它是防护上界，
# 不是装机容量（题目未给），也不参与标定——全年越界 0 格，取值不影响任何结果。
PV_CAP_MARGIN = 1.1

# 储能吞吐的微小惩罚（元/kWh），只为消解退化解：目标里"同充同放"与"放电+弃光"完全等价
# （前者在平衡式中净贡献为 0，只让 SOC 掉 (η−1/η)·δ·Δ），不惩罚的话 LP 可能返回同充同放
# 的顶点，让解不可读。量级 1e-4 元/kWh，相对 5 倍紧急购电电价（约 2 元/kWh）可忽略。
THROUGHPUT_PENALTY = 1e-4
SEED = 20260910  # 固定随机种子，保证结果可复现；可用 SAA_SEED 环境变量覆盖
OUT_FILE = "plan_02_saa.csv"


Z84 = float(norm.ppf(0.84))  # 0.9945


def quantile_sample(u: np.ndarray, levels, values, cap: float = np.inf) -> np.ndarray:
    """分段线性分位数函数求值：把概率 u 映射成分位值。

    levels 是概率结点（升序），values 是形状 (K, ...) 的对应分位，u 的形状须与
    values 去掉首维后一致（即 (...,)）。首段从 (0, 0)
    起（负出力不可能），末段按最后一段的斜率延伸到 u = 1，上端截到 cap。
    **精确复现给定结点**，不引入参数族假设。

    不用两参数 Beta 的理由：只匹配两个分位时上尾无人约束，夜间（q16 = 0、
    q84 ≈ 40 kW）会拟合出 U 形分布，偶尔抽出接近物理上限的值——实测夜间情景均值
    22 kW，比正态截断的 12 kW 还差。分段线性按局部斜率延伸，夜间样本停在几十 kW。
    """
    levels = np.asarray(levels, dtype=float)
    values = np.asarray(values, dtype=float)
    x = np.concatenate(([0.0], levels, [1.0]))
    top = values[-1] + (1.0 - levels[-1]) / (levels[-1] - levels[-2]) * (
        values[-1] - values[-2]
    )
    y = np.concatenate((np.zeros_like(values[:1]), values, top[None]), axis=0)

    u = np.asarray(u, dtype=float)
    q = np.zeros_like(u, dtype=float)
    for k in range(len(x) - 1):
        seg = (u >= x[k]) & (u <= x[k + 1])
        q = np.where(seg, y[k] + (u - x[k]) / (x[k + 1] - x[k]) * (y[k + 1] - y[k]), q)
    return np.clip(q, 0.0, cap)


def rolling_pv_cap(
    issue_days: list[str], margin: float = PV_CAP_MARGIN
) -> np.ndarray:
    """按发行日给出光伏抽样的防护上界：margin × 发行时刻之前的历史最大实际出力。

    发行日 d 的 0:00 还不知道 d 当天的实际出力，所以历史只取**严格早于 d 的整日**，
    与滚动预测的信息集一致。返回形状 (len(issue_days),)，可直接按天索引。
    历史为空（序列首日）时上界为 0，调用方需自行确认该日不在滚动支线的覆盖范围内。
    """
    real = pl.read_csv(pe.REAL_FILE)
    daily = (
        real.with_columns(pl.col("time").str.slice(0, 10).alias("day"))
        .group_by("day")
        .agg(pl.col("photo_power").max())
        .sort("day")
    )
    hist = dict(
        zip(
            daily["day"].to_list(),
            daily["photo_power"].cum_max().shift(1).fill_null(0.0).to_list(),
        )
    )
    missing = sorted({d for d in issue_days if d not in hist})
    assert not missing, f"发行日不在实际出力序列里：{missing[:3]}"
    return margin * np.array([hist[d] for d in issue_days], dtype=float)


def pv_cap_hits(levels, values, caps) -> int:
    """统计末段外推端点越过防护上界的格数。

    为 0 表示上界只起防护作用：分段线性分位数函数在末端结点以上按斜率外推，取值上确界
    就是 u = 1 处的端点，端点不越界则抽样值也不越界，clip 分支从不激活、结果与上界无关。
    caps 按 values 的第 1 维（天）对齐，可广播到 (K, 天, ...) 的任意后缀。
    """
    levels = np.asarray(levels, dtype=float)
    values = np.asarray(values, dtype=float)
    q_lo, q_hi = values[-2], values[-1]
    top = q_hi + (1.0 - levels[-1]) / (levels[-1] - levels[-2]) * (q_hi - q_lo)
    cap = np.asarray(caps, dtype=float).reshape((1,) + np.shape(caps) + (1,) * (top.ndim - 1))
    return int(np.nansum(top > cap))


def sample_scenarios(
    load_q: tuple[tuple[float, ...], np.ndarray],
    pv_q: tuple[tuple[float, ...], np.ndarray],
    n_scen: int,
    seed: int,
    pv_cap: float = PV_CAP,
) -> tuple[np.ndarray, np.ndarray]:
    """按分位数抽 n_scen 组情景，返回 (n_scen, 144) 的负荷与光伏矩阵（kW）。

    load_q / pv_q 都是 (分位表, 分位值矩阵) 二元组，分位值矩阵形状 (K, 144)。

    负荷：正态假设，中心取**中位数 q50**，σ = (q84−q16)/(2 z_0.84)（两侧平均）。
    中位数是模型直接给的点估计，比 (q16+q84)/2 稳；正态假设下两者本应相等，用哪个
    都行，定下来是为了让 02_quantile_pe_forecast.py 用同一对参数。
    光伏：直接对分位数函数采样（见 quantile_sample），上端截到 pv_cap。

    用**对偶变量**降方差：负荷取 z 与 −z，光伏取 u 与 1−u 的分位（情景数须为偶数）。
    """
    assert n_scen % 2 == 0, "情景数须为偶数（对偶变量成对使用）"
    rng = np.random.default_rng(seed)
    half = n_scen // 2

    l_levels, l_values = load_q[0], np.asarray(load_q[1], dtype=float)
    l16, l50, l84 = (l_values[l_levels.index(x)] for x in (0.16, 0.50, 0.84))
    mu_l = l50
    sd_l = np.maximum((l84 - l16) / (2.0 * Z84), 0.0)
    z = rng.standard_normal((half, l_values.shape[-1])) * sd_l
    load = np.clip(mu_l + np.concatenate((z, -z), axis=0), 0.0, None)

    p_levels, p_values = pv_q[0], np.asarray(pv_q[1], dtype=float)
    u = rng.random((half, p_values.shape[-1]))
    pv = np.concatenate(
        (
            quantile_sample(u, p_levels, p_values, pv_cap),
            quantile_sample(1.0 - u, p_levels, p_values, pv_cap),
        ),
        axis=0,
    )
    return load, pv


# 单日模型按 (时段数, 情景数) 缓存：矩阵结构逐日完全一样，逐日变的只有右端项与电价
# 系数，所以只装配一次，之后交给 HiGHS 沿用上一次的基热启动。实测 S = 200 时单日
# 70 s → 24 s，S = 50 时 2.5 s → 1.3 s（第一天仍冷启动）。
_MODELS: dict[tuple[int, int], dict] = {}


def _model(n: int, n_scen: int) -> dict:
    """装配（或取回）(n, n_scen) 的 HiGHS 模型。

    变量按块排列：buy | （每情景）chg | dis | cur | soc | em，约束每情景 2n 行——前 n 行
    是功率平衡（不等式），后 n 行是储电量递推（等式）。逐日会变的三处：
      1. 平衡式右端 DT·(load_s − pv_s)；
      2. 储电量递推在 t = 0 的右端 e_init（其余为 0）；
      3. 目标里 buy 与 em 的系数（问题 4 电价逐日变，问题 2 不变）。
    矩阵本身与变量界一次定死，逐日只改这三处。装配用向量化索引，不再逐情景循环。
    """
    key = (n, n_scen)
    cached = _MODELS.get(key)
    if cached is not None:
        return cached

    s_idx = np.repeat(np.arange(n_scen), n)
    t_idx = np.tile(np.arange(n), n_scen)
    buy = t_idx
    chg = n + s_idx * 4 * n + t_idx
    dis = chg + n
    cur = chg + 2 * n
    soc = chg + 3 * n
    em = n + 4 * n * n_scen + s_idx * n + t_idx
    bal = s_idx * 2 * n + 2 * t_idx  # 功率平衡行
    socrow = bal + 1  # 储电量递推行

    nvar = n + 4 * n * n_scen + n * n_scen
    cost = np.zeros(nvar)  # buy 与 em 的系数逐日由 _set_price 写入
    cost[chg] = cost[dis] = THROUGHPUT_PENALTY * pe.DT  # 吞吐惩罚与电价无关，一次定死
    lower = np.zeros(nvar)
    upper = np.full(nvar, np.inf)
    upper[chg] = pe.P_MAX
    upper[dis] = pe.P_MAX
    lower[soc] = pe.E_MIN
    upper[soc] = pe.E_MAX

    # 平衡式（行 bal）：em 系数为正，求解器会把它压到下界，即
    # em_{s,t} = max(0, (load + chg - pv - dis - buy + cur)·Δ)，无需再写 max。
    # buy 出现在每个情景里，所以"多买一点对冲"直接体现为各情景缺口同时变小。
    rows = [bal, bal, bal, bal, bal, socrow, socrow, socrow, socrow[t_idx > 0]]
    cols = [em, chg, dis, cur, buy, soc, chg, dis, soc[t_idx > 0] - 1]
    vals = [
        np.ones_like(bal, dtype=float),
        np.full(bal.size, -pe.DT),
        np.full(bal.size, pe.DT),
        np.full(bal.size, -pe.DT),
        np.full(bal.size, pe.DT),
        np.ones_like(bal, dtype=float),
        np.full(bal.size, -pe.ETA * pe.DT),
        np.full(bal.size, pe.DT / pe.ETA),
        np.full((t_idx > 0).sum(), -1.0),  # 递推里的 soc_{t-1}
    ]
    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(2 * n * n_scen, nvar),
    ).tocsc()

    row_lower = np.zeros(2 * n * n_scen)
    row_upper = np.full(2 * n * n_scen, np.inf)
    row_upper[socrow] = 0.0  # 递推是等式；t = 0 那行的右端逐日由 _set_rhs 改成 e_init

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_ = nvar
    lp.num_row_ = 2 * n * n_scen
    lp.col_cost_ = cost
    lp.col_lower_ = lower
    lp.col_upper_ = upper
    lp.row_lower_ = row_lower
    lp.row_upper_ = row_upper
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr
    lp.a_matrix_.index_ = A.indices
    lp.a_matrix_.value_ = A.data
    h.passModel(lp)

    # 逐日要改边界的行：全部平衡行 + 每个情景 t = 0 的递推行。按这个顺序预分配缓冲区，
    # 每天只写数组、不做装配。
    t0rows = np.arange(0, 2 * n * n_scen, 2 * n) + 1
    movers = np.concatenate([bal, t0rows]).astype(np.int32)
    model = {
        "h": h,
        "n": n,
        "n_scen": n_scen,
        "nbal": bal.size,
        "movers": movers,
        "lo": np.empty(movers.size),
        "up": np.full(movers.size, np.inf),  # 平衡行上界恒为 +∞，只改 t = 0 递推行的右端
        "em_col": em.astype(np.int32),
        "t_idx": t_idx,
        "price": None,
        "chg": chg,
        "dis": dis,
        "cur": cur,
        "soc": soc,
        "em": em,
    }
    _MODELS[key] = model
    return model


def _set_rhs(m: dict, load_s: np.ndarray, pv_s: np.ndarray, e_init: float) -> None:
    """按当天情景与日初储电量改右端项：平衡行下界、t = 0 递推行的左右端。"""
    lo, up = m["lo"], m["up"]
    lo[: m["nbal"]] = pe.DT * (load_s - pv_s).ravel()
    lo[m["nbal"] :] = up[m["nbal"] :] = e_init
    m["h"].changeRowsBounds(m["movers"].size, m["movers"], lo, up)


def _set_price(m: dict, price: np.ndarray) -> None:
    """改目标里 buy 与 em 的系数。问题 2 电价每天相同，这里直接短路返回。

    只改系数不动结构，之前那个基仍然可行，HiGHS 照样热启动——问题 4 的波动电价靠这条。
    """
    if m["price"] is not None and np.array_equal(m["price"], price):
        return
    n, n_scen = m["n"], m["n_scen"]
    h = m["h"]
    h.changeColsCost(n, np.arange(n, dtype=np.int32), price * pe.DT)
    h.changeColsCost(
        n * n_scen,
        m["em_col"],
        (pe.EMERGENCY_RATIO / n_scen) * price[m["t_idx"]],
    )
    m["price"] = np.array(price, dtype=float)


def solve_day_saa(
    price: np.ndarray,
    load_q: tuple[tuple[float, ...], np.ndarray],
    pv_q: tuple[tuple[float, ...], np.ndarray],
    e_init: float,
    n_scen: int,
    seed: int,
    record: list[float] | None = None,
    pv_cap: float = PV_CAP,
):
    """求解单日两阶段随机规划，返回第一阶段决策。

    第一阶段只有 buy（全情景共享，日前定死）；储能 c/d、弃光 cur、储电量 soc 与
    紧急购电 em 全部逐情景最优。返回 (buy, chg, dis, cur, soc) 以兼容 02_pe.run()，
    但后四者是情景量、没有唯一的日前值，一律填 NaN——实际充放电由 02_pe.dispatch_
    realized 按实际值逐格反馈决定，本模型只负责给 buy 定一个对冲预测误差的量。

    变量按块排列：buy | （每情景）chg | dis | cur | soc | em。矩阵通过 _model() 按
    (n, n_scen) 缓存，逐日只改右端项与电价系数——这个方法本身是可重入的，索引数组全部
    来自缓存，不持有跨天的状态。
    """
    n = len(price)
    load_s, pv_s = sample_scenarios(load_q, pv_q, n_scen, seed, pv_cap)

    m = _model(n, n_scen)
    _set_price(m, np.asarray(price, dtype=float))
    _set_rhs(m, load_s, pv_s, e_init)
    h = m["h"]
    h.run()
    status = h.getModelStatus()
    assert status == highspy.HighsModelStatus.kOptimal, f"求解失败: {status}"

    x = np.asarray(h.getSolution().col_value)
    buy_v = x[:n]

    # ---- 单日解校验 ----
    scenario_chg = x[m["chg"]].reshape(n_scen, n)
    scenario_dis = x[m["dis"]].reshape(n_scen, n)
    scenario_soc = x[m["soc"]].reshape(n_scen, n)
    scenario_cur = x[m["cur"]].reshape(n_scen, n)
    scenario_em = x[m["em"]].reshape(n_scen, n)

    assert (buy_v >= -1e-9).all(), "计划购电为负"
    assert scenario_chg.max() <= pe.P_MAX + 1e-6, "充电功率越界"
    assert scenario_dis.max() <= pe.P_MAX + 1e-6, "放电功率越界"
    assert scenario_soc.min() >= pe.E_MIN - 1e-6, "储电量低于下限"
    assert scenario_soc.max() <= pe.E_MAX + 1e-6, "储电量高于上限"
    assert (scenario_cur >= -1e-9).all() and (scenario_em >= -1e-9).all(), "弃光或紧急购电为负"
    assert (np.minimum(scenario_chg, scenario_dis) < 1e-6).all(), "同一时段同时充放电"
    # 目标中 em 的系数为正，最优解处应恰好等于缺口（即 max(0, ·)），验证模型是紧的
    short = pe.DT * (
        load_s + scenario_chg - pv_s - scenario_dis - buy_v + scenario_cur
    )
    assert np.abs(scenario_em - np.clip(short, 0.0, None)).max() < 1e-3, "紧急购电未取到缺口值"

    # 目标值是模型**自认**的当日费用：计划购电费 + 紧急购电费的样本均值（+ 可忽略的
    # 吞吐惩罚）。它按"储能照情景内最优调度"评估缺口，而实际执行走 02_pe.dispatch_
    # realized 的因果规则，两者必然有差——差额就是模型高估自己储能兜底能力的部分。
    # record 收集逐日的它，供调用方汇总；不传则照旧丢弃。
    if record is not None:
        record.append(float(h.getInfo().objective_function_value))

    nan = np.full(n, np.nan)
    return buy_v, nan, nan, nan, nan


def make_saa_solver(
    load_q_m,
    pv_q_m,
    n_scen: int,
    seed: int,
    record: list[float] | None = None,
    pv_cap_m: np.ndarray | None = None,
):
    """返回 02_pe.run() 所需的单日求解器。

    load_q_m / pv_q_m 都是 (分位表, (K, 天数, 144) 分位值) 二元组；按日序号取当天
    切片，并派生独立随机流。

    record 非空时，按调用顺序累积每天的 LP 目标值（模型自认费用）；调用方在 run()
    之后对它求和，即可得到"模型自认的全年费用"，与实际结算值对照。

    pv_cap_m 是逐日的光伏抽样上界（见 rolling_pv_cap），形状 (天数,)；不传则用固定的
    PV_CAP（伪预测基线，那份数据本来就偷看了当天，上界无妨）。
    """

    def solve(price, load, pv, e_init, day):
        load_q = (load_q_m[0], load_q_m[1][:, day])
        pv_q = (pv_q_m[0], pv_q_m[1][:, day])
        cap = PV_CAP if pv_cap_m is None else float(pv_cap_m[day])
        return solve_day_saa(price, load_q, pv_q, e_init, n_scen, seed + day, record, cap)

    return solve


def main() -> None:
    # Slurm 作业数组用环境变量给每个任务一个独立种子，用于估计 SAA 的抽样误差
    seed = int(os.environ.get("SAA_SEED", SEED))
    n_scen = int(os.environ.get("SAA_N_SCEN", N_SCEN))
    out_file = os.environ.get("SAA_OUT_FILE", OUT_FILE)

    price, ts, load_mu, pv_mu, load_sd, load_real_m, pv_real_m = pe.load_data()
    pv_sd = pl.read_csv(pe.PRED_FILE)["photo_power_std"].to_numpy().reshape(load_mu.shape)
    assert load_sd.min() >= 0 and pv_sd.min() >= 0, "预测标准差出现负值"

    # 伪预测文件只给 (μ, σ)，按正态把它俩换算回 (q16, q50, q84)——这一步是精确的，
    # 没有额外假设：那个文件的标准差本来就是按正态口径算的。
    levels = (0.16, 0.50, 0.84)
    shifts = (-Z84, 0.0, Z84)
    load_q_m = (levels, np.stack([load_mu + k * load_sd for k in shifts]))
    pv_q_m = (levels, np.stack([pv_mu + k * pv_sd for k in shifts]))

    print(f"[SAA] 情景数 S = {n_scen}，随机种子 {seed}，求解器 scipy.optimize.linprog (HiGHS)")
    print(f"[SAA] 负荷情景：正态拟合分位数；光伏情景：Beta 分位数匹配（上界 {PV_CAP:,.0f} kW）")
    solver = make_saa_solver(load_q_m, pv_q_m, n_scen, seed)

    t0 = time.perf_counter()
    pe.run(price, ts, load_mu, pv_mu, load_real_m, pv_real_m, out_file, "SAA", solver=solver)
    print(f"\n[SAA] 全年求解用时 {time.perf_counter() - t0:,.0f} s")


if __name__ == "__main__":
    main()
