"""2026 年 CUMCM C 题 问题 3：分阶段 SAA 随机规划 + 真实预测。

03_pseudo_pred.py 那一支用的是中心 7 天窗口的统计量（偷看当天及之后 3 天），本脚本
换成 03_forecast.py 的真实预测：0:00 那一档是 02_forecast.py 的 LightGBM 滚动外推，
6:00 / 12:00 / 18:00 三档把附件 3 的光伏预报按整点插值并入并做反方差融合。

**为什么问题 3 要用随机规划而不是分位数**：分位数策略只把负荷整体上移 80% 分位，
它用一个手工选定的估计值近似最优对冲；问题 3 的合同结构（多买按 1.5 倍、少买退 50%）
让"多买一点"和"少买一点"的代价不对称，而这个不对称恰恰随发布时刻变化——0:00 时未来
一整天都还是不确定的，18:00 时只剩 6 小时。SAA 直接对预测分布优化期望总费用，不必
猜分位点，也不必为每个阶段手工调估计值。

**逐阶段展开**（与 03_pe.solve_day 同构，只把确定性 LP 换成两阶段随机规划）：

  - 每个阶段的第一阶段决策只有**购电量 buy**（0:00 是计划量，6/12/18 是调整量），
    它必须在看到实际值之前定死，全情景共享；
  - 第二阶段逐情景最优：充放电 c/d、弃光 cur、储电量 E 与紧急购电 em；
  - 目标：0:00 阶段是计划购电费 + 紧急购电费的样本均值；调整阶段是偏差费
    （1.5δ⁺ − 0.5δ⁻，δ⁺ − δ⁻ = buy − buy^plan）+ 紧急购电费的样本均值。

储能仍在第二阶段，理由与 02_saa.py 相同：真正被执行的只有购电量，充放电在实际运行中
按 02_pe.dispatch_realized 的逐格因果规则重定。

**情景在阶段之间是嵌套的**：随机数按整天抽一次、逐阶段切片，于是 6:00 的第 c 号情景与
0:00 的第 c 号情景是同一条天气实现，储电量因此能逐情景跨阶段承接（03_pe.solve_day 里
那是确定性的一个标量）。不嵌套的话，阶段间的 SOC 只能按情景均值传，等于把储能的
对冲能力平均掉。

**不报"模型自认的全年费用"**：02_saa_forecast.py 会把它与实际结算值并列打印，因为 02
每天只有一个阶段的 LP 目标值，含义清楚。问题 3 有 4 个阶段，各阶段目标里的紧急购电费
是对**同一天剩余时段**的期望，逐阶段相加会把前面阶段的期望紧急购电重复计入，得到的数
没有干净的解释，所以这里只按实际值结算。

**求解器**：与 02_saa.py 同一套机制——模型按（窗长，情景数，是否含偏差变量）缓存，逐次调用
只改右端项与电价系数，HiGHS 沿用上一次的基热启动。一天的四个阶段各有一条热启动链（窗长
144/108/72/36），全年 334 天从 930 s 降到 410 s。代价与 02 同源：附件 1 电价有重复值，同价
时段之间搬电量不改变模型目标值，退化顶点可能换一个。实测 35 行 buy_plan 落在另一个等价
顶点（最大 682 kWh），全年总购电费 13 400 263.3 → 13 400 522.9 元（+260 元，2e-5）；只解
stage 0 的"不调整"基线新旧逐位相同，漂移全部来自调整阶段。

求解与评估复用 03_pe.run()，随机种子与情景数沿用 02_saa.py 的 SAA_SEED / SAA_N_SCEN
环境变量，在命令行前加上即可覆盖；默认 S = 50、单一种子 20260910。

**环境变量**（命令行前加上即可覆盖）：

    SAA_SEED/SAA_N_SCEN       随机种子与情景数，默认 20260910 / 50
    SAA_OUT_FILE              带调整那一跑的逐时段结果，默认 plan_03_saa_forecast.csv
    SAA_BASE_OUT_FILE         只执行 0:00 计划那一跑的逐时段结果，默认
                              plan_03_saa_forecast_base.csv
    SAA_PART                  跑哪一段：adjust（只跑带调整）、base（只跑对照）、
                              both（两段都跑并报净收益，默认）

用法：

    uv run python 03_saa_forecast.py
    env SAA_PART=base uv run python 03_saa_forecast.py     # 只重跑对照
"""

import importlib
import os
import time

import highspy
import numpy as np
import scipy.sparse as sp

fpe = importlib.import_module("03_pe_forecast")
pe3 = fpe.pe3
saa = importlib.import_module("02_saa")

Z84 = saa.Z84  # 0.9945，负荷正态拟合与 02_saa.sample_scenarios 共用同一个常数
OUT_FILE = "plan_03_saa_forecast.csv"
# "只执行 0:00 计划"的对照，逐时段结果另写一份：论文表"三种方案的全年总购电费"里
# 那一行要从文件核，不能只留在 stdout 的汇总里
BASE_OUT_FILE = "plan_03_saa_forecast_base.csv"

# 校验用的数值容差。HiGHS 的原始可行性容差是 1e-7，而本模型的量级到 1e4（kWh 口径的
# em、SOC），残差按矩阵范数相对缩放，实测会出现 −8e-8 kWh 这样的越界。用 1e-9 去卡会
# 在量级完全无害的地方误报，所以统一按 1e-6 判——1e-6 kWh 折到一个 10 分钟格是 6e-6 kW。
TOL = 1e-6


def stage_scenarios(z, u, load_q, pv_q, s, pv_cap: float = saa.PV_CAP):
    """把当天抽好的随机数切成第 s 格起的情景，返回 (load, pv) 各 (情景数, n)。

    load_q / pv_q 是**当天该发布时刻**的 (分位表, (K, 144) 分位值)，本函数只用 s 起的
    切片。负荷按正态拟合分位数（中心取中位数 q50，σ = (q84−q16)/(2 z_0.84)），光伏直接
    对分位数函数采样（02_saa.quantile_sample，上端截到 PV_CAP）。两者都用对偶变量降
    方差：负荷取 z 与 −z，光伏取 u 与 1−u（情景数须为偶数）。

    用 σ = (q84−q16)/2 去拟合分布等于把正态假设叠进光伏，所以光伏那里直接用分位数
    函数，不经过 σ。
    """
    levels_l, values_l = load_q
    values_l = values_l[:, s:]
    assert np.isfinite(values_l).all(), f"负荷分位在 {s} 格之后有缺格"
    l16, l50, l84 = (values_l[levels_l.index(x)] for x in (0.16, 0.50, 0.84))
    sd_l = np.maximum((l84 - l16) / (2.0 * Z84), 0.0)
    zs = z[:, s:]
    load = np.clip(l50 + np.concatenate((zs, -zs), axis=0) * sd_l, 0.0, None)

    levels_p, values_p = pv_q
    values_p = values_p[:, s:]
    assert np.isfinite(values_p).all(), f"光伏分位在 {s} 格之后有缺格"
    us = u[:, s:]
    pv = np.concatenate(
        (
            saa.quantile_sample(us, levels_p, values_p, pv_cap),
            saa.quantile_sample(1.0 - us, levels_p, values_p, pv_cap),
        ),
        axis=0,
    )
    return load, pv


# 单阶段模型按 (窗长, 情景数, 是否含偏差变量) 缓存，机制与 02_saa.py 的 _model 相同：
# 结构逐日、逐阶段不变，逐次调用只改右端项与目标系数，HiGHS 沿用上一次的基热启动。
# 一天的四个阶段 → 四个独立的热启动链（窗长 144/108/72/36 各一条）。
_MODELS: dict[tuple[int, int, bool], dict] = {}


def _stage_model(n: int, n_scen: int, dev: bool) -> dict:
    """装配（或取回）窗长 n、情景数 n_scen、是否含偏差变量的阶段模型。

    变量按块排列：buy [| up dn] | （每情景）chg | dis | cur | soc | em，约束每情景 2n 行
    （功率平衡不等式 + 储电量递推等式），dev 时行末再补 n 行偏差定义等式。逐次调用会变的
    只有三类右端：平衡式、每情景 t = 0 的递推（逐情景的初始储电量）、偏差等式（当天计划）。
    """
    key = (n, n_scen, dev)
    cached = _MODELS.get(key)
    if cached is not None:
        return cached

    nfix = n + (2 * n if dev else 0)
    nvar = nfix + 4 * n * n_scen + n * n_scen
    s_idx = np.repeat(np.arange(n_scen), n)
    t_idx = np.tile(np.arange(n), n_scen)
    chg = nfix + s_idx * 4 * n + t_idx
    dis = chg + n
    cur = chg + 2 * n
    soc = chg + 3 * n
    em = nfix + 4 * n * n_scen + s_idx * n + t_idx
    bal = s_idx * 2 * n + 2 * t_idx
    socrow = bal + 1
    nrow = 2 * n * n_scen + (n if dev else 0)

    cost = np.zeros(nvar)  # buy 与偏差量的系数逐次由 _set_stage_price 写入
    cost[chg] = cost[dis] = saa.THROUGHPUT_PENALTY * pe3.DT  # 吞吐惩罚与电价无关，一次定死
    lower = np.zeros(nvar)
    upper = np.full(nvar, np.inf)
    upper[chg] = upper[dis] = pe3.P_MAX
    lower[soc] = pe3.E_MIN
    upper[soc] = pe3.E_MAX

    rows = [bal, bal, bal, bal, bal, socrow, socrow, socrow, socrow[t_idx > 0]]
    cols = [em, chg, dis, cur, t_idx, soc, chg, dis, soc[t_idx > 0] - 1]
    vals = [
        np.ones(bal.size),
        np.full(bal.size, -pe3.DT),
        np.full(bal.size, pe3.DT),
        np.full(bal.size, -pe3.DT),
        np.full(bal.size, pe3.DT),
        np.ones(bal.size),
        np.full(bal.size, -pe3.ETA * pe3.DT),
        np.full(bal.size, pe3.DT / pe3.ETA),
        np.full((t_idx > 0).sum(), -1.0),
    ]
    if dev:
        # 偏差量 δ⁺ − δ⁻ = buy − buy^plan，每格一条等式（与情景无关）
        drow = 2 * n * n_scen + np.arange(n)
        rows += [drow, drow, drow]
        cols += [n + np.arange(n), 2 * n + np.arange(n), np.arange(n)]
        vals += [np.ones(n), -np.ones(n), -np.ones(n)]
    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nrow, nvar),
    ).tocsc()

    row_lower = np.zeros(nrow)
    row_upper = np.full(nrow, np.inf)
    row_upper[socrow] = 0.0  # 递推是等式（t = 0 那行的右端逐次改）
    if dev:
        row_upper[2 * n * n_scen :] = 0.0  # 偏差定义也是等式

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    lp = highspy.HighsLp()
    lp.num_col_ = nvar
    lp.num_row_ = nrow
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

    # 逐次改边界的行：全部平衡行 + 每情景 t = 0 的递推行 +（dev）偏差行
    movers = np.concatenate(
        [bal, np.arange(0, 2 * n * n_scen, 2 * n) + 1, np.arange(nrow)[2 * n * n_scen :]]
    ).astype(np.int32)
    model = {
        "h": h,
        "n": n,
        "n_scen": n_scen,
        "dev": dev,
        "nbal": bal.size,
        "movers": movers,
        "lo": np.empty(movers.size),
        "up": np.full(movers.size, np.inf),  # 只有等式行会被写成有限值
        "nfix": nfix,
        "price": None,
        "chg": chg,
        "dis": dis,
        "cur": cur,
        "soc": soc,
        "em": em,
    }
    _MODELS[key] = model
    return model


def _set_stage_rhs(
    m: dict,
    load_s: np.ndarray,
    pv_s: np.ndarray,
    e_init,
    plan_win: np.ndarray | None,
) -> None:
    """改右端：情景平衡式、每情景 t = 0 的初始储电量、偏差等式的当天计划量。"""
    lo, up = m["lo"], m["up"]
    nbal, n_scen = m["nbal"], m["n_scen"]
    lo[:nbal] = pe3.DT * (load_s - pv_s).ravel()
    e0 = np.full(n_scen, float(e_init)) if np.ndim(e_init) == 0 else np.asarray(e_init, float)
    lo[nbal : nbal + n_scen] = up[nbal : nbal + n_scen] = e0
    if m["dev"]:
        assert plan_win is not None
        lo[nbal + n_scen :] = up[nbal + n_scen :] = -plan_win
    m["h"].changeRowsBounds(m["movers"].size, m["movers"], lo, up)


def _set_stage_price(m: dict, pw: np.ndarray) -> None:
    """写入本期电价决定的系数：计划阶段是 buy 的购电费，调整阶段是 δ± 的偏差费；em 两者都有。

    问题 3 电价每天相同（这里每次调用直接短路），问题 4 的 03 支路电价逐日变，靠这条改写。
    """
    if m["price"] is not None and np.array_equal(m["price"], pw):
        return
    n, n_scen, dev = m["n"], m["n_scen"], m["dev"]
    h = m["h"]
    if dev:
        h.changeColsCost(n, np.arange(n, dtype=np.int32), np.zeros(n))
        h.changeColsCost(n, n + np.arange(n, dtype=np.int32), pe3.EXCESS_RATIO * pw * pe3.DT)
        h.changeColsCost(
            n, 2 * n + np.arange(n, dtype=np.int32), -pe3.BREACH_RATIO * pw * pe3.DT
        )
    else:
        h.changeColsCost(n, np.arange(n, dtype=np.int32), pw * pe3.DT)
    h.changeColsCost(
        n * n_scen,
        np.arange(m["nfix"] + 4 * n * n_scen, m["nfix"] + 4 * n * n_scen + n * n_scen,
                  dtype=np.int32),
        pe3.EMERGENCY_RATIO * np.tile(pw, n_scen) / n_scen,
    )
    m["price"] = np.array(pw, dtype=float)


def solve_stage_saa(
    price: np.ndarray,
    load_s: np.ndarray,
    pv_s: np.ndarray,
    e_init,
    plan_win: np.ndarray | None,
    s: int,
    n_scen: int,
) -> tuple[np.ndarray, np.ndarray]:
    """求解第 s 格到日末的剩余时段，返回窗口内的 (buy, soc)。

    load_s / pv_s 为 (情景数, n) 的情景矩阵；e_init 是标量（当天 0:00 的储电量）或
    (情景数,) 的情景储电量（上一阶段承接下来的）；plan_win 是当天**全 144 格**的计划量，
    本函数取 s 起的切片；s == 0 时给 None（计划问题没有"偏差"可算）。

    变量按块排列：buy [| up dn] | （每情景）chg | dis | cur | soc | em，与 02_saa.py 同一套
    装配方式（稀疏三元组直接交给 HiGHS，不经建模对象）。模型本身由 _stage_model() 缓存，
    本函数只改右端与系数；em 的系数为正，求解器会把它压到下界，即 em = max(0, 缺口)。
    """
    n = pe3.SLOTS - s
    plan_win = None if plan_win is None else np.asarray(plan_win, dtype=float)[s:]
    dev = plan_win is not None

    m = _stage_model(n, n_scen, dev)
    _set_stage_price(m, price[s:])
    _set_stage_rhs(m, load_s, pv_s, e_init, plan_win)
    h = m["h"]
    h.run()
    status = h.getModelStatus()
    assert status == highspy.HighsModelStatus.kOptimal, f"求解失败: {status}"

    x = np.asarray(h.getSolution().col_value)
    buy_v = x[:n]
    scenario_chg = x[m["chg"]].reshape(n_scen, n)
    scenario_dis = x[m["dis"]].reshape(n_scen, n)
    scenario_soc = x[m["soc"]].reshape(n_scen, n)
    scenario_cur = x[m["cur"]].reshape(n_scen, n)
    scenario_em = x[m["em"]].reshape(n_scen, n)

    # ---- 单阶段解校验 ----
    assert (buy_v >= -TOL).all(), "购电量为负"
    assert scenario_chg.max() <= pe3.P_MAX + TOL, "充电功率越界"
    assert scenario_dis.max() <= pe3.P_MAX + TOL, "放电功率越界"
    assert scenario_soc.min() >= pe3.E_MIN - TOL, "储电量低于下限"
    assert scenario_soc.max() <= pe3.E_MAX + TOL, "储电量高于上限"
    assert scenario_cur.min() >= -TOL, f"弃光为负：最小 {scenario_cur.min():.3e}"
    assert scenario_em.min() >= -TOL, f"紧急购电为负：最小 {scenario_em.min():.3e}"
    assert (np.minimum(scenario_chg, scenario_dis) < TOL).all(), "同一时段同时充放电"
    short = pe3.DT * (
        load_s + scenario_chg - pv_s - scenario_dis - buy_v + scenario_cur
    )
    assert np.abs(scenario_em - np.clip(short, 0.0, None)).max() < 1e-3, "紧急购电未取到缺口值"
    if dev:
        up = np.clip(buy_v - plan_win, 0.0, None)
        dn = np.clip(plan_win - buy_v, 0.0, None)
        assert (np.minimum(up, dn) < TOL).all(), "同一时段同时上调和下调"
    return buy_v, scenario_soc


def solve_day_saa(
    price: np.ndarray,
    load_q_m,
    pv_q_m,
    e_init: float,
    day: int,
    n_scen: int,
    seed: int,
    use_adjust: bool = True,
    pv_cap: float = saa.PV_CAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按 0:00 计划、6/12/18 调整的顺序求解一天。

    load_q_m / pv_q_m 是 (分位表, (K, 天数, 4, 144))，本函数只取第 day 天。
    use_adjust=False 时只做 0:00 的计划、不看后续预报，用作"不引入其他时刻预报"的
    对照基线（题目要求分析是否需要调整购电策略）。

    返回 (buy_plan, buy_final, chg, dis, cur, soc) 以兼容 03_pe.run()，但后四者除了
    buy_final 都没有唯一的日前值，一律填 NaN——实际充放电由 02_pe.dispatch_realized
    按实际值逐格反馈决定，本模型只负责给各阶段的购电量定量。
    """
    rng = np.random.default_rng(seed + day)
    z = rng.standard_normal((n_scen // 2, pe3.SLOTS))
    u = rng.random((n_scen // 2, pe3.SLOTS))

    buy_final = np.zeros(pe3.SLOTS)
    buy_plan = None
    soc_prev = None
    s_prev = 0
    e0: float | np.ndarray = e_init

    stages = pe3.ISSUE_HOURS if use_adjust else pe3.ISSUE_HOURS[:1]
    for k, ih in enumerate(stages):
        s = ih * pe3.PER_HOUR
        if k > 0:
            # 上一阶段在 s−1 格末的储电量，逐情景承接（随机数按整天抽，情景是嵌套的）
            e0 = soc_prev[:, s - 1 - s_prev]
        load_s, pv_s = stage_scenarios(
            z, u, (load_q_m[0], load_q_m[1][:, day, k]),
            (pv_q_m[0], pv_q_m[1][:, day, k]), s, pv_cap,
        )
        buy, soc_prev = solve_stage_saa(
            price, load_s, pv_s, e0, None if k == 0 else buy_plan, s, n_scen
        )
        if k == 0:
            buy_plan = buy.copy()
        buy_final[s:] = buy
        s_prev = s

    assert buy_plan is not None
    nan = np.full(pe3.SLOTS, np.nan)
    return buy_plan, buy_final, nan, nan, nan, nan


def make_saa_solver(
    load_q_m, pv_q_m, n_scen: int, seed: int, pv_cap_m: np.ndarray | None = None
):
    """返回 03_pe.run() 所需的单日求解器（签名与 03_pe.solve_day 一致）。

    求解器不读传进来的 load_m / pv_m——那两份是点估计，随机规划要的是分位数，
    因此改成按 day 索引直接取本闭包持有的分位张量。

    pv_cap_m 是逐日的光伏抽样上界（见 02_saa.rolling_pv_cap），形状 (天数,)。
    """

    def solve(price, load_m, pv_m, e_init, day=0, use_adjust=True):
        cap = saa.PV_CAP if pv_cap_m is None else float(pv_cap_m[day])
        return solve_day_saa(
            price, load_q_m, pv_q_m, e_init, day, n_scen, seed, use_adjust, cap
        )

    return solve


def main() -> None:
    # Slurm 作业数组用环境变量给每个任务一个独立种子，用于估计 SAA 的抽样误差
    seed = int(os.environ.get("SAA_SEED", saa.SEED))
    n_scen = int(os.environ.get("SAA_N_SCEN", saa.N_SCEN))
    out_file = os.environ.get("SAA_OUT_FILE", OUT_FILE)
    base_out_file = os.environ.get("SAA_BASE_OUT_FILE", BASE_OUT_FILE)
    # 跑哪一段：adjust 只跑带调整的全年，base 只跑"只执行 0:00 计划"的对照，both 两段都跑
    # 并报出净收益。估抽样误差的作业数组要把两段拆开跑时，用这个开关各跑各的。
    part = os.environ.get("SAA_PART", "both")
    assert part in ("both", "adjust", "base"), f"SAA_PART 取值非法：{part}"

    fc = fpe.load_forecast()
    load_q_m = (fc["load_levels"], fc["load_q"])
    pv_q_m = (fc["photo_power_levels"], fc["photo_power_q"])
    assert np.nanmin(load_q_m[1]) >= 0 and np.nanmin(pv_q_m[1]) >= 0, "预测分位数出现负值"

    print(f"[SAA-FC3] 预测来自 {fpe.FORECAST_FILE}，{len(fc['days'])} 天；"
          f"情景数 S = {n_scen}，随机种子 {seed}")
    print(f"[SAA-FC3] 负荷 [q16, q84] 平均半宽 "
          f"{np.nanmean(fc['load_q84'] - fc['load_q16']) / 2:,.1f} kW，"
          f"光伏 {np.nanmean(fc['photo_power_q84'] - fc['photo_power_q16']) / 2:,.1f} kW")
    print("[SAA-FC3] 逐阶段两阶段随机规划：第一阶段只有购电量，储能/弃光/紧急购电逐情景最优")

    # 光伏抽样上界：1.1 × 发行时刻（当天 0:00）之前的历史最大实际出力。越界格数为 0
    # 表示上界从不激活，结果与系数取值无关（见 02_saa.rolling_pv_cap）。
    pv_cap_m = saa.rolling_pv_cap(fc["days"])
    print(f"[SAA-FC3] 光伏防护上界 {saa.PV_CAP_MARGIN} × 发行日前历史最大出力，"
          f"{pv_cap_m.min():,.0f} ~ {pv_cap_m.max():,.0f} kW；"
          f"末段外推端点越界 {saa.pv_cap_hits(pv_q_m[0], pv_q_m[1], pv_cap_m)} 格")

    solver = make_saa_solver(load_q_m, pv_q_m, n_scen, seed, pv_cap_m)
    out = base = None

    if part in ("both", "adjust"):
        t0 = time.perf_counter()
        out = pe3.run(fc["price"], fc["time"], fc["load"], fc["photo_power"],
                      fc["load_real"], fc["photo_power_real"], out_file, "SAA-FC3",
                      solver=solver)
        print(f"\n[SAA-FC3] 全年求解用时 {time.perf_counter() - t0:,.0f} s")

    # 题目要求分析"是否需要引入其他时刻的预报制定调整购电策略"：再跑一遍只用 0:00
    # 预报、完全不调整的对照，两者总费用之差就是调整策略的净收益（口径同 03_pe.main）。
    if part in ("both", "base"):
        base = pe3.run(fc["price"], fc["time"], fc["load"], fc["photo_power"],
                       fc["load_real"], fc["photo_power_real"], base_out_file, "SAA-FC3-不调整",
                       solver=solver, use_adjust=False)

    if out is None or base is None:
        return

    price_tiled = np.tile(fc["price"], len(fc["days"]))

    def total(frame) -> tuple[float, float, float]:
        plan = float((frame["buy_plan_kwh"] * price_tiled).sum())
        dev = float(
            (frame["delta_up_kwh"] * price_tiled).sum() * pe3.EXCESS_RATIO
            - (frame["delta_down_kwh"] * price_tiled).sum() * pe3.BREACH_RATIO
        )
        em = float((frame["emergency_kwh"] * price_tiled).sum()) * pe3.EMERGENCY_RATIO
        return plan + dev + em, dev, em

    adj_total, adj_dev, adj_em = total(out)
    base_total, _, base_em = total(base)
    print("\n[SAA-FC3] 调整 vs 不调整（同一套 0:00 计划，唯一差别是后续时刻要不要动）")
    print(f"        不调整：总费用 {base_total:,.1f} 元（紧急购电费 {base_em:,.1f}）")
    print(f"        调整后：总费用 {adj_total:,.1f} 元"
          f"（调整费 {adj_dev:,.1f} + 紧急购电费 {adj_em:,.1f}）")
    print(f"        收益 {base_total - adj_total:,.1f} 元"
          f"（{100 * (base_total - adj_total) / base_total:.3f}%）")


if __name__ == "__main__":
    main()
