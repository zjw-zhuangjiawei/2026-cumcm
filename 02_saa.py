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
有意义的决策，只把退化解推开。这样模型是纯 LP，单日 1.5 s、全年（334 天）约 8 min。
模型内部的弃光同理：日末"充电"与"弃光"是同价解，但两者对 buy 与 em 的影响完全相同，
而真正被执行的只有 buy，实际弃光由 dispatch_realized 决定（有盈余先充、充不下才弃）。

情景按**分位数**抽样（预测表给的是 q16 / q50 / q84，不是 σ）：负荷用正态拟合
(q16, q84)，光伏在分位数函数上直接采样（分段线性，上端截到 PV_CAP）。不用 σ 是因为
σ = (q84−q16)/2 只在正态假设下成立，拿它去拟合别的分布等于把正态假设叠进去。
各时段独立抽样（预测序列只给了逐时段的边际分位，未给时段间相关结构）。情景数 S
越大，样本均值的近似越精确，求解也越慢。

分位数策略是两阶段模型的一个手工代理：它用"负荷上移 z_0.8 σ"近似最优对冲。
SAA 直接优化期望总费用，因此无需再猜分位点。

**求解器**：模型直接用 scipy.sparse 装配成稀疏矩阵交给 HiGHS（`scipy.optimize.linprog`），
不经 PuLP 的对象层。变量数约 1 + 4.2·S 万，S=50 时单日 1.9 s。

求解与评估复用 02_pe.run()，只有单日求解器不同。
"""

import importlib
import os
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.stats import norm

pe = importlib.import_module("02_pe")

N_SCEN = 50  # 每天抽样情景数 S（须为偶数，对偶变量成对使用）
PV_CAP = 10216.0  # 附件 2 光伏出力的实测最大值 (kW)，作分位数采样上界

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


def sample_scenarios(
    load_q: tuple[tuple[float, ...], np.ndarray],
    pv_q: tuple[tuple[float, ...], np.ndarray],
    n_scen: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """按分位数抽 n_scen 组情景，返回 (n_scen, 144) 的负荷与光伏矩阵（kW）。

    load_q / pv_q 都是 (分位表, 分位值矩阵) 二元组，分位值矩阵形状 (K, 144)。

    负荷：正态假设，中心取**中位数 q50**，σ = (q84−q16)/(2 z_0.84)（两侧平均）。
    中位数是模型直接给的点估计，比 (q16+q84)/2 稳；正态假设下两者本应相等，用哪个
    都行，定下来是为了让 02_quantile_pe_forecast.py 用同一对参数。
    光伏：直接对分位数函数采样（见 quantile_sample），上端截到 PV_CAP。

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
            quantile_sample(u, p_levels, p_values, PV_CAP),
            quantile_sample(1.0 - u, p_levels, p_values, PV_CAP),
        ),
        axis=0,
    )
    return load, pv


def solve_day_saa(
    price: np.ndarray,
    load_q: tuple[tuple[float, ...], np.ndarray],
    pv_q: tuple[tuple[float, ...], np.ndarray],
    e_init: float,
    n_scen: int,
    seed: int,
    record: list[float] | None = None,
):
    """求解单日两阶段随机规划，返回第一阶段决策。

    第一阶段只有 buy（全情景共享，日前定死）；储能 c/d、弃光 cur、储电量 soc 与
    紧急购电 em 全部逐情景最优。返回 (buy, chg, dis, cur, soc) 以兼容 02_pe.run()，
    但后四者是情景量、没有唯一的日前值，一律填 NaN——实际充放电由 02_pe.dispatch_
    realized 按实际值逐格反馈决定，本模型只负责给 buy 定一个对冲预测误差的量。

    变量按块排列：buy | （每情景）chg | dis | cur | soc | em，于是约束矩阵可以
    直接用稀疏三元组装配，不必经过建模对象的中间层。
    """
    n = len(price)
    load_s, pv_s = sample_scenarios(load_q, pv_q, n_scen, seed)

    def chg(s: int, t: int) -> int:
        return n + s * 4 * n + t

    def dis(s: int, t: int) -> int:
        return n + s * 4 * n + n + t

    def cur(s: int, t: int) -> int:
        return n + s * 4 * n + 2 * n + t

    def soc(s: int, t: int) -> int:
        return n + s * 4 * n + 3 * n + t

    def em(s: int, t: int) -> int:
        return n + 4 * n * n_scen + s * n + t

    nvar = n + 4 * n * n_scen + n * n_scen

    # ---- 目标：计划购电费（元）+ 紧急购电费的样本均值（元） ----
    cost = np.zeros(nvar)
    cost[:n] = price * pe.DT
    for s in range(n_scen):
        cost[em(s, 0) : em(s, n)] = pe.EMERGENCY_RATIO * price / n_scen
        cost[chg(s, 0) : chg(s, n)] = THROUGHPUT_PENALTY * pe.DT
        cost[dis(s, 0) : dis(s, n)] = THROUGHPUT_PENALTY * pe.DT

    # ---- 变量界 ----
    lower = np.zeros(nvar)
    upper = np.full(nvar, np.inf)
    for s in range(n_scen):
        upper[chg(s, 0) : chg(s, n)] = pe.P_MAX
        upper[dis(s, 0) : dis(s, n)] = pe.P_MAX
        lower[soc(s, 0) : soc(s, n)] = pe.E_MIN
        upper[soc(s, 0) : soc(s, n)] = pe.E_MAX

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    con_lb: list[float] = []
    con_ub: list[float] = []

    def add_row(entries: list[tuple[int, float]], low: float, high: float) -> None:
        r = len(con_lb)
        for j, v in entries:
            rows.append(r)
            cols.append(j)
            vals.append(v)
        con_lb.append(low)
        con_ub.append(high)

    for s in range(n_scen):
        for t in range(n):
            # 情景 s 的功率平衡（kWh）：em 系数为正，求解器会把它压到下界，即
            # em_{s,t} = max(0, (load + chg - pv - dis - buy + cur)·Δ)，无需再写 max。
            # buy 出现在每个情景里，所以"多买一点对冲"直接体现为各情景缺口同时变小。
            add_row(
                [
                    (em(s, t), 1.0),
                    (chg(s, t), -pe.DT),
                    (dis(s, t), pe.DT),
                    (cur(s, t), -pe.DT),
                    (t, pe.DT),
                ],
                pe.DT * (load_s[s, t] - pv_s[s, t]),
                np.inf,
            )
            # 储电量递推（kWh），初值 e_init 是当天 0:00 的实际储电量
            rec = [
                (soc(s, t), 1.0),
                (chg(s, t), -pe.ETA * pe.DT),
                (dis(s, t), pe.DT / pe.ETA),
            ]
            rhs = e_init if t == 0 else 0.0
            if t > 0:
                rec.append((soc(s, t - 1), -1.0))
            add_row(rec, rhs, rhs)

    # 不写"禁止同时充放电"的 0-1 约束：充放电各有 η 损耗，同时充放纯属烧电，而目标
    # 里没有任何需要烧电的地方（弃光是免费的垃圾桶），所以 LP 松弛没有动机那么做。
    # 省掉每情景 144 个 0-1 变量后，模型退化成纯 LP，HiGHS 单日 1.9 s。
    A = sp.coo_matrix((vals, (rows, cols)), shape=(len(con_lb), nvar)).tocsr()
    lo, hi = np.array(con_lb), np.array(con_ub)
    eq = lo == hi  # 储电量递推是等式，其余是单边不等式
    res = linprog(
        cost,
        A_ub=-A[~eq],
        b_ub=-lo[~eq],
        A_eq=A[eq],
        b_eq=lo[eq],
        bounds=list(zip(lower, upper)),
        method="highs",
    )
    assert res.status == 0, f"求解失败: {res.message}"

    x = res.x
    buy_v = x[:n]

    # ---- 单日解校验 ----
    scenario_chg = np.stack([x[chg(s, 0) : chg(s, n)] for s in range(n_scen)])
    scenario_dis = np.stack([x[dis(s, 0) : dis(s, n)] for s in range(n_scen)])
    scenario_soc = np.stack([x[soc(s, 0) : soc(s, n)] for s in range(n_scen)])
    scenario_cur = np.stack([x[cur(s, 0) : cur(s, n)] for s in range(n_scen)])
    scenario_em = x[n + 4 * n * n_scen :].reshape(n_scen, n)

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

    # res.fun 是模型**自认**的当日费用：计划购电费 + 紧急购电费的样本均值（+ 可忽略的
    # 吞吐惩罚）。它按"储能照情景内最优调度"评估缺口，而实际执行走 02_pe.dispatch_
    # realized 的因果规则，两者必然有差——差额就是模型高估自己储能兜底能力的部分。
    # record 收集逐日的它，供调用方汇总；不传则照旧丢弃。
    if record is not None:
        record.append(float(res.fun))

    nan = np.full(n, np.nan)
    return buy_v, nan, nan, nan, nan


def make_saa_solver(
    load_q_m, pv_q_m, n_scen: int, seed: int, record: list[float] | None = None
):
    """返回 02_pe.run() 所需的单日求解器。

    load_q_m / pv_q_m 都是 (分位表, (K, 天数, 144) 分位值) 二元组；按日序号取当天
    切片，并派生独立随机流。

    record 非空时，按调用顺序累积每天的 LP 目标值（模型自认费用）；调用方在 run()
    之后对它求和，即可得到"模型自认的全年费用"，与实际结算值对照。
    """

    def solve(price, load, pv, e_init, day):
        load_q = (load_q_m[0], load_q_m[1][:, day])
        pv_q = (pv_q_m[0], pv_q_m[1][:, day])
        return solve_day_saa(price, load_q, pv_q, e_init, n_scen, seed + day, record)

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
