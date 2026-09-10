"""2026 年 CUMCM C 题 问题 2：样本均值近似（SAA）随机规划日前购电计划。

点估计把预测期望当作实际值，分位数把负荷整体上移到 80% 分位——两者都是人为
选定的估计值。SAA 不选估计值，而是直接对预测分布做**两阶段随机规划**：

  - 第一阶段（日前决策，全情景共享）：计划购电量 buy_t、充放电 c_t / d_t、
    计划弃光 cur_t 必须在看到实际负荷之前定死；
  - 第二阶段（情景内补救）：给定第一阶段决策，情景 s 下的供电缺口只能按 5 倍
    电价紧急购电补足；
  - 目标：第一阶段的计划购电费 + 紧急购电费的**样本均值**。

    min  Σ_t price_t·buy_t·Δ
       + (5/S)·Σ_{s=1}^{S} Σ_t price_t·em_{s,t}
    s.t. buy_t + μ^P_t + d_t = μ^L_t + c_t + cur_t        （按预测期望平衡）
         E_t = E_{t-1} + (η c_t - d_t/η)Δ
         1200 ≤ E_t ≤ 10800,  0 ≤ c_t, d_t ≤ 5000
         c_t ≤ 5000·y_t,  d_t ≤ 5000(1-y_t),  y_t ∈ {0,1}
         em_{s,t} ≥ (load_{s,t} + c_t - pv_{s,t} - d_t - buy_t)·Δ,  em_{s,t} ≥ 0

em_{s,t} 就是情景 s 下的紧急购电量（kWh）。目标中 em 的系数为正，求解器会把
它压到下界，即 em_{s,t} = max(0, 缺口)——无需再写 max。情景内的光伏盈余（以及
多购的电量）不计成本地弃掉，与点估计、分位数策略的口径一致。

情景由预测期望与标准差按正态分布逐时段独立抽样得到（预测序列只给了逐时段的
边际标准差，未给时段间相关结构），光伏出力截断到非负。抽取情景数 S 越大，
样本均值的近似越精确，求解也越慢。

分位数策略是两阶段模型的一个手工代理：它用"负荷上移 z_0.8 σ"近似最优对冲。
SAA 直接优化期望总费用，因此无需再猜分位点，其结果也给出了分位点策略与最优
对冲之间的差距。

求解与评估复用 02_pe.run()，只有单日求解器不同。
"""

import importlib
import time

import numpy as np
import polars as pl
import pulp

pe = importlib.import_module("02_pe")

N_SCEN = 50  # 每天抽样情景数 S
SEED = 20260910  # 固定随机种子，保证结果可复现
OUT_FILE = "plan_02_saa.csv"


def sample_scenarios(
    load_mu: np.ndarray,
    pv_mu: np.ndarray,
    load_sd: np.ndarray,
    pv_sd: np.ndarray,
    n_scen: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """抽取 n_scen 组情景，返回 (n_scen, 144) 的负荷与光伏矩阵（kW）。

    用**对偶变量**降方差：每抽一组标准正态偏差 z，同时取用 −z。样本均值对
    z 的奇函数部分正好抵消，可在同样情景数下压低抽样误差（情景数须为偶数）。
    """
    assert n_scen % 2 == 0, "情景数须为偶数（对偶变量成对使用）"
    rng = np.random.default_rng(seed)
    half = n_scen // 2

    def deviations(scale: np.ndarray) -> np.ndarray:
        z = rng.standard_normal((half, len(scale))) * scale
        return np.concatenate((z, -z), axis=0)

    load = np.clip(load_mu + deviations(load_sd), 0.0, None)
    pv = np.clip(pv_mu + deviations(pv_sd), 0.0, None)
    return load, pv


def solve_day_saa(
    price: np.ndarray,
    load_mu: np.ndarray,
    pv_mu: np.ndarray,
    e_init: float,
    load_sd: np.ndarray,
    pv_sd: np.ndarray,
    n_scen: int,
    seed: int,
):
    """求解单日两阶段随机规划。

    返回 (buy, chg, dis, cur, soc)，全部为第一阶段（日前）决策，功率单位 kW。
    """
    n = len(price)
    load_s, pv_s = sample_scenarios(load_mu, pv_mu, load_sd, pv_sd, n_scen, seed)

    prob = pulp.LpProblem("saa_day", pulp.LpMinimize)
    buy = [pulp.LpVariable(f"buy_{t}", lowBound=0) for t in range(n)]
    chg = [pulp.LpVariable(f"chg_{t}", lowBound=0, upBound=pe.P_MAX) for t in range(n)]
    dis = [pulp.LpVariable(f"dis_{t}", lowBound=0, upBound=pe.P_MAX) for t in range(n)]
    cur = [pulp.LpVariable(f"cur_{t}", lowBound=0) for t in range(n)]
    soc = [
        pulp.LpVariable(f"soc_{t}", lowBound=pe.E_MIN, upBound=pe.E_MAX)
        for t in range(n)
    ]
    mode = [pulp.LpVariable(f"mode_{t}", cat="Binary") for t in range(n)]
    em = [
        [pulp.LpVariable(f"em_{s}_{t}", lowBound=0) for t in range(n)]
        for s in range(n_scen)
    ]

    # 计划购电费 + 紧急购电费的样本均值（两项均为元，故第一阶段项乘 Δ）
    prob += pulp.lpSum(float(price[t]) * buy[t] * pe.DT for t in range(n)) + (
        pe.EMERGENCY_RATIO / n_scen
    ) * pulp.lpSum(float(price[t]) * em[s][t] for s in range(n_scen) for t in range(n))

    for t in range(n):
        # 日前平衡式按预测期望写，计划必须把期望意义下的负荷顶满
        prob += buy[t] + float(pv_mu[t]) + dis[t] == float(load_mu[t]) + chg[t] + cur[t]
        prob += chg[t] <= pe.P_MAX * mode[t]
        prob += dis[t] <= pe.P_MAX * (1 - mode[t])
        prev = e_init if t == 0 else soc[t - 1]
        prob += soc[t] == prev + (pe.ETA * chg[t] - dis[t] / pe.ETA) * pe.DT
        # 情景内的供电缺口（kWh）由紧急购电补足
        for s in range(n_scen):
            shortfall = (load_s[s][t] + chg[t] - pv_s[s][t] - dis[t] - buy[t]) * pe.DT
            prob += em[s][t] >= shortfall

    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    assert pulp.LpStatus[status] == "Optimal", f"求解失败: {pulp.LpStatus[status]}"

    buy_v = np.array([v.value() for v in buy])
    chg_v = np.array([v.value() for v in chg])
    dis_v = np.array([v.value() for v in dis])
    cur_v = np.array([v.value() for v in cur])
    soc_v = np.array([v.value() for v in soc])

    # ---- 单日解校验 ----
    path = np.concatenate(([e_init], soc_v))
    assert (path <= pe.E_MAX + 1e-6).all() and (path >= pe.E_MIN - 1e-6).all(), (
        "储电量越界"
    )
    assert chg_v.max() <= pe.P_MAX + 1e-6 and dis_v.max() <= pe.P_MAX + 1e-6, (
        "充放电功率越界"
    )
    assert (np.minimum(chg_v, dis_v) < 1e-6).all(), "同一时段同时充放电"
    assert (buy_v >= -1e-9).all() and (cur_v >= -1e-9).all(), "购电或弃光为负"

    # 目标中 em 的系数为正，最优解处应恰好等于缺口（即 max(0, ·)），验证 LP 是紧的
    em_v = np.array([[v.value() for v in row] for row in em])
    short = (load_s + chg_v - pv_s - dis_v - buy_v) * pe.DT  # (S, 144)
    assert np.abs(em_v - np.clip(short, 0.0, None)).max() < 1e-3, "紧急购电未取到缺口值"

    return buy_v, chg_v, dis_v, cur_v, soc_v


def make_saa_solver(load_sd_m: np.ndarray, pv_sd_m: np.ndarray, n_scen: int, seed: int):
    """返回 02_pe.run() 所需的单日求解器，按日序号取当天的标准差并派生独立随机流。"""

    def solve(price, load, pv, e_init, day):
        return solve_day_saa(
            price, load, pv, e_init, load_sd_m[day], pv_sd_m[day], n_scen, seed + day
        )

    return solve


def main() -> None:
    price, ts, load_mu, pv_mu, load_sd, load_real_m, pv_real_m = pe.load_data()
    pv_sd = (
        pl.read_csv(pe.PRED_FILE)["photo_power_std"].to_numpy().reshape(load_mu.shape)
    )
    assert load_sd.min() >= 0 and pv_sd.min() >= 0, "预测标准差出现负值"

    print(f"[SAA] 情景数 S = {N_SCEN}，随机种子 {SEED}")
    solver = make_saa_solver(load_sd, pv_sd, N_SCEN, SEED)

    t0 = time.perf_counter()
    pe.run(
        price,
        ts,
        load_mu,
        pv_mu,
        load_real_m,
        pv_real_m,
        OUT_FILE,
        "SAA",
        solver=solver,
    )
    print(f"\n[SAA] 全年求解用时 {time.perf_counter() - t0:,.0f} s")


if __name__ == "__main__":
    main()
