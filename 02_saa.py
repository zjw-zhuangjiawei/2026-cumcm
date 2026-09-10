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
    s.t. buy_t + μ^P_t + d_t ≥ μ^L_t + c_t + cur_t        （按预测期望平衡，可多买）
         E_t = E_{t-1} + (η c_t - d_t/η)Δ
         1200 ≤ E_t ≤ 10800,  0 ≤ c_t, d_t ≤ 5000
         c_t ≤ 5000·y_t,  d_t ≤ 5000(1-y_t),  y_t ∈ {0,1}
         em_{s,t} ≥ (load_{s,t} + c_t - pv_{s,t} - d_t - buy_t)·Δ,  em_{s,t} ≥ 0

em_{s,t} 就是情景 s 下的紧急购电量（kWh）。目标中 em 的系数为正，求解器会把
它压到下界，即 em_{s,t} = max(0, 缺口)——无需再写 max。

日前平衡取**不等式**很关键。取等式的写法下，模型想"多买一点电来压低紧急购电"时，
多买的电无处可去，只能记到弃光变量上——于是弃光列里混进大量"买进来又扔掉"的电，
在光伏为零的夜间也会出现弃光。改成不等式后，多买的电直接就是"不用"，弃光变量只
剩下"光伏确实存不下"这一种含义（并由 full/pmax 两个 0-1 变量约束，见下）。

约束 cur_t ≤ M·(full_t + pmax_t) 配合 soc_t ≥ E_MIN + (E_MAX−E_MIN)·full_t 与
chg_t ≥ P_MAX·pmax_t，保证**只有储能此刻确实吸收不了才弃光**：要么本时段末已顶格，
要么充电已到功率上限。否则同价解里弃光的位置可以任意挪，会输出"电池还空着却在
弃光"这种读起来像故意浪费的方案（费用相同，但没法写进论文）。

情景由预测期望与标准差按正态分布逐时段独立抽样得到（预测序列只给了逐时段的
边际标准差，未给时段间相关结构），光伏出力截断到非负。抽取情景数 S 越大，
样本均值的近似越精确，求解也越慢。

分位数策略是两阶段模型的一个手工代理：它用"负荷上移 z_0.8 σ"近似最优对冲。
SAA 直接优化期望总费用，因此无需再猜分位点。

**求解器**：模型直接用 scipy.sparse 装配成稀疏矩阵交给 HiGHS（`scipy.optimize.milp`），
不经 PuLP 的对象层。同等计算量下实测比 PuLP + HiGHS 快约 3 倍、比 PuLP + CBC
快约 5 倍（S=50 时单日 0.14 s，全年约 1 min）。HiGHS 的多线程对这类中小规模
MILP 没有增益（22 核实测与单核持平），提速只能靠减少建模开销和换后端。

求解与评估复用 02_pe.run()，只有单日求解器不同。
"""

import importlib
import os
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, milp

pe = importlib.import_module("02_pe")

N_SCEN = 50  # 每天抽样情景数 S（须为偶数，对偶变量成对使用）
SEED = 20260910  # 固定随机种子，保证结果可复现；可用 SAA_SEED 环境变量覆盖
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

    变量按块排列：buy | chg | dis | cur | soc | mode | em（情景 × 时段），
    于是约束矩阵可以直接用稀疏三元组装配，不必经过建模对象的中间层。
    """
    n = len(price)
    load_s, pv_s = sample_scenarios(load_mu, pv_mu, load_sd, pv_sd, n_scen, seed)

    off = {}
    k = 0
    for name, size in (
        ("buy", n), ("chg", n), ("dis", n), ("cur", n),
        ("soc", n), ("mode", n), ("full", n), ("pmax", n),
    ):
        off[name] = k
        k += size
    off["em"] = k
    nvar = k + n_scen * n

    def var(name: str, t: int) -> int:
        return off[name] + t

    def em_var(s: int, t: int) -> int:
        return off["em"] + s * n + t

    # ---- 目标：计划购电费（元）+ 紧急购电费的样本均值（元） ----
    cost = np.zeros(nvar)
    cost[off["buy"]:off["buy"] + n] = price * pe.DT
    for s in range(n_scen):
        cost[off["em"] + s * n:off["em"] + (s + 1) * n] = pe.EMERGENCY_RATIO * price / n_scen

    # ---- 变量界 ----
    lower = np.full(nvar, -np.inf)
    upper = np.full(nvar, np.inf)
    lower[off["buy"]:off["buy"] + n] = 0.0
    lower[off["cur"]:off["cur"] + n] = 0.0
    lower[off["chg"]:off["chg"] + n], upper[off["chg"]:off["chg"] + n] = 0.0, pe.P_MAX
    lower[off["dis"]:off["dis"] + n], upper[off["dis"]:off["dis"] + n] = 0.0, pe.P_MAX
    lower[off["soc"]:off["soc"] + n], upper[off["soc"]:off["soc"] + n] = pe.E_MIN, pe.E_MAX
    lower[off["mode"]:off["mode"] + n], upper[off["mode"]:off["mode"] + n] = 0.0, 1.0
    # em 必须显式下界为 0：否则目标系数为正会把 em 推向 −∞（buy 无上界可把缺口压到 −∞）
    lower[off["em"]:] = 0.0

    lower[off["full"]:off["full"] + n], upper[off["full"]:off["full"] + n] = 0.0, 1.0
    lower[off["pmax"]:off["pmax"] + n], upper[off["pmax"]:off["pmax"] + n] = 0.0, 1.0

    integrality = np.zeros(nvar)
    integrality[off["mode"]:off["mode"] + n] = 1  # y_t 为 0-1 变量
    integrality[off["full"]:off["full"] + n] = 1
    integrality[off["pmax"]:off["pmax"] + n] = 1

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

    for t in range(n):
        # 日前功率平衡（kW）：按预测期望写。取**不等式**——多买的电可以不用（不允许
        # 向电网卖电），于是模型的"多买一点来对冲紧急购电"不必再借 cur 当垃圾桶，
        # 弃光变量也就只剩"光伏确实存不下"这一种含义。
        add_row(
            [(var("buy", t), 1.0), (var("dis", t), 1.0), (var("chg", t), -1.0), (var("cur", t), -1.0)],
            load_mu[t] - pv_mu[t],
            np.inf,
        )
        # 禁止同时充放电：chg ≤ P·y，dis ≤ P·(1−y)
        add_row([(var("chg", t), 1.0), (var("mode", t), -pe.P_MAX)], -np.inf, 0.0)
        add_row([(var("dis", t), 1.0), (var("mode", t), pe.P_MAX)], -np.inf, pe.P_MAX)
        # 储电量递推（kWh）
        rec = [(var("soc", t), 1.0), (var("chg", t), -pe.ETA * pe.DT), (var("dis", t), pe.DT / pe.ETA)]
        rhs = 0.0
        if t == 0:
            rhs = e_init
        else:
            rec.append((var("soc", t - 1), -1.0))
        add_row(rec, rhs, rhs)
        # 能存就不丢，语义同 02_pe.solve_day：
        #   soc ≥ E_MIN + (E_MAX−E_MIN)·full,  chg ≥ P_MAX·pmax,  cur ≤ M·(full+pmax)
        add_row(
            [(var("soc", t), 1.0), (var("full", t), -(pe.E_MAX - pe.E_MIN))],
            pe.E_MIN,
            np.inf,
        )
        add_row([(var("chg", t), 1.0), (var("pmax", t), -pe.P_MAX)], 0.0, np.inf)
        add_row(
            [(var("cur", t), 1.0), (var("full", t), -pe.CUR_BIG_M), (var("pmax", t), -pe.CUR_BIG_M)],
            -np.inf,
            0.0,
        )
        # 各情景下的供电缺口（kWh），由紧急购电补足
        for s in range(n_scen):
            add_row(
                [
                    (em_var(s, t), 1.0),
                    (var("chg", t), -pe.DT),
                    (var("dis", t), pe.DT),
                    (var("buy", t), pe.DT),
                ],
                pe.DT * (load_s[s, t] - pv_s[s, t]),
                np.inf,
            )

    if pe.TERMINAL_SOC is not None:
        add_row([(var("soc", n - 1), 1.0)], pe.TERMINAL_SOC, pe.TERMINAL_SOC)

    A = sp.coo_matrix((vals, (rows, cols)), shape=(len(con_lb), nvar)).tocsr()
    res = milp(
        cost,
        constraints=LinearConstraint(A, con_lb, con_ub),
        integrality=integrality,
        bounds=Bounds(lower, upper),
    )
    assert res.success, f"求解失败: {res.message}"

    x = res.x
    buy_v = x[off["buy"]:off["buy"] + n]
    chg_v = x[off["chg"]:off["chg"] + n]
    dis_v = x[off["dis"]:off["dis"] + n]
    cur_v = x[off["cur"]:off["cur"] + n]
    soc_v = x[off["soc"]:off["soc"] + n]

    # ---- 单日解校验 ----
    path = np.concatenate(([e_init], soc_v))
    assert (path <= pe.E_MAX + 1e-6).all() and (path >= pe.E_MIN - 1e-6).all(), "储电量越界"
    assert chg_v.max() <= pe.P_MAX + 1e-6 and dis_v.max() <= pe.P_MAX + 1e-6, "充放电功率越界"
    assert (np.minimum(chg_v, dis_v) < 1e-6).all(), "同一时段同时充放电"
    assert (buy_v >= -1e-9).all() and (cur_v >= -1e-9).all(), "购电或弃光为负"

    # 能存就不丢：弃光只允许出现在储能确实吸收不了的时段
    spill = cur_v > 1e-6
    assert (
        (soc_v[spill] >= pe.E_MAX - 1e-6) | (chg_v[spill] >= pe.P_MAX - 1e-6)
    ).all(), "储能尚可吸收却弃光"

    # 目标中 em 的系数为正，最优解处应恰好等于缺口（即 max(0, ·)），验证模型是紧的
    em_v = x[off["em"]:].reshape(n_scen, n)
    short = (load_s + chg_v - pv_s - dis_v - buy_v) * pe.DT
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
    # Slurm 作业数组用环境变量给每个任务一个独立种子，用于估计 SAA 的抽样误差
    seed = int(os.environ.get("SAA_SEED", SEED))
    n_scen = int(os.environ.get("SAA_N_SCEN", N_SCEN))
    out_file = os.environ.get("SAA_OUT_FILE", OUT_FILE)

    price, ts, load_mu, pv_mu, load_sd, load_real_m, pv_real_m = pe.load_data()
    pv_sd = pl.read_csv(pe.PRED_FILE)["photo_power_std"].to_numpy().reshape(load_mu.shape)
    assert load_sd.min() >= 0 and pv_sd.min() >= 0, "预测标准差出现负值"

    print(f"[SAA] 情景数 S = {n_scen}，随机种子 {seed}，求解器 scipy.optimize.milp (HiGHS)")
    solver = make_saa_solver(load_sd, pv_sd, n_scen, seed)

    t0 = time.perf_counter()
    pe.run(price, ts, load_mu, pv_mu, load_real_m, pv_real_m, out_file, "SAA", solver=solver)
    print(f"\n[SAA] 全年求解用时 {time.perf_counter() - t0:,.0f} s")


if __name__ == "__main__":
    main()
