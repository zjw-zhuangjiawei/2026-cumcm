"""2026 年 CUMCM C 题 问题 2：点估计（point estimate, PE）日前购电策略。

与问题 1 的区别：电价每天相同，但小区负荷与光伏发电逐时段变化；若微网提供的
电能低于小区负载，需向外网紧急购电，紧急购电电价是交易时刻电价的 5 倍。

本脚本按"点估计"处理不确定性：直接把预测期望 load_pred / photo_power_pred
当作当天的实际负荷与光伏出力，逐日建立确定性规划（0-1 变量 y_t 使其为 MILP）：

    min  Σ price_t · buy_t · Δ
    s.t. buy_t + pv_t + d_t = load_t + c_t + cur_t     （功率平衡，不向电网卖电）
         E_t = E_{t-1} + (η·c_t - d_t/η)·Δ              （SOC 递推）
         1200 ≤ E_t ≤ 10800                             （容量）
         0 ≤ c_t, d_t ≤ 5000                            （充放电功率）
         c_t ≤ 5000·y_t, d_t ≤ 5000·(1−y_t), y_t ∈ {0,1}（禁止同时充放电）
         buy_t ≥ 0, cur_t ≥ 0
         E_0 = 前一日 24:00 储电量，E_144 自由

问题 2 不要求 0:00 与 24:00 储电量相同：储能是跨日连续运行的资产，逐日规划的
输入是前一天结束时的储电量，日末不做约束。逐日求解属短视决策（看不到明天的
电价与光伏），日末会倾向把电量用尽，这是该模型的固有近似。

目标中**不含紧急购电费用**：平衡式取等式，模型必须用计划购电把负荷顶满，不留
紧急购电的口子——"优化目标是没有紧急购电量"。紧急购电量在计划定死之后单独算：
计划是 0:00 按预测做的，实际负荷偏高或光伏偏低时，缺口才由紧急购电补上：

    em_t = max(0, load_t^real·Δ + c_t·Δ − pv_t^real·Δ − d_t·Δ − buy_t·Δ)

实际值取自 stable_02_combined.csv（附件 2 整理结果）。点估计取 load^real =
load_pred 时 em ≡ 0；用实际值评估，点估计方案就会暴露紧急购电。

`run()` 只接受逐日负荷/光伏的估计值矩阵，因此点估计以外的策略（如 02_quantile.py
的分位数策略）复用同一套求解与评估逻辑，只替换估计值的构造方式。

单位：功率 kW，电量 kWh，电价 元/kWh，时段长度 DT = 1/6 h。
"""

import numpy as np
import polars as pl
import pulp

DT = 1 / 6  # 时段长度 (h)
P_MAX = 5000.0  # 储能最大充放电功率 (kW)
E_MAX = 10800.0  # 储电量上限 (kWh)
E_MIN = 1200.0  # 储电量下限 (kWh)
E_INIT = 6000.0  # 2025-01-01 0:00 的储电量 (kWh)，其后逐日承接前一日末值
ETA = 0.9  # 充电效率 = 放电效率 = 90%
# 日末储电量约束 (kWh)。None 表示日末自由——问题 2 不要求 0:00 与 24:00 储电量相同，
# 逐日求解下日末会自然滑向下限，但**不作假设**；若日后改题（如要求日末回到某水位），
# 只改这一处即可，两个求解器都读它。
TERMINAL_SOC: float | None = None
EMERGENCY_RATIO = 5.0  # 紧急购电电价 = 交易时刻电价的 5 倍
SLOTS = 144  # 每天时段数

REPORT_DATES = ["2025-03-20", "2025-06-21", "2025-09-23", "2025-12-21"]  # 题目表 3 指定日期

PRED_FILE = "stable_02_pseudo_pred.csv"  # 预测数据（点估计取值来源）
REAL_FILE = "stable_02_combined.csv"  # 附件 2 的实际负荷/光伏，用于评估紧急购电
PRICE_FILE = "stable_01.csv"  # 附件 1 的电价序列，每天相同
OUT_FILE = "plan_02_pe.csv"


def solve_day(price: np.ndarray, load: np.ndarray, pv: np.ndarray, e_init: float, day: int = 0):
    """求解单日 LP。

    e_init 为当天 0:00 的储电量 (kWh)，即前一日 24:00 的储电量。
    返回 (buy, chg, dis, cur, soc)：前四者为功率 (kW)，soc 为各时段末储电量 (kWh)。

    day 为日序号，本函数不使用，仅为与 02_saa.py 情景求解器的统一签名保留。
    """
    n = len(price)
    prob = pulp.LpProblem("pe_day", pulp.LpMinimize)
    buy = [pulp.LpVariable(f"buy_{t}", lowBound=0) for t in range(n)]
    chg = [pulp.LpVariable(f"chg_{t}", lowBound=0, upBound=P_MAX) for t in range(n)]
    dis = [pulp.LpVariable(f"dis_{t}", lowBound=0, upBound=P_MAX) for t in range(n)]
    cur = [pulp.LpVariable(f"cur_{t}", lowBound=0) for t in range(n)]
    soc = [pulp.LpVariable(f"soc_{t}", lowBound=E_MIN, upBound=E_MAX) for t in range(n)]
    mode = [pulp.LpVariable(f"mode_{t}", cat="Binary") for t in range(n)]  # 1 充电，0 放电

    prob += pulp.lpSum(float(price[t]) * buy[t] for t in range(n))

    for t in range(n):
        prob += buy[t] + float(pv[t]) + dis[t] == float(load[t]) + chg[t] + cur[t]
        prob += chg[t] <= P_MAX * mode[t]
        prob += dis[t] <= P_MAX * (1 - mode[t])
        prev = e_init if t == 0 else soc[t - 1]
        prob += soc[t] == prev + (ETA * chg[t] - dis[t] / ETA) * DT

    if TERMINAL_SOC is not None:
        prob += soc[n - 1] == TERMINAL_SOC

    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    assert pulp.LpStatus[status] == "Optimal", f"求解失败: {pulp.LpStatus[status]}"

    buy_v = np.array([v.value() for v in buy])
    chg_v = np.array([v.value() for v in chg])
    dis_v = np.array([v.value() for v in dis])
    cur_v = np.array([v.value() for v in cur])
    soc_v = np.array([v.value() for v in soc])

    # ---- 单日解校验 ----
    path = np.concatenate(([e_init], soc_v))
    assert (path <= E_MAX + 1e-6).all() and (path >= E_MIN - 1e-6).all(), "储电量越界"
    assert chg_v.max() <= P_MAX + 1e-6 and dis_v.max() <= P_MAX + 1e-6, "充放电功率越界"
    assert (np.minimum(chg_v, dis_v) < 1e-6).all(), "同一时段同时充放电"
    assert (buy_v >= -1e-9).all() and (cur_v >= -1e-9).all(), "购电或弃光为负"

    return buy_v, chg_v, dis_v, cur_v, soc_v


def emergency_purchase(
    buy: np.ndarray, chg: np.ndarray, dis: np.ndarray, load: np.ndarray, pv: np.ndarray
) -> np.ndarray:
    """计划固定后，按实际负荷/光伏算紧急购电量 (kWh)。

    储能充放电按计划执行，光伏盈余可以随时弃掉，因此只有"供电仍不足"才触发
    紧急购电。实际值与预测值相同时结果恒为 0。
    """
    shortfall = load * DT + chg * DT - pv * DT - dis * DT - buy * DT  # kWh
    return np.clip(shortfall, 0.0, None)


def load_data():
    """读取电价、预测与实际数据，切成 (天数, 144) 矩阵。

    返回 (price, time, load_pred, pv_pred, load_std, load_real, pv_real)。
    """
    price = pl.read_csv(PRICE_FILE)["price"].to_numpy()
    assert len(price) == SLOTS, "电价序列长度不是 144"

    df = pl.read_csv(PRED_FILE)
    assert df.height % SLOTS == 0, "行数不是 144 的整数倍"
    n_days = df.height // SLOTS

    def grid(frame: pl.DataFrame, col: str) -> np.ndarray:
        return frame[col].to_numpy().reshape(n_days, SLOTS)

    # 实际负荷/光伏（附件 2 整理结果），用于评估计划落地后的紧急购电量
    real = pl.read_csv(REAL_FILE)
    assert real.height == df.height, "实际数据与预测数据行数不一致"
    assert real["time"].to_list() == df["time"].to_list(), "实际数据与预测数据的时间戳不一致"

    return (
        price,
        df["time"].to_list(),
        grid(df, "load_pred"),
        grid(df, "photo_power_pred"),
        grid(df, "load_std"),
        grid(real, "load"),
        grid(real, "photo_power"),
    )


def run(
    price: np.ndarray,
    time: list[str],
    load_m: np.ndarray,
    pv_m: np.ndarray,
    load_real_m: np.ndarray,
    pv_real_m: np.ndarray,
    out_file: str,
    tag: str,
    solver=None,
) -> pl.DataFrame:
    """按给定的逐日负荷/光伏估计值求解全年计划，并按实际值评估紧急购电。

    load_m / pv_m 是决策所依据的估计值，load_real_m / pv_real_m 是事后评估用的
    实际值。策略之间的差别只体现在 load_m / pv_m 的构造（点估计、分位数、场景…），
    因此求解与评估共用本函数。

    solver 为单日求解函数，签名 (price, load, pv, e_init, day)，默认 solve_day。
    02_saa.py 传入带情景的随机规划求解器以复用本函数。
    """
    if solver is None:
        solver = solve_day
    n_days = len(load_m)
    rows: list[tuple] = []
    total_buy = total_em = total_cur = total_cost = total_em_cost = 0.0
    e_init = E_INIT  # 跨日衔接：当天 0:00 储电量 = 前一天 24:00 储电量

    for d in range(n_days):
        load, pv = load_m[d], pv_m[d]
        buy, chg, dis, cur, soc = solver(price, load, pv, e_init, d)
        e_init = float(soc[-1])
        # 计划充放电按约执行，实际负荷/光伏偏离预测时缺口由紧急购电补上。
        em = emergency_purchase(buy, chg, dis, load_real_m[d], pv_real_m[d])

        total_buy += buy.sum() * DT
        total_em += em.sum()
        total_cur += cur.sum() * DT
        total_cost += float(np.sum(price * buy * DT))
        total_em_cost += float(np.sum(price * em) * EMERGENCY_RATIO)  # em 已是 kWh

        date = time[d * SLOTS][:10]  # 当天首行时间戳（00:10）属于该日
        for t in range(SLOTS):
            rows.append(
                (
                    date,
                    time[d * SLOTS + t],
                    float(load[t]),
                    float(pv[t]),
                    float(load_real_m[d][t]),
                    float(pv_real_m[d][t]),
                    round(buy[t] * DT, 4),
                    round(em[t], 4),
                    round(chg[t] * DT, 4),
                    round(dis[t] * DT, 4),
                    round(cur[t] * DT, 4),
                    round(float(soc[t]), 4),
                )
            )

    out = pl.DataFrame(
        rows,
        schema=[
            "date",
            "time",
            "load",
            "photo_power",
            "load_actual",
            "photo_power_actual",
            "buy_kwh",
            "emergency_kwh",
            "charge_kwh",
            "discharge_kwh",
            "curtail_kwh",
            "soc_kwh",
        ],
        orient="row",
    )
    out.write_csv(out_file)

    print(f"[{tag}] {n_days} 天 × {SLOTS} 时段")
    print(f"[{tag}] 全年计划购电量 {total_buy:,.1f} kWh，计划购电费 {total_cost:,.1f} 元")
    print(f"[{tag}] 全年紧急购电量 {total_em:,.1f} kWh，涉及 "
          f"{out.filter(pl.col('emergency_kwh') > 0).height} 个时段，"
          f"紧急购电费 {total_em_cost:,.1f} 元（{EMERGENCY_RATIO:g} 倍电价）")
    print(f"[{tag}] 全年总购电费 {total_cost + total_em_cost:,.1f} 元")
    print(f"[{tag}] 弃光量 {total_cur:,.1f} kWh，期末储电量 {e_init:,.1f} kWh")

    print(f"\n表 3 指定日期紧急购电结果（{tag}）")
    for date in REPORT_DATES:
        day = out.filter(pl.col("date") == date)
        assert day.height == SLOTS, f"{date} 不在数据中"
        em_kwh = float(day["emergency_kwh"].sum())
        em_cost = float(np.sum(price * day["emergency_kwh"].to_numpy()) * EMERGENCY_RATIO)
        print(f"  {date}  紧急购电量 {em_kwh:>9.1f} kWh   紧急购电费 {em_cost:>10.1f} 元   "
              f"计划购电量 {float(day['buy_kwh'].sum()):>9.1f} kWh")

    print(f"\n[{tag}] 逐时段计划已写入 {out_file}")
    return out


def main() -> None:
    price, time, load_m, pv_m, _, load_real_m, pv_real_m = load_data()
    run(price, time, load_m, pv_m, load_real_m, pv_real_m, OUT_FILE, "PE")


if __name__ == "__main__":
    main()
