"""2026 年 CUMCM C 题 问题 3：分阶段购电策略（点估计）。

问题 3 在问题 2 的基础上给储能购电加了一层**计划 / 调整**的合同结构：

  - 0:00 用当时的预报把当天 144 个时段的计划购电量 buy^plan 一次定死；
  - 6:00、12:00、18:00 各拿到一份新预报，可以对**尚未执行的时段**重新规划调整购电量
    buy^adj（发布时刻之前的时段已经执行，改不了）；
  - 计划量高于调整量的部分按交易时刻电价的 50% 计违约费，调整量高于计划量的部分
    按 1.5 倍计价。

记 δ⁺ − δ⁻ = buy^adj − buy^plan（δ⁺, δ⁻ ≥ 0）。该时段实际结算的费用是

    price·buy^plan·Δ + price·(1.5·δ⁺ − 0.5·δ⁻)·Δ

两种读法都归到这个式子：把最终结算写成"按调整量付款、再对少买的部分补 50% 违约费"
是 price·buy^adj + 0.5·price·(buy^plan − buy^adj) = price·(buy^plan − 0.5δ⁻)；写成
"按计划量付款、再对多买的部分补 1.5 倍"是 price·buy^plan + 1.5·price·δ⁺。

LP 里不必再加 0-1 变量强制 δ⁺δ⁻ = 0：给定 buy，把 δ⁺ = δ⁻ + (buy − buy^plan) 代进
目标，多买时 δ⁺ 系数为正、少买时 δ⁻ 系数为负，最优解自然只会让其中一个为正。

**逐阶段短视**：6:00 求解时不知道 12:00 会再改一次，各阶段只按手上的预报优化自己
余下的时段。后一阶段覆盖前一阶段的决策，最终结果取每个时段最后一次决策。这是
"预报随时更新、决策只能向前看"的真实约束，不是近似取舍。

储能不走合同、也不计费：各阶段求解时的充放电量只是当时预测下的调度，实际执行时
按 02_pe.dispatch_realized() 用实际负荷/光伏重新调度——能存就存、能放就放，最后
才紧急购电。计划与调整真正定死的是**购电量**。

费用三块：计划购电费 Σ price·buy^plan·Δ、调整相关费 Σ price·(1.5δ⁺ − 0.5δ⁻)·Δ、
紧急购电费 Σ 5·price·em。紧急购电量按实际负荷/光伏事后结算。

各阶段的功率平衡取等式（按该时刻的预测值平衡），因此计划本身不含紧急购电的口子，
与问题 2 的口径一致。

单位与问题 2 相同：功率 kW，电量 kWh，电价 元/kWh，Δ = 1/6 h。
"""

import importlib
import time as _time

import numpy as np
import polars as pl
import pulp

pe = importlib.import_module("02_pe")

DT = pe.DT
P_MAX = pe.P_MAX
E_MAX = pe.E_MAX
E_MIN = pe.E_MIN
E_INIT = pe.E_INIT
ETA = pe.ETA
SLOTS = pe.SLOTS

EMERGENCY_RATIO = 5.0  # 紧急购电电价 = 交易时刻电价的 5 倍
BREACH_RATIO = 0.5  # 计划量高于调整量：违约电价 = 交易时刻电价的 50%
EXCESS_RATIO = 1.5  # 调整量高于计划量：超出部分 = 交易时刻电价的 1.5 倍

ISSUE_HOURS = (0, 6, 12, 18)  # 附件 3 的发布时刻
PER_HOUR = 6

PRED_FILE = "stable_03_pseudo_pred.csv"  # 问题 3 伪预测（逐发布时刻）
REAL_FILE = "stable_02_combined.csv"  # 附件 2 实际值，用于评估紧急购电
PRICE_FILE = "stable_01.csv"  # 附件 1 电价，每天相同
OUT_FILE = "plan_03_pe.csv"

REPORT_DATES = pe.REPORT_DATES


def load_data():
    """读问题 3 伪预测，整理成 (365, 4, 144) 张量（第 2 轴是发布时刻序号）。

    发布时刻之前的时段置 NaN：那些格子该发布时刻管不到，谁读谁负责判断。
    返回 (price, time, load_pred, pv_pred, load_std, pv_std, load_real, pv_real)。
    """
    price = pl.read_csv(PRICE_FILE)["price"].to_numpy()
    assert len(price) == SLOTS, "电价序列长度不是 144"

    df = pl.read_csv(PRED_FILE)
    days = sorted(df["day"].unique().to_list())
    assert len(days) == 365, "天数不是 365"
    day_idx = {d: i for i, d in enumerate(days)}
    iss_idx = {h: i for i, h in enumerate(ISSUE_HOURS)}

    shape = (len(days), len(ISSUE_HOURS), SLOTS)
    load = np.full(shape, np.nan)
    pv = np.full(shape, np.nan)
    load_sd = np.full(shape, np.nan)
    pv_sd = np.full(shape, np.nan)
    for i, row in enumerate(
        zip(
            df["day"].to_list(), df["issue_hour"].to_list(), df["slot"].to_list(),
            df["load_pred"].to_list(), df["load_std"].to_list(),
            df["photo_power_pred"].to_list(), df["photo_power_std"].to_list(),
        )
    ):
        d, ih, t, lo, ls, p, ps = row
        j, k = day_idx[d], iss_idx[ih]
        load[j, k, t], load_sd[j, k, t] = lo, ls
        pv[j, k, t], pv_sd[j, k, t] = p, ps
    assert np.isfinite(load).sum() == len(days) * (SLOTS + 108 + 72 + 36), "负荷覆盖格数不对"
    assert np.isfinite(pv).sum() == np.isfinite(load).sum(), "负荷与光伏覆盖格数不一致"

    # 每天 144 个时间戳：取 0:00 发布那一档（它覆盖全天）
    ts = df.filter(pl.col("issue_hour") == 0).sort(["day", "slot"])["time"].to_list()
    assert len(ts) == len(days) * SLOTS, "时间戳数量不对"

    real = pl.read_csv(REAL_FILE)
    assert real.height == len(ts), "实际数据行数不对"
    assert real["time"].to_list() == ts, "实际数据与预测数据的时间戳不一致"
    n = len(days)

    def grid(frame: pl.DataFrame, col: str) -> np.ndarray:
        return frame[col].to_numpy().reshape(n, SLOTS)

    return (
        price, ts,
        load, pv, load_sd, pv_sd,
        grid(real, "load"), grid(real, "photo_power"),
    )


def solve_stage(
    price: np.ndarray,
    load: np.ndarray,
    pv: np.ndarray,
    e_init: float,
    buy_plan: np.ndarray | None,
    s: int,
):
    """求解从第 s 格到日末的剩余时段。

    s == 0 时是 0:00 的计划问题，目标为计划购电费，buy_plan 忽略。
    s > 0 时是调整问题，目标为调整相关费用，buy_plan 是当天全 144 格的计划量。

    返回窗口内的 (buy, chg, dis, cur, soc)，功率单位 kW，soc 单位 kWh。
    """
    n = SLOTS - s
    plan = None if s == 0 else buy_plan[s:]
    prob = pulp.LpProblem("stage", pulp.LpMinimize)
    buy = [pulp.LpVariable(f"buy_{t}", lowBound=0) for t in range(n)]
    chg = [pulp.LpVariable(f"chg_{t}", lowBound=0, upBound=P_MAX) for t in range(n)]
    dis = [pulp.LpVariable(f"dis_{t}", lowBound=0, upBound=P_MAX) for t in range(n)]
    cur = [pulp.LpVariable(f"cur_{t}", lowBound=0) for t in range(n)]
    soc = [pulp.LpVariable(f"soc_{t}", lowBound=E_MIN, upBound=E_MAX) for t in range(n)]
    mode = [pulp.LpVariable(f"mode_{t}", cat="Binary") for t in range(n)]
    full = [pulp.LpVariable(f"full_{t}", cat="Binary") for t in range(n)]  # 1 = 本时段末已顶格
    pmax = [pulp.LpVariable(f"pmax_{t}", cat="Binary") for t in range(n)]  # 1 = 本时段充电已满功率

    if s == 0:
        prob += pulp.lpSum(float(price[t]) * buy[t] for t in range(n))
    else:
        up = [pulp.LpVariable(f"dplus_{t}", lowBound=0) for t in range(n)]
        dn = [pulp.LpVariable(f"dminus_{t}", lowBound=0) for t in range(n)]
        prob += pulp.lpSum(
            float(price[s + t]) * (EXCESS_RATIO * up[t] - BREACH_RATIO * dn[t])
            for t in range(n)
        )

    for t in range(n):
        prob += buy[t] + float(pv[t]) + dis[t] == float(load[t]) + chg[t] + cur[t]
        prob += chg[t] <= P_MAX * mode[t]
        prob += dis[t] <= P_MAX * (1 - mode[t])
        prev = e_init if t == 0 else soc[t - 1]
        prob += soc[t] == prev + (ETA * chg[t] - dis[t] / ETA) * DT
        if s > 0:
            prob += up[t] - dn[t] == buy[t] - float(plan[t])

        # 能存就不丢，语义同 02_pe.solve_day
        prob += soc[t] >= E_MAX - (E_MAX - E_MIN) * (1 - full[t])
        prob += chg[t] >= P_MAX - P_MAX * (1 - pmax[t])
        prob += cur[t] <= pe.CUR_BIG_M * (full[t] + pmax[t])

    status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
    assert pulp.LpStatus[status] == "Optimal", f"求解失败: {pulp.LpStatus[status]}"

    vals = [
        np.array([v.value() for v in block]) for block in (buy, chg, dis, cur, soc)
    ]
    buy_v, chg_v, dis_v, cur_v, soc_v = vals

    # ---- 单阶段解校验 ----
    path = np.concatenate(([e_init], soc_v))
    assert (path <= E_MAX + 1e-6).all() and (path >= E_MIN - 1e-6).all(), "储电量越界"
    assert chg_v.max() <= P_MAX + 1e-6 and dis_v.max() <= P_MAX + 1e-6, "充放电功率越界"
    assert (np.minimum(chg_v, dis_v) < 1e-6).all(), "同一时段同时充放电"
    assert (buy_v >= -1e-9).all() and (cur_v >= -1e-9).all(), "购电或弃光为负"

    # 能存就不丢：弃光只允许出现在储能确实吸收不了的时段
    spill = cur_v > 1e-6
    assert (
        (soc_v[spill] >= E_MAX - 1e-6) | (chg_v[spill] >= P_MAX - 1e-6)
    ).all(), "储能尚可吸收却弃光"
    return buy_v, chg_v, dis_v, cur_v, soc_v


def solve_day(
    price: np.ndarray,
    load_m: np.ndarray,
    pv_m: np.ndarray,
    e_init: float,
    day: int = 0,
    use_adjust: bool = True,
):
    """按 0:00 计划、6/12/18 调整的顺序求解一天。

    load_m / pv_m 是 (4, 144) 的逐发布时刻估计值。返回
    (buy_plan, buy_final, chg, dis, cur, soc)，均为长度 144 的数组（kW / kWh）。

    day 为日序号，本函数不使用，仅为与 02_pe.solve_day / 02_saa.py 情景求解器的
    统一签名保留——03_saa_forecast.py 的随机规划求解器要用它取当天的分位数。

    use_adjust=False 时只做 0:00 的计划、不看后续预报，用作"不引入其他时刻预报"
    的对照基线（题目要求分析是否需要调整购电策略）。此时 buy_final ≡ buy_plan。
    """
    buy_final = np.zeros(SLOTS)
    chg = np.zeros(SLOTS)
    dis = np.zeros(SLOTS)
    cur = np.zeros(SLOTS)
    soc = np.zeros(SLOTS)
    buy_plan = None

    stages = ISSUE_HOURS if use_adjust else ISSUE_HOURS[:1]
    for k, ih in enumerate(stages):
        s = ih * PER_HOUR
        e0 = e_init if k == 0 else float(soc[s - 1])
        b, c, d, u, e = solve_stage(price, load_m[k, s:], pv_m[k, s:], e0, buy_plan, s)
        buy_final[s:], chg[s:], dis[s:], cur[s:], soc[s:] = b, c, d, u, e
        if k == 0:
            buy_plan = buy_final.copy()

    assert buy_plan is not None
    return buy_plan, buy_final, chg, dis, cur, soc


def run(
    price: np.ndarray,
    ts: list[str],
    load_m: np.ndarray,
    pv_m: np.ndarray,
    load_real_m: np.ndarray,
    pv_real_m: np.ndarray,
    out_file: str,
    tag: str,
    use_adjust: bool = True,
    solver=None,
    price_real: np.ndarray | None = None,
) -> pl.DataFrame:
    """按给定的逐发布时刻估计值求解全年，并按实际值结算三类费用。

    load_m / pv_m 为 (天数, 4, 144)，策略之间的差别只体现在这两个张量的构造，
    因此 03_quantile.py 复用本函数。out_file 为空串时只算不写。

    price 是**决策口径**的电价：问题 3 是附件 1 的固定电价，形状 (144,)；问题 4 的
    波动电价按日给出，形状 (天数, 144)。price_real 是**结算口径**的实际电价，形状
    同上，缺省与 price 相同（问题 3 里电价事先已知，两个口径重合）。问题 4 只预测到
    电价的中位数，实际按当天真实电价付款，两者必须分开算——计划购电费、调整相关费与
    紧急购电费（按交易时刻电价的 5 倍）都走结算价。

    use_adjust=False 是"不引入其他时刻预报"的对照：只做 0:00 计划、不调整，
    因此调整相关费用为 0，紧急购电量按计划量结算。两者的差额就是调整策略的收益。

    solver 为单日求解函数，签名 (price, load_m, pv_m, e_init, day, use_adjust)，
    默认 solve_day。03_saa_forecast.py 传入分阶段随机规划求解器以复用本函数
    （该求解器只用到各阶段的购电量）。
    """
    if solver is None:
        solver = solve_day
    n_days = len(load_m)

    def daily(p, name: str) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        assert p.ndim in (1, 2), f"{name} 的形状应为 (144,) 或 (天数, 144)"
        return np.broadcast_to(p, (n_days, SLOTS))

    price = daily(price, "price")
    price_real = price if price_real is None else daily(price_real, "price_real")

    rows: list[tuple] = []
    plan_kwh = plan_cost = dev_cost = em_cost = em_kwh = cur_kwh = 0.0
    up_kwh = dn_kwh = 0.0
    e_init = E_INIT

    for d in range(n_days):
        # 计划/调整只定购电量 buy 和弃光量 cur；充放电由实际调度按实际负荷/光伏重定。
        buy_plan, buy, _, _, _, _ = solver(
            price[d], load_m[d], pv_m[d], e_init, d, use_adjust
        )
        chg, dis, cur, em, soc = pe.dispatch_realized(
            buy, load_real_m[d], pv_real_m[d], e_init
        )
        e_init = float(soc[-1])  # 次日 0:00 的储电量是实际值

        delta = buy - buy_plan
        up = np.clip(delta, 0.0, None)
        dn = np.clip(-delta, 0.0, None)
        assert (np.minimum(up, dn) < 1e-6).all(), "同一时段同时上调和下调"

        plan_kwh += buy_plan.sum() * DT
        up_kwh += up.sum() * DT
        dn_kwh += dn.sum() * DT
        cur_kwh += cur.sum()  # dispatch 已折算成 kWh
        em_kwh += em.sum()
        # 三类费用一律按结算价：问题 3 里两个口径重合，问题 4 里实际电价才是真付的钱
        plan_cost += float(np.sum(price_real[d] * buy_plan * DT))
        dev_cost += float(np.sum(price_real[d] * (EXCESS_RATIO * up - BREACH_RATIO * dn) * DT))
        em_cost += float(np.sum(price_real[d] * em) * EMERGENCY_RATIO)

        date = ts[d * SLOTS][:10]
        for t in range(SLOTS):
            rows.append(
                (
                    date,
                    ts[d * SLOTS + t],
                    float(load_m[d, 0, t]),
                    float(pv_m[d, 0, t]),
                    float(load_real_m[d][t]),
                    float(pv_real_m[d][t]),
                    round(float(buy_plan[t]) * DT, 4),
                    round(float(buy[t]) * DT, 4),
                    round(float(up[t]) * DT, 4),
                    round(float(dn[t]) * DT, 4),
                    round(float(em[t]), 4),
                    round(float(chg[t]) * DT, 4),
                    round(float(dis[t]) * DT, 4),
                    round(float(cur[t]), 4),
                    round(float(soc[t]), 4),
                )
            )

    out = pl.DataFrame(
        rows,
        schema=[
            "date", "time", "load", "photo_power", "load_actual", "photo_power_actual",
            "buy_plan_kwh", "buy_adj_kwh", "delta_up_kwh", "delta_down_kwh",
            "emergency_kwh", "charge_kwh", "discharge_kwh", "curtail_kwh", "soc_kwh",
        ],
        orient="row",
    )
    if out_file:
        out.write_csv(out_file)

    print(f"[{tag}] {n_days} 天 × {SLOTS} 时段，"
          f"{len(ISSUE_HOURS) if use_adjust else 1} 个决策时刻")
    print(f"[{tag}] 计划购电量 {plan_kwh:,.1f} kWh，计划购电费 {plan_cost:,.1f} 元")
    print(f"[{tag}] 上调 {up_kwh:,.1f} kWh / 下调 {dn_kwh:,.1f} kWh"
          f"（合计 {up_kwh + dn_kwh:,.1f} kWh，占计划量 "
          f"{100 * (up_kwh + dn_kwh) / plan_kwh:.2f}%）")
    print(f"[{tag}] 调整相关费用 {dev_cost:,.1f} 元")
    print(f"[{tag}] 紧急购电量 {em_kwh:,.1f} kWh，紧急购电费 {em_cost:,.1f} 元")
    print(f"[{tag}] 全年总购电费 {plan_cost + dev_cost + em_cost:,.1f} 元"
          f"（计划 {plan_cost:,.0f} + 调整 {dev_cost:,.0f} + 紧急 {em_cost:,.0f}）")
    print(f"[{tag}] 弃光量 {cur_kwh:,.1f} kWh，期末储电量 {e_init:,.1f} kWh")

    print(f"\n表 3 指定日期结果（{tag}）")
    for date in REPORT_DATES:
        day = out.filter(pl.col("date") == date)
        assert day.height == SLOTS, f"{date} 不在数据中"
        em = day["emergency_kwh"].to_numpy()
        print(f"  {date}  紧急购电 {em.sum():>9.1f} kWh（{int((em > 0).sum()):>3d} 个时段）  "
              f"计划 {float(day['buy_plan_kwh'].sum()):>9.1f} kWh  "
              f"调整 {float(day['buy_adj_kwh'].sum()):>9.1f} kWh  "
              f"上调 {float(day['delta_up_kwh'].sum()):>8.1f} / "
              f"下调 {float(day['delta_down_kwh'].sum()):>8.1f} kWh")

    print(f"\n[{tag}] 逐时段计划已写入 {out_file}" if out_file else "")
    return out


def main() -> None:
    price, ts, load, pv, _, _, load_real, pv_real = load_data()
    t0 = _time.perf_counter()
    out = run(price, ts, load, pv, load_real, pv_real, OUT_FILE, "PE3")

    # 题目要求分析"是否需要引入其他时刻的预报制定调整购电策略"：跑一遍只用 0:00
    # 预报、完全不调整的对照，两者总费用之差就是调整策略的净收益。
    base = run(price, ts, load, pv, load_real, pv_real, "", "PE3-不调整",
               use_adjust=False)

    def total(frame: pl.DataFrame) -> tuple[float, float, float]:
        plan = float((frame["buy_plan_kwh"] * price_tiled).sum())
        dev = float(
            (frame["delta_up_kwh"] * price_tiled).sum() * EXCESS_RATIO
            - (frame["delta_down_kwh"] * price_tiled).sum() * BREACH_RATIO
        )
        em = float((frame["emergency_kwh"] * price_tiled).sum()) * EMERGENCY_RATIO
        return plan + dev + em, dev, em

    price_tiled = np.tile(price, len(load))
    adj_total, adj_dev, adj_em = total(out)
    base_total, _, base_em = total(base)
    print("\n[PE3] 调整 vs 不调整（同一套 0:00 计划，唯一差别是后续时刻要不要动）")
    print(f"        不调整：总费用 {base_total:,.1f} 元（紧急购电费 {base_em:,.1f}）")
    print(f"        调整后：总费用 {adj_total:,.1f} 元"
          f"（调整费 {adj_dev:,.1f} + 紧急购电费 {adj_em:,.1f}）")
    print(f"        收益 {base_total - adj_total:,.1f} 元"
          f"（{100 * (base_total - adj_total) / base_total:.3f}%）")
    print(f"[PE3] 用时 {_time.perf_counter() - t0:,.0f} s")


if __name__ == "__main__":
    main()
