"""2026 年 CUMCM C 题 问题 1：线性规划精确解（pulp + CBC）。

模型（见对话中的数学描述）：
    min  Σ price_t · buy_t · Δ
    s.t. buy_t + pv_t + d_t = load_t + c_t + cur_t     (功率平衡, 不向电网卖电)
         E_t = E_{t-1} + (η·c_t - d_t/η)·Δ             (SOC 递推)
         E_min ≤ E_t ≤ E_max                            (容量)
         0 ≤ c_t, d_t ≤ P                               (充放电功率)
         c_t ≤ P·y_t, d_t ≤ P·(1-y_t), y_t ∈ {0,1}      (禁止同时充放电)
         E_144 = E_0                                    (终端回到 6000)

0-1 变量 y_t 是必须的：只写成 LP 时求解器可能返回同一时段既充电又放电的解，
物理上不可行，还会虚增储能吞吐量，把该弃的光"充进去再放出来"消化掉。

单位：功率 kW，电量 kWh，电价 元/kWh，时段长度 DT = 1/6 h。
"""

import numpy as np
import polars as pl
import pulp

DT = 1 / 6
P_MAX = 5000.0
E_MAX = 10800.0
E_MIN = 1200.0
E_INIT = 6000.0
ETA = 0.9

df = pl.read_csv("./stable_01.csv")
price = df["price"].to_numpy()
load = df["load"].to_numpy()
pv = df["photo_power"].to_numpy()
n = df.height

prob = pulp.LpProblem("cumcm_c_q1", pulp.LpMinimize)

# 购电量按 kWh 建模，目标系数直接是电价。
buy = [pulp.LpVariable(f"buy_{t}", lowBound=0) for t in range(n)]
chg = [pulp.LpVariable(f"chg_{t}", lowBound=0, upBound=P_MAX) for t in range(n)]
dis = [pulp.LpVariable(f"dis_{t}", lowBound=0, upBound=P_MAX) for t in range(n)]
cur = [pulp.LpVariable(f"cur_{t}", lowBound=0) for t in range(n)]
soc = [pulp.LpVariable(f"soc_{t}", lowBound=E_MIN, upBound=E_MAX) for t in range(n)]
mode = [pulp.LpVariable(f"mode_{t}", cat="Binary") for t in range(n)]  # 1 充电，0 放电

prob += pulp.lpSum(float(price[t]) * buy[t] for t in range(n))

for t in range(n):
    # 交流侧功率平衡（kW）：购电 + 光伏 + 放电 = 负荷 + 充电 + 弃光
    prob += buy[t] + float(pv[t]) + dis[t] == float(load[t]) + chg[t] + cur[t]
    # 同一时段只能充电或放电，不能同时进行
    prob += chg[t] <= P_MAX * mode[t]
    prob += dis[t] <= P_MAX * (1 - mode[t])
    # 储能电量递推（kWh）
    prev = E_INIT if t == 0 else soc[t - 1]
    prob += soc[t] == prev + (ETA * chg[t] - dis[t] / ETA) * DT

prob += soc[n - 1] == E_INIT  # 24:00 储电量 = 0:00 储电量

status = prob.solve(pulp.PULP_CBC_CMD(msg=0))
assert pulp.LpStatus[status] == "Optimal", f"求解失败: {pulp.LpStatus[status]}"

buy_v = np.array([v.value() for v in buy])
chg_v = np.array([v.value() for v in chg])
dis_v = np.array([v.value() for v in dis])
cur_v = np.array([v.value() for v in cur])
soc_v = np.array([v.value() for v in soc])
soc_path = np.concatenate(([E_INIT], soc_v))

cost = float(np.sum(price * buy_v * DT))
cost_base = float(np.sum(price * np.clip(load - pv, 0, None) * DT))

# ---- 校验 ----
assert (soc_path <= E_MAX + 1e-6).all() and (soc_path >= E_MIN - 1e-6).all(), "储电量越界"
assert abs(soc_path[-1] - E_INIT) < 1e-6, "24:00 储电量不等于 6000"
assert chg_v.max() <= P_MAX + 1e-6 and dis_v.max() <= P_MAX + 1e-6, "充放电功率越界"
assert (buy_v + pv + dis_v >= load - 1e-6).all(), "供电低于负荷"
assert (np.minimum(chg_v, dis_v) < 1e-6).all(), "同时充放电"
assert cur_v.min() >= -1e-6, "弃光为负"

print(f"[LP] 全天购电量 {buy_v.sum() * DT:,.1f} kWh，购电费 {cost:,.1f} 元")
print(f"[LP] 不装储能购电费 {cost_base:,.1f} 元，节省 {cost_base - cost:,.1f} 元")
print(f"[LP] 充电 {chg_v.sum() * DT:,.1f} kWh，放电 {dis_v.sum() * DT:,.1f} kWh，"
      f"弃光 {cur_v.sum() * DT:,.1f} kWh")
print(f"[LP] 0:00 储电量 {soc_path[0]:,.1f} kWh，24:00 储电量 {soc_path[-1]:,.1f} kWh，"
      f"峰值 {soc_path.max():,.1f} kWh，谷值 {soc_path.min():,.1f} kWh")


def period_index(start: str) -> int:
    """按"时段起点"取行号：表中时间戳是时段终点，故 10:00 对应行 10:10。"""
    h, m = map(int, start.split(":"))
    return (h * 60 + m) // 10


print("\n表 1 指定时段购电量 (kWh)")
for start in ["10:00", "12:00", "14:00", "16:00", "18:00", "20:00"]:
    i = period_index(start)
    print(f"  {start}-{df['time'][i]:>6}: {buy_v[i] * DT:>8.1f}")

print("\n表 2 储能充放电量 (kWh)")
for a, b in [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]:
    i, j = a * 6, b * 6
    print(f"  {a:02d}:00-{b:02d}:00  充电 {chg_v[i:j].sum() * DT:>9.1f}   "
          f"放电 {dis_v[i:j].sum() * DT:>9.1f}")
print(f"  0:00 储电量 {soc_path[0]:,.1f} kWh，24:00 储电量 {soc_path[-1]:,.1f} kWh")

plan = df.with_columns(
    buy_kwh=pl.Series(buy_v * DT).round(4),
    charge_kwh=pl.Series(chg_v * DT).round(4),
    discharge_kwh=pl.Series(dis_v * DT).round(4),
    curtail_kwh=pl.Series(cur_v * DT).round(4),
    soc_kwh=pl.Series(soc_v).round(4),
)
plan.write_csv("plan_01_pulp.csv")
print("\n逐时段计划已写入 plan_01_pulp.csv")
