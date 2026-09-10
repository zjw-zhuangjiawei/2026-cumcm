"""2026 年 CUMCM C 题 问题 1：微网购电与储能充放电计划。

算法思路（贪心）：

1. 逐时段计算 gap = load - photo_power。gap > 0 为缺口，gap < 0 为光伏盈余。
2. 把每个时段看成两类能源：光伏盈余（成本 0）与电网购电（成本 = 该时段电价）。
   储能负责把能源从"充电时段"搬到"缺口时段"，往返效率为 0.9 × 0.9。
   因此从时段 s 取电送到时段 u 的单位成本为 price[s] / 0.9²，
   只要它低于 price[u]，这笔"低买高放"就是赚的。
3. 缺口时段按电价从高到低处理（最贵的缺口优先找能源），
   每个缺口挑"送到负荷成本"最低、且储能还搬得动的充电时段。
4. 每一笔搬运都同时增加充电量与放电量（电池侧电量相等），
   因此 24:00 储电量自动回到 6000，且过程不违反容量与功率约束。

单位：功率 kW，电量 kWh，电价 元/kWh，时段长度 DT = 1/6 h。
"""

import numpy as np
import polars as pl

DT = 1 / 6  # 时段长度 (h)
P_MAX = 5000.0  # 储能最大充放电功率 (kW)
E_MAX = 10800.0  # 储电量上限 (kWh)
E_MIN = 1200.0  # 储电量下限 (kWh)
E_INIT = 6000.0  # 0:00 与 24:00 的储电量 (kWh)
ETA = 0.9  # 充电效率 = 放电效率 = 90%
EPS = 1e-6

df = pl.read_csv("./stable_01.csv")
price = df["price"].to_numpy()
load = df["load"].to_numpy()
pv = df["photo_power"].to_numpy()
n = df.height


def soc_path(chg, dis):
    """储能电量轨迹，长度 n+1，soc[0] = 0:00 储电量，soc[n] = 24:00 储电量。"""
    return E_INIT + np.concatenate(([0.0], np.cumsum((ETA * chg - dis / ETA) * DT)))


def solve(price, load, pv):
    """返回 (buy, chg, dis, curtailed)：购电功率、充电功率、放电功率、弃光电量。"""
    gap = load - pv
    need = np.clip(gap, 0.0, None) * DT  # 还差多少电量 (kWh)
    surplus = np.clip(-gap, 0.0, None) * DT  # 光伏盈余电量 (kWh)

    chg = np.zeros(n)
    dis = np.zeros(n)

    # 可选能源：[单位成本 元/kWh, 时段, 可用电量 kWh]，按成本升序使用。
    # 盈余时段先免费充（受功率限制），剩余充电能力才需要买电。
    src = []
    for t in range(n):
        free = min(surplus[t], P_MAX * DT)
        if free > EPS:
            src.append([0.0, t, free])
        paid = P_MAX * DT - free
        if paid > EPS:
            src.append([price[t], t, paid])
    src.sort(key=lambda s: s[0])

    for u in np.argsort(-price):
        if gap[u] <= 0:
            continue  # 无缺口，无需放电
        for s in src:
            if need[u] <= EPS:
                break
            cost, t, cap = s
            if t == u or cap <= EPS:
                continue
            if cost / ETA**2 >= price[u]:
                break  # 能源已比缺口电价贵，后面的只会更贵
            # 可搬运量：受充电功率、放电功率、剩余缺口、以及容量轨迹限制。
            x = min(
                cap,
                need[u] / ETA**2,
                (P_MAX - chg[t]) * DT,
                (P_MAX - dis[u]) * DT / ETA**2,
            )
            e = soc_path(chg, dis)  # 电池侧增量 = ETA * x
            if t < u:  # 先充后放：容量上限卡在 [t, u] 区间
                x = min(x, (E_MAX - e[t + 1 : u + 1].max()) / ETA)
            else:  # 先放后充（借用电量，之后补回）：下限卡在 [u, t] 区间
                x = min(x, (e[u + 1 : t + 1].min() - E_MIN) / ETA)
            if x <= EPS:
                continue
            chg[t] += x / DT
            dis[u] += ETA**2 * x / DT
            need[u] -= ETA**2 * x
            s[2] -= x

    buy = np.clip(gap + chg - dis, 0.0, None)  # 购电功率 (kW)
    curtailed = np.clip(-(gap + chg - dis), 0.0, None) * DT  # 未入储的光伏盈余
    return buy, chg, dis, curtailed


buy, chg, dis, curtailed = solve(price, load, pv)

# ---- 校验：容量、功率、末端储电量、供电不小于负荷 ----
soc = soc_path(chg, dis)
assert (soc <= E_MAX + 1e-6).all() and (soc >= E_MIN - 1e-6).all(), "储电量越界"
assert abs(soc[-1] - E_INIT) < 1e-6, "24:00 储电量不等于 6000"
assert chg.max() <= P_MAX + 1e-6 and dis.max() <= P_MAX + 1e-6, "充放电功率越界"
assert (buy >= -1e-9).all() and (dis <= np.clip(load - pv, 0, None) + 1e-6).all(), "放电超过缺口"
assert (buy + pv + dis >= load - 1e-6).all(), "供电低于负荷"

cost_buy = float(np.sum(price * buy * DT))
cost_base = float(np.sum(price * np.clip(load - pv, 0, None) * DT))

print(f"全天购电量 {buy.sum() * DT:,.1f} kWh，购电费 {cost_buy:,.1f} 元")
print(f"不装储能（全部直接购电）购电费 {cost_base:,.1f} 元，节省 {cost_base - cost_buy:,.1f} 元")
print(f"充电 {chg.sum() * DT:,.1f} kWh，放电 {dis.sum() * DT:,.1f} kWh，弃光 {curtailed.sum():,.1f} kWh")
print(f"0:00 储电量 {soc[0]:,.1f} kWh，24:00 储电量 {soc[-1]:,.1f} kWh，"
      f"储电量峰值 {soc.max():,.1f} kWh，谷值 {soc.min():,.1f} kWh")


def period_index(start: str) -> int:
    """按"时段起点"取行号：表中时间戳是时段终点，故 10:00 对应行 10:10。"""
    h, m = map(int, start.split(":"))
    return (h * 60 + m) // 10


# 表 1：指定时段购电量
print("\n表 1 指定时段购电量 (kWh)")
for start in ["10:00", "12:00", "14:00", "16:00", "18:00", "20:00"]:
    i = period_index(start)
    print(f"  {start}-{df['time'][i]:>6}: {buy[i] * DT:>8.1f}")

# 表 2：储能充放电量（4 小时一段）与 0:00 / 24:00 储电量
print("\n表 2 储能充放电量 (kWh)")
for a, b in [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]:
    i, j = a * 6, b * 6
    print(f"  {a:02d}:00-{b:02d}:00  充电 {chg[i:j].sum() * DT:>9.1f}   放电 {dis[i:j].sum() * DT:>9.1f}")
print(f"  0:00 储电量 {soc[0]:,.1f} kWh，24:00 储电量 {soc[-1]:,.1f} kWh")

plan = df.with_columns(
    buy_kwh=(pl.Series(buy) * DT).round(4),
    charge_kwh=(pl.Series(chg) * DT).round(4),
    discharge_kwh=(pl.Series(dis) * DT).round(4),
    soc_kwh=pl.Series(soc[:n]).round(4),
)
plan.write_csv("plan_01.csv")
print("\n逐时段计划已写入 plan_01.csv")
