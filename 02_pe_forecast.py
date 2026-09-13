"""2026 年 CUMCM C 题 问题 2：点估计策略 + LightGBM 真实预测。

02_pe.py 的估计值来自 stable_02_pseudo_pred.csv——中心 7 天窗口的均值。那是"预测
模型落地前的占位物"：窗口含当天与之后 3 天，等于偷看了答案。本脚本换成
02_forecast.py 产出的 02_forecast.csv——逐日滚动重训、特征只用发布日之前的信息，
是真日前预测。求解与结算完全复用 02_pe.run()，两套只差数据来源。

取 horizon = 1 的行：发布日就是目标日当天 0:00，只用前一日及更早的信息，正好对应
题目"光伏与负荷只有一天前的预测值"。horizon = 2 是提前两天发布的预测，问题 2 的
日前决策用不上（要换成两天一决策，或做问题 3 的两日窗口时再用）。

计划窗口是预测覆盖的 334 天（2025-02-01 ~ 2025-12-31），储电量初值取
E_INIT = 6000 kWh，与 02_pe.py 全年窗口的起点一致；2025 年 1 月不在本窗口内。
02_forecast.csv 实际从 2025-01-16 起（多出的 16 天是 03_forecast.py 的预热段），
这里按 WINDOW_START 裁到 02-01。
"""

import importlib

import numpy as np
import polars as pl

pe = importlib.import_module("02_pe")

FORECAST_FILE = "02_forecast.csv"  # 02_forecast.py 产出的滚动预测长表
REAL_FILE = pe.REAL_FILE  # 附件 2 实际值，用于事后结算紧急购电
HORIZON = 1  # 取提前几天发布的预测：1 = 日前
OUT_FILE = "plan_02_pe_forecast.csv"

# 规划窗口起点。02_forecast.py 的 START 是 2025-01-16，比规划窗口早 16 天——那 16 天是给
# 03_forecast.py 的 r1/r3 扩张窗口做冷启动预热的，不进任何一份计划。所有读取器都从这里裁，
# 否则问题 4 的 assert pf["time"] == fc["time"]（04_forecast.csv 仍从 02-01 起）会挂。
WINDOW_START = "2025-02-01"


def load_forecast(horizon: int = HORIZON) -> dict:
    """读真实预测与实际值，按天切成 (天数, 144) 矩阵，返回字典。

    键：price, time, load, photo_power（均为 q50 点预测）, {name}_levels（分位表）,
    {name}_q（(K, 天数, 144) 的全部分位）, {name}_q16, {name}_q84, {name}_std,
    {name}_real。分位表从列名解析，改动预测端的分位配置不需要动这里。

    直接给分位数而不是只给 (μ, σ)：下游要用什么分布由它自己定（负荷正态、光伏 Beta），
    统一从 σ 出发等于强加正态假设。

    实际值按**日期对齐**后裁到预测覆盖的 334 天：预测只有 2025-02-01 起，实际值
    有整年，不能直接按行号对齐。
    """
    price = pl.read_csv(pe.PRICE_FILE)["price"].to_numpy()
    assert len(price) == pe.SLOTS, "电价序列长度不是 144"

    pred = (
        pl.read_csv(FORECAST_FILE)
        .filter((pl.col("horizon") == horizon) & (pl.col("day") >= WINDOW_START))
    )
    days = pred["day"].unique(maintain_order=True).to_list()
    assert pred.height == len(days) * pe.SLOTS, "同一目标日不是恰好 144 行"

    real = pl.read_csv(REAL_FILE)
    assert real.height % pe.SLOTS == 0, "实际值行数不是 144 的整数倍"
    real_days = [t[:10] for t in real["time"].gather_every(pe.SLOTS).to_list()]
    index = {d: k for k, d in enumerate(real_days)}
    rows = np.array([index[d] for d in days])

    def grid(frame: pl.DataFrame, col: str, order: np.ndarray | None = None):
        matrix = frame[col].to_numpy().reshape(-1, pe.SLOTS)
        return matrix if order is None else matrix[order]

    # 预测按天内时段顺序排列，实际值按天连续排列，逐格比对时段戳即可确认对齐
    time = pred["time"].to_list()
    slots = np.arange(pe.SLOTS)
    expected = real["time"].to_numpy()[rows[:, None] * pe.SLOTS + slots].ravel().tolist()
    assert time == expected, "预测与实际值的时段戳没对齐"

    # issue_days 与 days 逐日对齐（预测表按 issue_day 排序）：SAA 支线用它取光伏抽样
    # 上界——发行日之前的实际出力才是发布时刻可得的信息。
    out = {
        "price": price,
        "time": time,
        "days": days,
        "issue_days": pred["issue_day"].unique(maintain_order=True).to_list(),
    }
    assert len(out["issue_days"]) == len(days), "目标日与发行日数量不一致"
    for name in ("load", "photo_power"):
        # 分位表从列名读：中位数那一列就叫 load / photo_power，其余是 _q16 / _q05 …
        levels = tuple(
            sorted(
                0.50 if c == name else int(c[len(name) + 2 :]) / 100
                for c in pred.columns
                if c == name or c.startswith(f"{name}_q")
            )
        )
        out[f"{name}_levels"] = levels
        out[f"{name}_q"] = np.stack([grid(pred, name if lv == 0.50 else
                                          f"{name}_q{round(lv * 100):02d}") for lv in levels])
        out[name] = out[f"{name}_q"][levels.index(0.50)]
        out[f"{name}_q16"] = out[f"{name}_q"][levels.index(0.16)]
        out[f"{name}_q84"] = out[f"{name}_q"][levels.index(0.84)]
        out[f"{name}_std"] = (out[f"{name}_q84"] - out[f"{name}_q16"]) / 2.0
        out[f"{name}_real"] = grid(real, name, rows)
    return out


def main() -> None:
    fc = load_forecast()
    load_m, pv_m = fc["load"], fc["photo_power"]
    print(
        f"[PE-FC] 预测来自 {FORECAST_FILE}（horizon = {HORIZON}），"
        f"{len(load_m)} 天 {fc['time'][0][:10]} ~ {fc['time'][-1][:10]}"
    )
    print(
        f"[PE-FC] 负荷估计均值 {load_m.mean():,.1f} kW（实际 {fc['load_real'].mean():,.1f} kW），"
        f"光伏估计均值 {pv_m.mean():,.1f} kW（实际 {fc['photo_power_real'].mean():,.1f} kW）"
    )
    pe.run(fc["price"], fc["time"], load_m, pv_m, fc["load_real"], fc["photo_power_real"],
           OUT_FILE, "PE-FC")


if __name__ == "__main__":
    main()
