"""2026 年 CUMCM C 题 问题 4-2：波动电价下的点估计策略。

问题 4 是在**实时波动的电价**下重算问题 2 与问题 3。本脚本对应"问题 2 那一支"：
决策结构、储能约束、紧急购电结算与 02_pe.py 完全一致，只把附件 1 的固定电价换成
附件 4 的逐时电价，并用电价预测（04_forecast.csv）作决策依据。

决策口径与结算口径必须分开，这是本脚本与问题 2 的唯一实质差别：

  - **决策口径**：0:00 定计划时只拿到电价预测，LP 的目标函数按预测电价写（取 q50）；
  - **结算口径**：实际购电按**实际电价**付款（Σ price_real·buy·Δ），紧急购电按实际
    电价的 5 倍（Σ 5·price_real·em）。实际电价在计划定死之后才揭晓。

问题 2 里两者重合（电价每天相同、事先已知），所以 02_pe.run() 原本只收一个 price；
这里通过 price_real 参数把结算价格单独传进去，输出表仍按实际口径结算。

负荷与光伏沿用问题 2 的那一套预测（02_forecast.csv 的 LightGBM 滚动外推，h=1），
于是"问题 4-2 vs 问题 2"的差别干净地落在电价上。储电量初值仍是 E_INIT = 6000 kWh，
窗口是两份预测共同覆盖的 2025-02-01 ~ 2025-12-31。

用法：
    uv run python 04_pe_02_forecast.py
"""

import importlib

import numpy as np
import polars as pl

fpe = importlib.import_module("02_pe_forecast")
pe = fpe.pe

PRICE_FORECAST_FILE = "04_forecast.csv"  # 04_forecast.py 产出的滚动电价预测
PRICE_REAL_FILE = "stable_04_long.csv"  # 附件 4 整理结果，事后结算用
HORIZON = fpe.HORIZON  # 取 h=1，与负荷/光伏预测同步次
MEDIAN = 0.50  # 决策用的电价分位：预测中位数
OUT_FILE = "plan_04_pe_02_forecast.csv"


def load_price(
    forecast_file: str = PRICE_FORECAST_FILE, horizon: int = HORIZON
) -> dict:
    """读电价预测与实际电价，按目标日对齐成 (天数, 144) 矩阵。

    返回 price_levels（分位表）、price_q（(K, 天数, 144)）、price（q50 点预测）、
    price_real（实际电价）、time（时段戳，与 02_forecast.csv 同格式）。

    行数、分位表都从文件里读，预测端改分位配置不需要动这里；实际值按**日期对齐**后
    裁到预测覆盖的 334 天——附件 4 有整年，预测只有 2025-02-01 起。
    """
    pred = pl.read_csv(forecast_file).filter(pl.col("horizon") == horizon)
    days = pred["day"].unique(maintain_order=True).to_list()
    assert pred.height == len(days) * pe.SLOTS, "同一目标日不是恰好 144 行"

    levels = tuple(
        sorted(int(c[len("price_q") :]) / 100 for c in pred.columns if c.startswith("price_q"))
    )
    assert MEDIAN in levels, "电价预测里没有中位数"
    q = np.stack(
        [pred[f"price_q{round(lv * 100):02d}"].to_numpy().reshape(-1, pe.SLOTS) for lv in levels]
    )
    assert q.min() >= 0, "电价预测出现负值"

    real = pl.read_csv(PRICE_REAL_FILE)
    assert real.height % pe.SLOTS == 0, "实际电价行数不是 144 的整数倍"
    real_days = [t[:10] for t in real["time"].gather_every(pe.SLOTS).to_list()]
    index = {d: k for k, d in enumerate(real_days)}
    rows = np.array([index[d] for d in days])
    price_real = real["price"].to_numpy().reshape(-1, pe.SLOTS)[rows]

    # 预测按天内时段顺序排列，实际值按天连续排列，逐格比对时段戳即可确认对齐
    slots = np.arange(pe.SLOTS)
    expected = real["time"].to_numpy()[rows[:, None] * pe.SLOTS + slots].ravel().tolist()
    assert pred["time"].to_list() == expected, "电价预测与实际值的时段戳没对齐"

    return {
        "price_levels": levels,
        "price_q": q,
        "price": q[levels.index(MEDIAN)],
        "price_real": price_real,
        "time": pred["time"].to_list(),
    }


def main() -> None:
    fc = fpe.load_forecast()
    pf = load_price()
    assert pf["time"] == fc["time"], "电价预测与负荷/光伏预测的时段戳没对齐"

    price, price_real = pf["price"], pf["price_real"]
    n_days = len(price)
    print(f"[PE-04-2] 电价预测来自 {PRICE_FORECAST_FILE}（horizon = {HORIZON}），"
          f"{n_days} 天 {pf['time'][0][:10]} ~ {pf['time'][-1][:10]}")
    print(f"[PE-04-2] 电价 q50 均值 {price.mean():.4f} 元/kWh，"
          f"实际均值 {price_real.mean():.4f} 元/kWh，"
          f"平均半宽 {(pf['price_q'][-1] - pf['price_q'][0]).mean() / 2:.4f} 元/kWh")

    out = pe.run(
        price, fc["time"], fc["load"], fc["photo_power"],
        fc["load_real"], fc["photo_power_real"], OUT_FILE, "PE-04-2",
        price_real=price_real,
    )

    # 模型自认的计划购电费（按预测电价）与实际结算（按实际电价）的差额，就是电价预测
    # 误差在这条策略上的代价；上面的 run() 给的是实际口径。
    buy_kwh = out["buy_kwh"].to_numpy().reshape(n_days, pe.SLOTS)
    plan_fc = float(np.sum(price * buy_kwh))
    plan_real = float(np.sum(price_real * buy_kwh))
    print(f"[PE-04-2] 计划购电费：按预测电价 {plan_fc:,.1f} 元，按实际电价 {plan_real:,.1f} 元"
          f"（电价预测误差 {plan_real - plan_fc:+,.1f} 元）")


if __name__ == "__main__":
    main()
