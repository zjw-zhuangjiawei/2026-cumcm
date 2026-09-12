"""2026 年 CUMCM C 题 问题 4-3：波动电价下的分阶段购电策略（点估计）。

问题 4 是在**实时波动的电价**下重算问题 2 与问题 3。04_pe_02_forecast.py 对应"问题 2
那一支"，本脚本对应"问题 3 那一支"：决策结构（0:00 计划 + 6/12/18 调整）、合同条款
（多买 1.5 倍 / 少买退 50%）、储能、紧急购电结算与 03_pe.py 完全一致，只把附件 1 的
固定电价换成附件 4 的逐时电价，并用电价预测（04_forecast.csv）作决策依据。

负荷与光伏沿用问题 3 的那一套预测（03_forecast.csv：02_forecast.py 的 LightGBM 滚动
外推，再加附件 3 光伏预报的整点线性插值与反方差融合），于是"问题 4-3 vs 问题 3"的差别干净地落在
电价上。

决策口径与结算口径分开，与 04_pe_02_forecast.py 一致：0:00 计划与三次调整都只按预测
电价（q50）求解；计划购电费、调整相关费与紧急购电费一律按**实际电价**结算，紧急购电
按交易时刻实际电价的 5 倍。

用法：

    uv run python 04_pe_03_forecast.py
"""

import importlib

import numpy as np

q2 = importlib.import_module("04_pe_02_forecast")
fpe3 = importlib.import_module("03_pe_forecast")
pe3 = fpe3.pe3

OUT_FILE = "plan_04_pe_03_forecast.csv"


def main() -> None:
    fc = fpe3.load_forecast()
    pf = q2.load_price()
    assert pf["time"] == fc["time"], "电价预测与负荷/光伏预测的时段戳没对齐"

    price, price_real = pf["price"], pf["price_real"]
    n_days = len(price)
    print(f"[PE-04-3] 电价预测来自 {q2.PRICE_FORECAST_FILE}（horizon = {q2.HORIZON}），"
          f"负荷/光伏来自 {fpe3.FORECAST_FILE}，{n_days} 天 "
          f"{fc['days'][0]} ~ {fc['days'][-1]}")
    print(f"[PE-04-3] 电价 q50 均值 {price.mean():.4f} 元/kWh，"
          f"实际均值 {price_real.mean():.4f} 元/kWh，"
          f"平均半宽 {(pf['price_q'][-1] - pf['price_q'][0]).mean() / 2:.4f} 元/kWh")

    out = pe3.run(
        price, fc["time"], fc["load"], fc["photo_power"],
        fc["load_real"], fc["photo_power_real"], OUT_FILE, "PE-04-3",
        price_real=price_real,
    )

    # 电价预测误差在这条策略上的代价：同一份计划购电量，按预测电价与实际电价各算一次
    plan_kwh = out["buy_plan_kwh"].to_numpy().reshape(n_days, pe3.SLOTS)
    plan_fc = float(np.sum(price * plan_kwh))
    plan_real = float(np.sum(price_real * plan_kwh))
    print(f"[PE-04-3] 计划购电费：按预测电价 {plan_fc:,.1f} 元，按实际电价 {plan_real:,.1f} 元"
          f"（电价预测误差 {plan_real - plan_fc:+,.1f} 元）")


if __name__ == "__main__":
    main()
