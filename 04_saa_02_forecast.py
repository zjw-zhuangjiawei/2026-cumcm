"""2026 年 CUMCM C 题 问题 4-2：波动电价下的 SAA 随机规划。

04_pe_02_forecast.py 与 04_quantile_02_forecast.py 把问题 2 的点估计 / 分位数策略搬到
波动电价下，本脚本补齐问题 2 那一支的第三条：SAA（02_saa.py）。单日两阶段随机规划——
第一阶段只有计划购电量 buy，储能、弃光与紧急购电逐情景最优，储能不进第一阶段的理由
与 02_saa.py 相同（真正被执行的只有购电量）。

**电价不进情景**：决策用的电价取预测中位数 q50，与 04 系列其余脚本同一口径，于是 LP
目标里价格只是一组逐时段系数，随机性全部来自负荷与光伏。情景按 02_forecast.csv 的
预测分位数抽（负荷正态拟合，光伏对分位数函数采样）。

**决策口径与结算口径分开**（同 04_pe_02_forecast.py）：LP 按预测电价写，实际购电费与
紧急购电费按**实际电价**结算——紧急购电按交易时刻实际电价的 5 倍。

驱动方式与 02_saa_forecast.py 相同，SAA_SEED / SAA_N_SCEN / SAA_OUT_FILE 三个环境变量
照旧生效，在命令行前加上即可覆盖；默认 S = 50、单一种子 20260910。

用法：

    uv run python 04_saa_02_forecast.py
"""

import importlib
import os
import time

import numpy as np

fpe = importlib.import_module("02_pe_forecast")
q2 = importlib.import_module("04_pe_02_forecast")
saa = importlib.import_module("02_saa")

OUT_FILE = "plan_04_saa_02_forecast.csv"


def main() -> None:
    seed = int(os.environ.get("SAA_SEED", saa.SEED))
    n_scen = int(os.environ.get("SAA_N_SCEN", saa.N_SCEN))
    out_file = os.environ.get("SAA_OUT_FILE", OUT_FILE)

    fc = fpe.load_forecast()
    pf = q2.load_price()
    assert pf["time"] == fc["time"], "电价预测与负荷/光伏预测的时段戳没对齐"

    load_q = (fc["load_levels"], fc["load_q"])
    pv_q = (fc["photo_power_levels"], fc["photo_power_q"])
    assert load_q[1].min() >= 0 and pv_q[1].min() >= 0, "预测分位数出现负值"

    price, price_real = pf["price"], pf["price_real"]
    n_days = len(price)
    print(f"[SAA-04-2] 电价预测来自 {q2.PRICE_FORECAST_FILE}（horizon = {q2.HORIZON}），"
          f"负荷/光伏来自 {fpe.FORECAST_FILE}（horizon = {fpe.HORIZON}），{n_days} 天")
    print(f"[SAA-04-2] 电价 q50 均值 {price.mean():.4f} 元/kWh，"
          f"实际均值 {price_real.mean():.4f} 元/kWh；情景数 S = {n_scen}，随机种子 {seed}")

    # 光伏抽样上界同 02_saa_forecast.py：1.1 × 发行日前历史最大出力，口径一致
    pv_cap_m = saa.rolling_pv_cap(fc["issue_days"])
    print(f"[SAA-04-2] 光伏防护上界 {saa.PV_CAP_MARGIN} × 发行日前历史最大出力，"
          f"{pv_cap_m.min():,.0f} ~ {pv_cap_m.max():,.0f} kW；"
          f"末段外推端点越界 {saa.pv_cap_hits(pv_q[0], pv_q[1], pv_cap_m)} 格")

    record: list[float] = []
    solver = saa.make_saa_solver(load_q, pv_q, n_scen, seed, record, pv_cap_m)
    t0 = time.perf_counter()
    out = fpe.pe.run(
        price, fc["time"], fc["load"], fc["photo_power"],
        fc["load_real"], fc["photo_power_real"], out_file, "SAA-04-2",
        solver=solver, price_real=price_real,
    )
    print(f"\n[SAA-04-2] 全年求解用时 {time.perf_counter() - t0:,.0f} s")
    print(f"[SAA-04-2] 模型自认的全年费用 {sum(record):,.1f} 元"
          f"（{len(record)} 天 LP 目标值之和，按预测电价；与下面按实际电价结算的对照）")

    # 电价预测误差在这条策略上的代价：同一份购电量，按预测电价与实际电价各算一次
    buy_kwh = out["buy_kwh"].to_numpy().reshape(n_days, fpe.pe.SLOTS)
    plan_fc = float(np.sum(price * buy_kwh))
    plan_real = float(np.sum(price_real * buy_kwh))
    print(f"[SAA-04-2] 计划购电费：按预测电价 {plan_fc:,.1f} 元，按实际电价 {plan_real:,.1f} 元"
          f"（电价预测误差 {plan_real - plan_fc:+,.1f} 元）")


if __name__ == "__main__":
    main()
