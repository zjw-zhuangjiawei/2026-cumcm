"""2026 年 CUMCM C 题 问题 4-3：波动电价下的分阶段 SAA 随机规划。

04_pe_03_forecast.py 与 04_quantile_03_forecast.py 把问题 3 的点估计 / 分位数策略搬到
波动电价下，本脚本补齐问题 3 那一支的第三条：分阶段随机规划（03_saa_forecast.py）。

模型与 03_saa_forecast.py 完全相同——逐阶段展开，每个阶段的第一阶段决策只有购电量
（0:00 计划、6/12/18 调整），储能、弃光与紧急购电逐情景最优；情景按负荷与光伏的预测
分位数抽，随机数按整天抽一次、逐阶段切片，储电量逐情景跨阶段承接。本脚本只换两样：
电价换成附件 4 的逐时价格，负荷与光伏换成 03_forecast.csv（含附件 3 光伏预报的整点
线性插值与反方差融合）。

**电价不进情景**：决策用的电价取预测中位数 q50，随机性仍全部来自负荷与光伏。
**决策口径与结算口径分开**：各阶段的 LP 按预测电价写，计划购电费、调整相关费与紧急
购电费按**实际电价**结算（紧急购电按交易时刻实际电价的 5 倍）。

驱动方式与 03_saa_forecast.py 相同，SAA_SEED / SAA_N_SCEN / SAA_OUT_FILE 三个环境变量
照旧生效。

用法：

    uv run python 04_saa_03_forecast.py
"""

import importlib
import os
import time

import numpy as np

q2 = importlib.import_module("04_pe_02_forecast")
fpe3 = importlib.import_module("03_pe_forecast")
pe3 = fpe3.pe3
saa3 = importlib.import_module("03_saa_forecast")

OUT_FILE = "plan_04_saa_03_forecast.csv"


def main() -> None:
    seed = int(os.environ.get("SAA_SEED", saa3.saa.SEED))
    n_scen = int(os.environ.get("SAA_N_SCEN", saa3.saa.N_SCEN))
    out_file = os.environ.get("SAA_OUT_FILE", OUT_FILE)

    fc = fpe3.load_forecast()
    pf = q2.load_price()
    assert pf["time"] == fc["time"], "电价预测与负荷/光伏预测的时段戳没对齐"

    load_q_m = (fc["load_levels"], fc["load_q"])
    pv_q_m = (fc["photo_power_levels"], fc["photo_power_q"])
    assert np.nanmin(load_q_m[1]) >= 0 and np.nanmin(pv_q_m[1]) >= 0, "预测分位数出现负值"

    price, price_real = pf["price"], pf["price_real"]
    n_days = len(price)
    print(f"[SAA-04-3] 电价预测来自 {q2.PRICE_FORECAST_FILE}（horizon = {q2.HORIZON}），"
          f"负荷/光伏来自 {fpe3.FORECAST_FILE}，{n_days} 天")
    print(f"[SAA-04-3] 电价 q50 均值 {price.mean():.4f} 元/kWh，"
          f"实际均值 {price_real.mean():.4f} 元/kWh；情景数 S = {n_scen}，随机种子 {seed}")

    # 光伏抽样上界同 03_saa_forecast.py：1.1 × 发行日前历史最大出力，口径一致
    pv_cap_m = saa3.saa.rolling_pv_cap(fc["days"])
    print(f"[SAA-04-3] 光伏防护上界 {saa3.saa.PV_CAP_MARGIN} × 发行日前历史最大出力，"
          f"{pv_cap_m.min():,.0f} ~ {pv_cap_m.max():,.0f} kW；"
          f"末段外推端点越界 {saa3.saa.pv_cap_hits(pv_q_m[0], pv_q_m[1], pv_cap_m)} 格")

    solver = saa3.make_saa_solver(load_q_m, pv_q_m, n_scen, seed, pv_cap_m)
    t0 = time.perf_counter()
    out = pe3.run(
        price, fc["time"], fc["load"], fc["photo_power"],
        fc["load_real"], fc["photo_power_real"], out_file, "SAA-04-3",
        solver=solver, price_real=price_real,
    )
    print(f"\n[SAA-04-3] 全年求解用时 {time.perf_counter() - t0:,.0f} s")

    # 电价预测误差在这条策略上的代价：同一份计划购电量，按预测电价与实际电价各算一次
    plan_kwh = out["buy_plan_kwh"].to_numpy().reshape(n_days, pe3.SLOTS)
    plan_fc = float(np.sum(price * plan_kwh))
    plan_real = float(np.sum(price_real * plan_kwh))
    print(f"[SAA-04-3] 计划购电费：按预测电价 {plan_fc:,.1f} 元，按实际电价 {plan_real:,.1f} 元"
          f"（电价预测误差 {plan_real - plan_fc:+,.1f} 元）")


if __name__ == "__main__":
    main()
