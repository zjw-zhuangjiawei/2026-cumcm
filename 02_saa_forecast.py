"""2026 年 CUMCM C 题 问题 2：SAA 随机规划 + LightGBM 真实预测。

02_saa.py 用 stable_02_pseudo_pred.csv 的均值与标准差抽情景，那是中心 7 天窗口的
统计量，偷看了当天及之后 3 天。本脚本换成 02_forecast.py 的滚动预测：期望取分位
数模型的中位数，标准差取 (q84 − q16) / 2，逐日只用发布日之前的信息。

情景生成与单日求解直接复用 02_saa.py 的 make_saa_solver（对偶变量降方差 + scipy
HiGHS 求解），输入是预测表给的 q16 / q50 / q84：负荷用正态拟合分位数，光伏用支撑
[0, PV_CAP] 上、分位数匹配的 Beta。

驱动方式与 02_saa.py 完全相同，三个环境变量 SAA_SEED / SAA_N_SCEN / SAA_OUT_FILE
照旧生效，需要换种子或情景数时在命令行前加上即可；默认 S = 50、单一种子 20260910，
不做多种子的抽样误差估计。
"""

import importlib
import os
import time

fpe = importlib.import_module("02_pe_forecast")
saa = importlib.import_module("02_saa")

OUT_FILE = "plan_02_saa_forecast.csv"


def main() -> None:
    seed = int(os.environ.get("SAA_SEED", saa.SEED))
    n_scen = int(os.environ.get("SAA_N_SCEN", saa.N_SCEN))
    out_file = os.environ.get("SAA_OUT_FILE", OUT_FILE)

    fc = fpe.load_forecast()
    load_mu, pv_mu = fc["load"], fc["photo_power"]
    load_q = (fc["load_levels"], fc["load_q"])
    pv_q = (fc["photo_power_levels"], fc["photo_power_q"])
    assert fc["load_q"].min() >= 0 and fc["photo_power_q"].min() >= 0, "预测分位数出现负值"

    print(
        f"[SAA-FC] 预测来自 {fpe.FORECAST_FILE}（horizon = {fpe.HORIZON}），"
        f"{len(load_mu)} 天；情景数 S = {n_scen}，随机种子 {seed}"
    )
    print(f"[SAA-FC] 负荷 [q16, q84] 平均半宽 {(fc['load_q84']-fc['load_q16']).mean()/2:,.1f} kW，"
          f"光伏 {(fc['photo_power_q84']-fc['photo_power_q16']).mean()/2:,.1f} kW")

    # 光伏抽样上界：1.1 × 发行时刻之前的历史最大实际出力（防末段斜率外推抽出非物理值）。
    # 越界格数为 0 表示上界从不激活，结果与系数取值无关。
    pv_cap_m = saa.rolling_pv_cap(fc["issue_days"])
    print(f"[SAA-FC] 光伏防护上界 {saa.PV_CAP_MARGIN} × 发行日前历史最大出力，"
          f"{pv_cap_m.min():,.0f} ~ {pv_cap_m.max():,.0f} kW；"
          f"末段外推端点越界 {saa.pv_cap_hits(pv_q[0], pv_q[1], pv_cap_m)} 格")

    record: list[float] = []
    solver = saa.make_saa_solver(load_q, pv_q, n_scen, seed, record, pv_cap_m)
    t0 = time.perf_counter()
    fpe.pe.run(fc["price"], fc["time"], load_mu, pv_mu,
               fc["load_real"], fc["photo_power_real"], out_file, "SAA-FC", solver=solver)
    print(f"\n[SAA-FC] 全年求解用时 {time.perf_counter() - t0:,.0f} s")

    # 模型自认 vs 实际结算：前者按"储能照情景内最优调度"评估缺口，后者走因果规则，
    # 差额就是模型高估自身储能兜底能力的部分（口径不一致，见 02_optimize.md 4.2 节）。
    print(f"[SAA-FC] 模型自认的全年费用 {sum(record):,.1f} 元"
          f"（{len(record)} 天 LP 目标值之和；与上面按实际值结算的总购电费对照）")


if __name__ == "__main__":
    main()
