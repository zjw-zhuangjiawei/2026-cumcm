"""2026 年 CUMCM C 题 问题 4-3：波动电价下的分阶段购电策略（分位数估计）。

与 04_pe_03_forecast.py 的差别只有一处：把负荷估计值从预测中位数抬到 80% 分位。
依据与问题 3 相同——缺电按 5 倍电价补，多买只按当时电价付，两个方向代价不对称，所以
宁可多买。负荷尺度仍取 σ = (q84−q16)/(2 z_0.84)，与 02_saa.py 抽情景用的是同一对参数。

负荷的四个发布时刻相同（附件 3 只报光伏，负荷没有第二个信息源，见 03_pe_forecast.py），
光伏取中位数、随发布时刻更新。

**电价不做保守化**：电价上的误差没有这种单边放大的效应——多买的部分只按实际电价付钱，
不挨罚，所以决策仍取预测中位数 q50（同 04_quantile_02_forecast.py）。

求解与评估复用 03_pe.run()。

用法：

    uv run python 04_quantile_03_forecast.py
"""

import importlib

import numpy as np
from scipy.stats import norm

q2 = importlib.import_module("04_pe_02_forecast")
fpe3 = importlib.import_module("03_pe_forecast")
pe3 = fpe3.pe3

Q_LOAD = 0.80  # 负荷分位点
Z84 = float(norm.ppf(0.84))  # 0.9945，与 02_saa.py 一致
Z_LOAD = float(norm.ppf(Q_LOAD))  # 0.8416
OUT_FILE = "plan_04_quantile_03_forecast.csv"


def main() -> None:
    fc = fpe3.load_forecast()
    pf = q2.load_price()
    assert pf["time"] == fc["time"], "电价预测与负荷/光伏预测的时段戳没对齐"

    # 中心取中位数、σ 由 (q16, q84) 定：与 02_saa.sample_scenarios 用的是同一对参数
    load_mu = fc["load"]
    sd_l = (fc["load_q84"] - fc["load_q16"]) / (2.0 * Z84)
    load_q = load_mu + Z_LOAD * sd_l
    pv_q = fc["photo_power"]  # 光伏取中位数

    mask = np.isfinite(load_mu)  # 发布时刻之前的格子是 NaN，不参与核对
    assert (load_q[mask] >= load_mu[mask] - 1e-9).all(), "分位数低于正态均值"
    assert (load_q[mask] >= 0).all(), "负荷估计值为负"

    print(f"[QUANT-04-3] 电价预测来自 {q2.PRICE_FORECAST_FILE}（horizon = {q2.HORIZON}），"
          f"负荷/光伏来自 {fpe3.FORECAST_FILE}，{len(fc['days'])} 天")
    print(f"[QUANT-04-3] 电价 q50 均值 {pf['price'].mean():.4f} 元/kWh，"
          f"实际均值 {pf['price_real'].mean():.4f} 元/kWh")
    print(f"[QUANT-04-3] 负荷取 {Q_LOAD:.0%} 分位：估计值均值 {np.nanmean(load_q):,.1f} kW"
          f"（中位数 {np.nanmean(load_mu):,.1f} kW，"
          f"平均上浮 {np.nanmean(load_q - load_mu):,.1f} kW），光伏取中位数")

    pe3.run(pf["price"], fc["time"], load_q, pv_q,
            fc["load_real"], fc["photo_power_real"], OUT_FILE, "QUANT-04-3",
            price_real=pf["price_real"])


if __name__ == "__main__":
    main()
