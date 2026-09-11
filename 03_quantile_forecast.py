"""2026 年 CUMCM C 题 问题 3：分阶段购电策略（分位数估计）+ 真实预测。

03_quantile.py 与 03_pe.py 的差别，是把负荷估计值从期望抬到 80% 分位数；本脚本保留
这个构造，只把数据来源换成 03_forecast.py 的真实预测——03_quantile.py 用的
stable_03_pseudo_pred.csv 是中心 7 天窗口的统计量，偷看了当天及之后 3 天。

负荷按正态假设，用与 02_saa.py 抽情景**同一对参数**：中心取中位数 q50，
σ = (q84−q16)/(2 z_0.84)，80% 分位即 q50 + z_0.8·σ。三个策略（点估计、分位数、SAA）
必须共用同一个负荷分布假设，否则比较的不是策略而是分布口径。光伏仍取中位数，不做
保守化——光伏往下的风险由 SAA 那条支线处理（见 03_saa_forecast.py）。

分位数按发布时刻各自计算。负荷侧四个发布时刻的估计值相同（附件 3 只报光伏，负荷没有
第二个信息源，见 03_pe_forecast.py 的说明），光伏中位数则随发布时刻更新。

求解与评估复用 03_pe.run()。
"""

import importlib

import numpy as np
from scipy.stats import norm

fpe = importlib.import_module("03_pe_forecast")
pe3 = fpe.pe3

Q_LOAD = 0.80  # 负荷分位点
Z84 = float(norm.ppf(0.84))  # 0.9945，与 02_saa.py 一致
Z_LOAD = float(norm.ppf(Q_LOAD))  # 0.8416
OUT_FILE = "plan_03_quantile_forecast.csv"


def main() -> None:
    fc = fpe.load_forecast()

    # 中心取中位数、σ 由 (q16, q84) 定：与 02_saa.sample_scenarios 用的是同一对参数
    mu_l = fc["load"]
    sd_l = (fc["load_q84"] - fc["load_q16"]) / (2.0 * Z84)
    load_q = mu_l + Z_LOAD * sd_l
    pv_q = fc["photo_power"]  # 光伏取中位数

    mask = np.isfinite(mu_l)  # 发布时刻之前的格子是 NaN，不参与核对
    assert (load_q[mask] >= mu_l[mask] - 1e-9).all(), "分位数低于正态均值"
    assert (load_q[mask] >= 0).all(), "负荷估计值为负"

    print(f"[QUANT3-FC] 预测来自 {fpe.FORECAST_FILE}，{len(fc['days'])} 天 "
          f"{fc['days'][0]} ~ {fc['days'][-1]}")
    print(f"[QUANT3-FC] 负荷正态拟合：μ 均值 {np.nanmean(mu_l):,.1f} kW、"
          f"σ 均值 {np.nanmean(sd_l):,.1f} kW，z_{Q_LOAD:.2f} = {Z_LOAD:.4f}")
    print(f"[QUANT3-FC] 负荷取 {Q_LOAD:.0%} 分位：估计值均值 {np.nanmean(load_q):,.1f} kW"
          f"（中位数 {np.nanmean(mu_l):,.1f} kW，"
          f"平均上浮 {np.nanmean(load_q - mu_l):,.1f} kW），光伏取中位数")

    pe3.run(fc["price"], fc["time"], load_q, pv_q,
            fc["load_real"], fc["photo_power_real"], OUT_FILE, "QUANT3-FC")


if __name__ == "__main__":
    main()
