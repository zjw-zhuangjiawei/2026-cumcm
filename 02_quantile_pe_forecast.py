"""2026 年 CUMCM C 题 问题 2：分位数策略 + LightGBM 真实预测。

02_quantile.py 与 02_pe.py 的差别，是把负荷估计值从期望抬到 80% 分位数（缺电按
5 倍电价补，多买只按当时电价付，两个方向代价不对称，所以宁可多买）。本脚本保留
这个构造，只把数据来源换成 02_forecast.py 的真实预测。

负荷按正态假设，用与 02_saa.py 抽情景**同一对参数**：中心取中位数 q50，
σ = (q84−q16)/(2 z_0.84)，80% 分位即 q50 + z_0.8·σ。两个策略必须共用同一个负荷分布假设，
否则比较的不是策略而是分布口径。光伏仍取中位数，不做保守化（光伏的分布形状由
02_saa.py 的分位数函数处理，不在这里保守化）。
"""

import importlib

from scipy.stats import norm

fpe = importlib.import_module("02_pe_forecast")

Q_LOAD = 0.80  # 负荷分位点
Z84 = float(norm.ppf(0.84))  # 0.9945，与 02_saa.py 一致
Z_LOAD = float(norm.ppf(Q_LOAD))  # 0.8416
OUT_FILE = "plan_02_quantile_pe_forecast.csv"


def main() -> None:
    fc = fpe.load_forecast()
    load_mu = fc["load"]

    # 中心取中位数、σ 由 (q16, q84) 定：与 02_saa.sample_scenarios 用的是同一对参数
    mu_l = load_mu
    sd_l = (fc["load_q84"] - fc["load_q16"]) / (2.0 * Z84)
    load_q = mu_l + Z_LOAD * sd_l
    pv_q = fc["photo_power"]  # 光伏取中位数

    assert (load_q >= mu_l - 1e-9).all(), "分位数低于正态均值"
    assert load_q.min() >= 0, "负荷估计值为负"

    print(f"[QUANT-FC] 预测来自 {fpe.FORECAST_FILE}（horizon = {fpe.HORIZON}）")
    print(f"[QUANT-FC] 负荷正态拟合：μ 均值 {mu_l.mean():,.1f} kW、σ 均值 {sd_l.mean():,.1f} kW，"
          f"z_{Q_LOAD:.2f} = {Z_LOAD:.4f}")
    print(f"[QUANT-FC] 负荷估计值均值 {load_q.mean():,.1f} kW"
          f"（中位数 {load_mu.mean():,.1f} kW，平均上浮 {(load_q - load_mu).mean():,.1f} kW）")

    fpe.pe.run(fc["price"], fc["time"], load_q, pv_q, fc["load_real"], fc["photo_power_real"],
               OUT_FILE, "QUANT-FC")


if __name__ == "__main__":
    main()
