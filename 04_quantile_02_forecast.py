"""2026 年 CUMCM C 题 问题 4-2：波动电价下的分位数策略。

与 04_pe_02_forecast.py 的差别只有一处：把负荷估计值从预测中位数抬到 80% 分位。
依据与问题 2 相同——缺电按 5 倍电价补，多买只按当时电价付，两个方向代价不对称，
所以宁可多买。负荷的尺度仍取 σ = (q84−q16)/(2 z_0.84)，与 02_saa.py 抽情景用的是
同一对参数。

**电价不做保守化**：电价上的误差没有这种单边截断的放大效应——多买的那部分只是
按实际电价付钱，不挨罚，所以决策仍取预测中位数 q50。也就是说，本脚本迁移的是
问题 2 的"负荷对冲"，波动电价只换掉目标函数里的价格系数。

用法：
    uv run python 04_quantile_02_forecast.py
"""

import importlib

from scipy.stats import norm

q2 = importlib.import_module("04_pe_02_forecast")
fpe = q2.fpe
pe = q2.pe

Q_LOAD = 0.80  # 负荷分位点
Z84 = float(norm.ppf(0.84))  # 0.9945，与 02_saa.py 一致
Z_LOAD = float(norm.ppf(Q_LOAD))  # 0.8416
OUT_FILE = "plan_04_quantile_02_forecast.csv"


def main() -> None:
    fc = fpe.load_forecast()
    pf = q2.load_price()
    assert pf["time"] == fc["time"], "电价预测与负荷/光伏预测的时段戳没对齐"

    # 中心取中位数、σ 由 (q16, q84) 定：与 02_saa.sample_scenarios 用的是同一对参数
    load_mu = fc["load"]
    sd_l = (fc["load_q84"] - fc["load_q16"]) / (2.0 * Z84)
    load_q = load_mu + Z_LOAD * sd_l
    pv_q = fc["photo_power"]  # 光伏取中位数

    assert (load_q >= load_mu - 1e-9).all(), "分位数低于正态均值"
    assert load_q.min() >= 0, "负荷估计值为负"

    print(f"[QUANT-04-2] 电价预测来自 {q2.PRICE_FORECAST_FILE}（horizon = {q2.HORIZON}）")
    print(f"[QUANT-04-2] 负荷正态拟合：μ 均值 {load_mu.mean():,.1f} kW、"
          f"σ 均值 {sd_l.mean():,.1f} kW，z_{Q_LOAD:.2f} = {Z_LOAD:.4f}")
    print(f"[QUANT-04-2] 负荷估计值均值 {load_q.mean():,.1f} kW"
          f"（中位数 {load_mu.mean():,.1f} kW，平均上浮 {(load_q - load_mu).mean():,.1f} kW）")

    pe.run(
        pf["price"], fc["time"], load_q, pv_q,
        fc["load_real"], fc["photo_power_real"], OUT_FILE, "QUANT-04-2",
        price_real=pf["price_real"],
    )


if __name__ == "__main__":
    main()
