"""2026 年 CUMCM C 题 问题 2：分位数策略（quantile, QUANT）日前购电计划。

02_pe.py 把预测期望直接当作实际值。本脚本改用预测分布的分位数：

    负荷   load_t = μ_load,t + z_0.8 · σ_load,t    （80% 分位数）
    光伏   pv_t   = μ_pv,t                         （取期望）

预测误差近似正态，故 80% 分位数即期望加上 z_0.8 ≈ 0.8416 倍标准差。

负荷取 80% 分位数是"宁可多买"：缺电要按 5 倍电价紧急购电，多买的电只按当时
电价付钱，两个方向的代价不对称，所以估计值从期望整体上移到分布右肩。光伏按
题设取期望，不额外保守化。

求解与评估复用 02_pe.run()，两套策略只差在估计值的构造方式。
"""

import importlib

from scipy.stats import norm

pe = importlib.import_module("02_pe")

Q_LOAD = 0.80  # 负荷分位点
Z_LOAD = float(norm.ppf(Q_LOAD))  # 正态分位系数，80% 处 ≈ 0.8416
OUT_FILE = "plan_02_quantile.csv"


def main() -> None:
    price, time, load_mu, pv_mu, load_std, load_real_m, pv_real_m = pe.load_data()

    load_q = load_mu + Z_LOAD * load_std  # 负荷 80% 分位数 (kW)
    pv_q = pv_mu  # 光伏取期望

    assert (load_q >= load_mu - 1e-9).all(), "分位数低于期望"
    assert load_q.min() >= 0, "负荷估计值为负"

    print(f"[QUANT] 负荷 {Q_LOAD:.0%} 分位系数 z = {Z_LOAD:.4f}")
    print(f"[QUANT] 负荷估计值均值 {load_q.mean():,.1f} kW"
          f"（期望 {load_mu.mean():,.1f} kW，平均上浮 {(load_q - load_mu).mean():,.1f} kW）")

    pe.run(price, time, load_q, pv_q, load_real_m, pv_real_m, OUT_FILE, "QUANT")


if __name__ == "__main__":
    main()
