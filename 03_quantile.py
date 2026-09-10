"""2026 年 CUMCM C 题 问题 3：分阶段购电策略（分位数估计）。

与 02_quantile.py 同一套思路，只是求解器换成问题 3 的分阶段模型：

  - 负荷取 80% 分位数 load_pred + z_0.8·load_std，把不确定性整体上移到 80% 分位，
    相当于给每个时段预留一部分余量来对冲负荷高于预测、光伏低于预测的情形；
  - 光伏取期望 photo_power_pred。

分位数按发布时刻分别计算：stable_03_pseudo_pred.csv 的负荷期望与标准差目前四个
发布时刻完全相同（附件 3 只给光伏预报，没有负荷预报），所以负荷这一侧四个时刻的
估计值也一样；光伏期望则随发布时刻更新。

**已知局限**：分位数策略只对负荷上移，对光伏往下偏的情形（预报偏高）没有对冲。
更彻底的做法是两阶段随机规划（见 02_saa.py），在问题 3 的分阶段结构下可以逐阶段
展开，但当前先按题目要求把点估计与分位数两条基线跑通。

求解与评估复用 03_pe.run()。
"""

import importlib

import numpy as np

from scipy.stats import norm

pe3 = importlib.import_module("03_pe")

Q_LOAD = 0.80
Z_LOAD = float(norm.ppf(Q_LOAD))  # ≈ 0.8416
OUT_FILE = "plan_03_quantile.csv"


def main() -> None:
    price, ts, load_mu, pv_mu, load_std, _, load_real_m, pv_real_m = pe3.load_data()

    load_q = load_mu + Z_LOAD * load_std
    pv_q = pv_mu

    mask = ~np.isnan(load_mu)
    assert (load_q[mask] >= load_mu[mask] - 1e-9).all(), "分位数低于期望"
    assert (load_q[mask] >= 0).all(), "负荷估计值为负"

    print(f"[QUANT3] 负荷取 {Q_LOAD:.0%} 分位（z = {Z_LOAD:.4f}），光伏取期望")
    pe3.run(price, ts, load_q, pv_q, load_real_m, pv_real_m, OUT_FILE, "QUANT3")


if __name__ == "__main__":
    main()
