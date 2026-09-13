"""2026 年 CUMCM C 题 问题 3：点估计策略 + 真实预测。

03_pe.py 的估计值来自 stable_03_pseudo_pred.csv——中心 7 天窗口的均值与标准差。
那是"预测模型落地前的占位物"：窗口含当天与之后 3 天，等于偷看了答案。本脚本换成
03_forecast.py 产出的 03_forecast.csv：0:00 那一档是 02_forecast.py 的 LightGBM 滚动
外推（逐日重训，特征只用发布日之前的信息），6:00 / 12:00 / 18:00 三档在此基础上把
附件 3 的光伏预报按整点线性插值并入，逐格反方差融合，权重由历史残差自动定。

求解与结算完全复用 03_pe.run()，两套只差数据来源：`03_pe.py` 与
`uv run python 03_pe.py` 的差别，就是"用真预测"与"用偷看答案的伪预测"的差别。

**负荷四个发布时刻相同**：附件 3 只报光伏，负荷没有第二个信息源。当天已实测的那部分
负荷理论上能做日内修正，但逐格因果 OLS 量出来的收益只有 MAE 的 1.5% 左右（见
03_forecast.py 的说明），不值得为它引入一次日内重训。所以 load 张量的四个发布时刻
完全一样，等于 02_forecast.csv 的 h=1 中位数。

**窗口是 334 天**：03_forecast.csv 从 2025-02-01 起（02_forecast.py 从 01-16 起，但
03_forecast.py 把 01-16 ~ 01-31 那 16 天只当扩张窗口预热、不输出，见其 OUT_START）到
2025-12-31，比 03_pe.py 的 365 天少一个月。储电量初值仍取 E_INIT = 6000 kWh，与
03_pe.py 全年窗口的起点一致；2025 年 1 月不在本窗口内。03_pe.load_data() 按 365 天
断言，所以这里自带一个按日期对齐的读取器。

用法：

    uv run python 03_pe_forecast.py
"""

import importlib

import numpy as np
import polars as pl

pe3 = importlib.import_module("03_pe")

FORECAST_FILE = "03_forecast.csv"  # 03_forecast.py 产出的滚动预测（含附件 3 融合）
OUT_FILE = "plan_03_pe_forecast.csv"


def load_forecast() -> dict:
    """读 03_forecast.csv，按天整理成张量，返回字典。

    键：price, time（(天数×144,) 的时段戳）, load / photo_power（(天数, 4, 144) 的
    中位数）, {name}_levels（分位表）, {name}_q（(K, 天数, 4, 144) 的全部分位）,
    {name}_q16 / {name}_q84, {name}_real, days。四个发布时刻是第 2 轴，与
    03_pe.load_data() 同口径；发布时刻之前的格子留 NaN，谁读谁负责判断。

    实际值按**日期对齐**后裁到预测覆盖的 334 天：预测只有 2025-02-01 起，实际值有
    整年，不能直接按行号对齐。
    """
    pred = pl.read_csv(FORECAST_FILE)
    days = pred["day"].unique(maintain_order=True).to_list()
    day_idx = {d: i for i, d in enumerate(days)}
    iss_idx = {h: i for i, h in enumerate(pe3.ISSUE_HOURS)}
    shape = (len(days), len(pe3.ISSUE_HOURS), pe3.SLOTS)

    d_of = np.array([day_idx[d] for d in pred["day"].to_list()])
    k_of = np.array([iss_idx[h] for h in pred["issue_hour"].to_list()])
    t_of = pred["slot"].to_numpy()

    def grid(col: str) -> np.ndarray:
        out = np.full(shape, np.nan)
        out[d_of, k_of, t_of] = pred[col].to_numpy()
        return out

    out: dict = {"days": days}
    for name in ("load", "photo_power"):
        # 分位表从列名读：中位数那一列就叫 load / photo_power，其余是 _q16 / _q05 …
        levels = tuple(
            sorted(
                0.50 if c == name else int(c[len(name) + 2 :]) / 100
                for c in pred.columns
                if c == name or c.startswith(f"{name}_q")
            )
        )
        assert 0.16 in levels and 0.84 in levels, f"{name} 缺 q16 / q84"
        out[f"{name}_levels"] = levels
        out[f"{name}_q"] = np.stack(
            [grid(name if lv == 0.50 else f"{name}_q{round(lv * 100):02d}") for lv in levels]
        )
        out[name] = out[f"{name}_q"][levels.index(0.50)]
        out[f"{name}_q16"] = out[f"{name}_q"][levels.index(0.16)]
        out[f"{name}_q84"] = out[f"{name}_q"][levels.index(0.84)]

    # 每天 4 个发布时刻各自覆盖"当天剩余格数"，合计 144 + 108 + 72 + 36
    n_cover = len(days) * (pe3.SLOTS + 108 + 72 + 36)
    assert np.isfinite(out["load_q"][0]).sum() == n_cover, "负荷覆盖格数不对"
    for name in ("load", "photo_power"):
        q = out[f"{name}_q"]
        assert np.isfinite(q).sum() == n_cover * len(out[f"{name}_levels"]), \
            f"{name} 分位覆盖格数不对"
        assert np.nanmin(q) >= 0, f"{name} 预测出现负值"

    # 时段戳取 0:00 那一档（它覆盖全天），再与实际值逐格对齐
    ts = pred.filter(pl.col("issue_hour") == 0).sort(["day", "slot"])["time"].to_list()
    assert len(ts) == len(days) * pe3.SLOTS, "时间戳数量不对"

    price = pl.read_csv(pe3.PRICE_FILE)["price"].to_numpy()
    assert len(price) == pe3.SLOTS, "电价序列长度不是 144"

    real = pl.read_csv(pe3.REAL_FILE)
    assert real.height % pe3.SLOTS == 0, "实际值行数不是 144 的整数倍"
    real_days = [t[:10] for t in real["time"].gather_every(pe3.SLOTS).to_list()]
    rows = np.array([{d: i for i, d in enumerate(real_days)}[d] for d in days])
    slots = np.arange(pe3.SLOTS)
    expected = real["time"].to_numpy()[rows[:, None] * pe3.SLOTS + slots].ravel().tolist()
    assert ts == expected, "预测与实际值的时段戳没对齐"

    out["price"] = price
    out["time"] = ts
    for name in ("load", "photo_power"):
        out[f"{name}_real"] = real[name].to_numpy().reshape(-1, pe3.SLOTS)[rows]
    return out


def main() -> None:
    fc = load_forecast()
    load_m, pv_m = fc["load"], fc["photo_power"]
    days = fc["days"]
    print(f"[PE3-FC] 预测来自 {FORECAST_FILE}，{len(days)} 天 "
          f"{days[0]} ~ {days[-1]}，{len(pe3.ISSUE_HOURS)} 个发布时刻")
    print(f"[PE3-FC] 负荷估计均值 {np.nanmean(load_m):,.1f} kW"
          f"（实际 {fc['load_real'].mean():,.1f} kW），"
          f"光伏估计均值 {np.nanmean(pv_m):,.1f} kW"
          f"（实际 {fc['photo_power_real'].mean():,.1f} kW）")
    # 逐发布时刻的光伏精度（发布时刻之后所有格子，含夜间）——03_forecast.py 已经仔细
    # 报过一遍，这里只留一行确认读进张量的值与那边一致
    for k, ih in enumerate(pe3.ISSUE_HOURS):
        s = ih * pe3.PER_HOUR
        mae = np.mean(np.abs(pv_m[:, k, s:] - fc["photo_power_real"][:, s:]))
        print(f"[PE3-FC]   {ih:>2}:00 发布的光伏：发布后 {pe3.SLOTS - s} 格 MAE {mae:,.1f} kW")

    pe3.run(fc["price"], fc["time"], load_m, pv_m,
            fc["load_real"], fc["photo_power_real"], OUT_FILE, "PE3-FC")


if __name__ == "__main__":
    main()
