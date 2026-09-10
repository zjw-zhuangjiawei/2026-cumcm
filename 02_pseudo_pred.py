"""生成测试优化模型用的模拟预测序列 stable_02_pseudo_pred.csv。

思路：把 365 天 × 144 时段的负荷/光伏实际值看成同一时段上的 365 个样本，
用中心 7 天窗口（±3 天，同一天内时段）的均值作为"预测期望"，窗口内样本
标准差作为"预测标准差"，即预测模型落地前的占位物。

输出 5 列：time, load_pred, photo_power_pred, load_std, photo_power_std。
"""

import numpy as np
import polars as pl

SRC = "stable_02_combined.csv"
OUT = "stable_02_pseudo_pred.csv"
SLOTS = 144  # 每天时段数，10 分钟一个
HALF_WINDOW = 3  # 中心窗口 ±3 天，共 7 天


def smooth_stats(matrix: np.ndarray, half: int) -> tuple[np.ndarray, np.ndarray]:
    """对 (天数, 时段数) 矩阵沿天数轴取中心窗口均值和样本标准差。

    边界用边缘值填充（np.pad mode="edge"），因此首尾几天的窗口会重复计入
    边缘日，属边界近似；只有两端各 half 天的结果受到影响。
    """
    padded = np.pad(matrix, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0)
    mean = windows.mean(axis=-1)
    std = windows.std(axis=-1, ddof=1)
    return mean, std


def main() -> None:
    df = pl.read_csv(SRC)
    # 文件按天、按时段顺序写出，故按 144 直接切块即得 (天数, 时段数) 矩阵。
    # 不能用时间戳的日历日分组：当天 24:00 已落在次日。
    assert df.height % SLOTS == 0, "行数不是 144 的整数倍"
    n_days = df.height // SLOTS

    def grid(col: str) -> np.ndarray:
        return df[col].to_numpy().reshape(n_days, SLOTS)

    load, pv = grid("load"), grid("photo_power")
    load_pred, load_std = smooth_stats(load, HALF_WINDOW)
    pv_pred, pv_std = smooth_stats(pv, HALF_WINDOW)

    assert load_std.min() >= 0 and pv_std.min() >= 0, "标准差出现负值"
    assert load_pred.std() < load.std(), "平滑后的负荷波动未变小"

    out = pl.DataFrame(
        {
            "time": df["time"],
            "load_pred": load_pred.reshape(-1),
            "photo_power_pred": pv_pred.reshape(-1),
            "load_std": load_std.reshape(-1),
            "photo_power_std": pv_std.reshape(-1),
        }
    )
    out.write_csv(OUT)
    print(
        f"{OUT}: {out.height} 行\n"
        f"负荷 均值 {load.mean():.1f} kW, 平滑后期望波动 {load_pred.std():.1f} kW, "
        f"平均标准差 {load_std.mean():.1f} kW\n"
        f"光伏 均值 {pv.mean():.1f} kW, 平滑后期望波动 {pv_pred.std():.1f} kW, "
        f"平均标准差 {pv_std.mean():.1f} kW"
    )


if __name__ == "__main__":
    main()
