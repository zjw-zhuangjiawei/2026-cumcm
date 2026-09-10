"""把附件 3 的光伏预报宽表整理成单一长表 stable_03_long.csv。

原始 stable_03.csv 是宽表：365 天 × 4 个发布时刻（0:00、6:00、12:00、18:00），
每行 24 列逐小时预报值（预报1小时 … 预报24小时）。日期列只在每天首个发布时刻
出现，其余 3 行为空。

长表每行表示"某天某时刻发布、针对某个未来整点的预报"：

    day, issue_hour, horizon, valid_time, photo_power_fc

valid_time = day + issue_hour + horizon 小时（绝对时刻，跨日自然落到次日）。

**时序约定**：horizon = h 指发布时刻之后的第 h 个整点**小时区间**，即
horizon=1 是 00:00–01:00 这一段（发布时刻为 0:00 时）。已用附件 2 实际光伏
核验：按此时序对齐的逐小时 MAE 为 341 kW，错开一小时则升到 967 kW。

发布时刻本身那个小时不在预报范围内：0:00 发布的 horizon=1 覆盖 00:00–01:00，
而发布动作发生在 0:00 整，该小时的光伏调度无法再改。

单位：photo_power_fc 为 kW。
"""

import datetime as dt

import polars as pl

SRC = "stable_03.csv"
OUT = "stable_03_long.csv"
ISSUE_HOURS = (0, 6, 12, 18)
HORIZONS = 24
N_DAYS = 365


def main() -> None:
    df = pl.read_csv(SRC)
    assert df.height == N_DAYS * len(ISSUE_HOURS), "行数不是 365 天 × 4 个发布时刻"
    assert df["预报时刻"].to_list() == [f"{h}:00" for h in ISSUE_HOURS] * N_DAYS, (
        "发布时刻序列不是每天 0:00/6:00/12:00/18:00 循环"
    )

    # 日期列只在每天首行出现，向下填充补齐其余 3 行
    days_raw = df["日期"].fill_null(strategy="forward").to_list()
    days = [dt.datetime.strptime(d, "%Y-%m-%d") for d in days_raw]

    fc_cols = [f"预报{h}小时" for h in range(1, HORIZONS + 1)]
    values = df.select(fc_cols).to_numpy().tolist()

    rows = []
    for day, issue_hour, row in zip(days, [h for h in ISSUE_HOURS] * N_DAYS, values):
        issue_at = day + dt.timedelta(hours=issue_hour)
        for horizon, fc in enumerate(row, start=1):
            rows.append(
                (
                    day.date().isoformat(),
                    issue_hour,
                    horizon,
                    (issue_at + dt.timedelta(hours=horizon)).isoformat(),
                    float(fc),
                )
            )

    out = pl.DataFrame(
        rows,
        schema=["day", "issue_hour", "horizon", "valid_time", "photo_power_fc"],
        orient="row",
    )
    out.write_csv(OUT)
    print(
        f"{OUT}: {out.height} 行 = {N_DAYS} 天 × {len(ISSUE_HOURS)} 发布时刻 × {HORIZONS} 小时\n"
        f"预报光伏 均值 {out['photo_power_fc'].mean():.1f} kW, "
        f"最大 {out['photo_power_fc'].max():.1f} kW"
    )


if __name__ == "__main__":
    main()
