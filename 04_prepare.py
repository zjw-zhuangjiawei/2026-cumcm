"""把附件 4 的电价宽表（365 天 × 144 时段）整理成单一长表 stable_04_long.csv。

两列：time、price（元/kWh）。
时间戳取时段终点，与附件 2/3 一致（首列 "0:10" 表示 00:00–00:10，"0:00+1" 表示当天 24:00）。
"""

import datetime as dt

import polars as pl

SRC = "stable_04.csv"
OUT_FILE = "stable_04_long.csv"
SLOTS = 144


def slot_offsets() -> list[dt.timedelta]:
    """第 i 列对应时段终点，即距当天 00:00 的 (i+1)*10 分钟。"""
    return [dt.timedelta(minutes=(i + 1) * 10) for i in range(SLOTS)]


def main() -> None:
    df = pl.read_csv(SRC)
    assert df.width == SLOTS + 1, f"列数不是 1 + {SLOTS}，实际 {df.width}"

    days = [dt.datetime.strptime(d, "%Y-%m-%d") for d in df[df.columns[0]].to_list()]
    assert days == sorted(set(days)), "日期不是逐日递增"

    offsets = slot_offsets()
    rows = [
        (day + offset, price)
        for day, row in zip(days, df.select(df.columns[1:]).to_numpy().tolist())
        for offset, price in zip(offsets, row)
    ]
    out = pl.DataFrame(rows, schema=["time", "price"], orient="row")
    assert out.height == len(days) * SLOTS, "行数不是天数 × 144"
    assert out["price"].is_finite().all(), "电价含缺失值"

    out.write_csv(OUT_FILE)
    print(
        f"{OUT_FILE}: {out.height} 行 = {len(days)} 天 × {SLOTS} 时段, "
        f"{out['time'].min()} ~ {out['time'].max()}\n"
        f"电价 均值 {out['price'].mean():.4f} 元/kWh，"
        f"区间 [{out['price'].min():.4f}, {out['price'].max():.4f}] 元/kWh"
    )


if __name__ == "__main__":
    main()
