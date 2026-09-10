"""把附件 2 的宽表（365 天 × 144 时段）整理成单一长表 stable_02_combined.csv。

三列：time、load、photo_power。
时间戳取时段终点，与附件 1 一致（首列 "0:10" 表示 00:00–00:10，"0:00+1" 表示当天 24:00）。
"""

import datetime as dt

import polars as pl

LOAD_FILE = "stable_02_01.csv"
PV_FILE = "stable_02_02.csv"
OUT_FILE = "stable_02_combined.csv"
SLOTS = 144


def slot_offsets() -> list[dt.timedelta]:
    """第 i 列对应时段终点，即距当天 00:00 的 (i+1)*10 分钟。"""
    return [dt.timedelta(minutes=(i + 1) * 10) for i in range(SLOTS)]


def read_wide(path: str) -> tuple[list[dt.datetime], list[list[float]]]:
    df = pl.read_csv(path)
    days = [dt.datetime.strptime(d, "%Y-%m-%d") for d in df[df.columns[0]].to_list()]
    return days, df.select(df.columns[1:]).to_numpy().tolist()


def main() -> None:
    days, load = read_wide(LOAD_FILE)
    days_pv, pv = read_wide(PV_FILE)
    assert days == days_pv, "两个文件的日期序列不一致"
    assert len(load[0]) == SLOTS and len(pv[0]) == SLOTS, "时段数不是 144"

    offsets = slot_offsets()
    rows = [
        (day + offset, lo, pv_val)
        for day, lo_row, pv_row in zip(days, load, pv)
        for offset, lo, pv_val in zip(offsets, lo_row, pv_row)
    ]
    out = pl.DataFrame(rows, schema=["time", "load", "photo_power"], orient="row")
    out.write_csv(OUT_FILE)
    print(f"{OUT_FILE}: {out.height} 行, {out['time'].min()} ~ {out['time'].max()}")


if __name__ == "__main__":
    main()
