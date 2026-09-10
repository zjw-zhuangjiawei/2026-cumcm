"""把附件 2 的负荷/光伏预测宽表（334 天 × 144 时段）整理成单一长表
02_forecast_combined.csv。

三列：time、load_pred、photo_power_pred。
时间戳取时段终点，与 02_prepare.py 的 stable_02_combined.csv 一致
（首列 "0:10" 表示 00:00–00:10，"0:00+1" 表示当天 24:00，即次日 00:00）。
"""

import datetime as dt

import polars as pl

LOAD_FILE = "02_forecast_01.csv"
PV_FILE = "02_forecast_02.csv"
OUT_FILE = "02_forecast_combined.csv"
SLOTS = 144


def slot_offsets() -> list[dt.timedelta]:
    """第 i 列对应时段终点，即距当天 00:00 的 (i+1)*10 分钟。"""
    return [dt.timedelta(minutes=(i + 1) * 10) for i in range(SLOTS)]


def read_wide(path: str) -> tuple[list[dt.datetime], list[list[float]]]:
    # None：扫全表推断类型。光伏预报含 6.7E-06 这类科学计数法，默认只扫前 100 行
    # 会把全是 0 的列判成整数。
    df = pl.read_csv(path, infer_schema_length=None)
    days = [
        dt.datetime.strptime(d, "%Y-%m-%d %H:%M:%S") for d in df[df.columns[0]].to_list()
    ]
    values = df.select(df.columns[1:]).cast(pl.Float64).to_numpy().tolist()
    return days, values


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
    out = pl.DataFrame(
        rows, schema=["time", "load_pred", "photo_power_pred"], orient="row"
    )
    out.write_csv(OUT_FILE)
    print(
        f"{OUT_FILE}: {out.height} 行 ({len(days)} 天 × {SLOTS} 时段), "
        f"{out['time'].min()} ~ {out['time'].max()}"
    )


if __name__ == "__main__":
    main()
