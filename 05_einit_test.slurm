#!/bin/bash
#SBATCH --job-name=einit
#SBATCH --array=0-19
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/einit_%A_%a.out

# 2026 CUMCM C 题：储电量初值 E_INIT 的敏感性分析。
#
# 把 E_INIT 从 6000 kWh 挪到 1200 / 3600 / 6000 / 8400 / 10800（E_MIN ~ E_MAX 等距
# 五点），四个 SAA 脚本各跑一遍，共 5 × 4 = 20 个任务。阵列下标 i 映射为
#
#     E_INIT = VALUES[i / 4]        SCRIPT = SCRIPTS[i % 4]
#
# **为什么能并行**：单次 SAA 的全年 334 天必须逐日串行（第 d 天的初始储电量是第 d-1
# 天的日末**实际**储电量），所以并行维度只能是 (E_INIT, 脚本) 这个外积——20 个进程
# 互相独立，各有自己的模块状态与 HiGHS 模型缓存，不共享任何东西，结果与串行逐位相同。
#
# --cpus-per-task=1：HiGHS 对这类中小规模 LP 多线程无增益（实测 22 核与单核持平）。
# --time=02:00:00：最慢的是 03_saa_forecast.py，SAA_PART=both 要跑两段（调整 670 s +
# 对照支），集群上实测 20 分 10 秒；单段的 04_saa_03_forecast.py 是 804 s / 13 分 27 秒。
# 留足余量。任务同时在跑时，墙钟约等于最慢的那一个。
#
# **不改任何源文件**：包装器在导入目标脚本之前把 02_pe.E_INIT 与 03_pe.E_INIT 改成
# 目标值，再 runpy 执行目标脚本。两份都要改，因为 03_pe 在 import 时把 pe.E_INIT
# **拷贝**成了自己的模块全局（03_pe.py:52），只改 02_pe 到不了问题 3/4-3 那一支。
# 默认值 6000 不动，四个脚本单独运行时行为逐位不变。输出一律落在 einit_out/，
# 绝不覆盖根目录已跟踪的 plan_*.csv——这正是 SAA_OUT_FILE 与 SAA_BASE_OUT_FILE
# 两个环境变量存在的理由（后者给 03 支的"不调整"对照改道，见下面的 export）。
#
# 提交与汇总：
#   sbatch 05_einit_test.slurm
#   # 等 20 个任务全部 COMPLETED 之后再汇总：
#   bash 05_einit_test.slurm merge
#
# 本机没有 Slurm 时用同样的下标跑（22 核，20 个进程并行）：
#   seq 0 19 | xargs -P 20 -I{} env SLURM_ARRAY_TASK_ID={} bash 05_einit_test.slurm
#
# **只跑其中几支**：EINIT_SCRIPTS 给逗号分隔的脚本名，没选中的阵列下标直接跳过，
# 所以 --array 与 N_SCRIPTS 都不用改。E_INIT 五点照旧全跑。
#
#   EINIT_SCRIPTS=03_saa_forecast.py,04_saa_03_forecast.py bash 05_einit_test.slurm
#
# 注意 merge 汇总的是 einit_out/*.log 的**全量**（它不认这个变量）：子集跑之前先清空
# einit_out/，否则新结果会和上一次留下的旧日志混在一张表里。merge 里逐日衰减与斜率
# 两节只对 02 支有定义，那一支缺席时自动跳过。

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

VALUES=(1200 3600 6000 8400 10800)  # 5 点等距，覆盖 E_MIN=1200 ~ E_MAX=10800
SCRIPTS=(02_saa_forecast.py 03_saa_forecast.py 04_saa_02_forecast.py 04_saa_03_forecast.py)
OUT_DIR=einit_out
N_SCRIPTS=${#SCRIPTS[@]}  # 必须与 --array 的上界一致：20 = ${#VALUES[@]} × N_SCRIPTS
EINIT_SCRIPTS=${EINIT_SCRIPTS:-}  # 空的 = 四支全跑

# ---------------------------------------------------------------- merge：汇总
if [[ "${1:-}" == "merge" ]]; then
    uv sync --frozen
    uv run --frozen python - <<'PY'
import glob
import os
import re

import numpy as np
import polars as pl

OUT_DIR, SLOTS, RATIO = "einit_out", 144, 5.0  # RATIO = 紧急购电倍数

# 年度汇总行在输出里各出现一次。先按"表 3 指定日期结果"把日志切两半——后半段是逐日期
# 明细，里面也有"计划购电量 X kWh"这种字样，不切会抓错。
PAT = {
    "total": re.compile(r"全年总购电费\s*([\d,]+(?:\.\d+)?)\s*元"),
    "plan_kwh": re.compile(r"计划购电量\s*([\d,]+(?:\.\d+)?)\s*kWh"),
    "plan_cost": re.compile(r"计划购电费\s*([\d,]+(?:\.\d+)?)\s*元"),
    "em_kwh": re.compile(r"紧急购电量\s*([\d,]+(?:\.\d+)?)\s*kWh"),
    "em_cost": re.compile(r"紧急购电费\s*([\d,]+(?:\.\d+)?)\s*元"),
    "cur_kwh": re.compile(r"弃光量\s*([\d,]+(?:\.\d+)?)\s*kWh"),
    "end_soc": re.compile(r"期末储电量\s*([\d,]+(?:\.\d+)?)\s*kWh"),
}
FIELDS = list(PAT)


def grab(text: str, key: str) -> float:
    m = PAT[key].search(text)
    assert m, f"日志里找不到 {key}"
    return float(m.group(1).replace(",", ""))


rows = []
for path in sorted(glob.glob(f"{OUT_DIR}/*.log")):
    e_init, script = os.path.basename(path)[:-4].split("__")
    head = open(path, encoding="utf-8").read().split("表 3 指定日期")[0]
    rows.append((float(e_init), script, *(grab(head, k) for k in FIELDS)))
assert rows, f"{OUT_DIR}/ 下没有日志，先跑阵列作业"

df = pl.DataFrame(rows, schema=["e_init", "script", *FIELDS], orient="row").sort(
    ["script", "e_init"]
)
df.write_csv("einit_sensitivity.csv")

print(f"\n{'脚本':<20}{'E_INIT':>8}{'总费用/元':>16}{'对 6000 的差/元':>18}{'期末储电量':>12}")
for script in df["script"].unique(maintain_order=True):
    sub = df.filter(pl.col("script") == script).sort("e_init")
    ref = float(sub.filter(pl.col("e_init") == 6000.0)["total"][0])
    for r in sub.iter_rows(named=True):
        print(f"{script:<20}{r['e_init']:>8g}{r['total']:>16,.1f}"
              f"{r['total'] - ref:>+18,.1f}{r['end_soc']:>12,.1f}")
    span = float(sub["total"].max() - sub["total"].min())
    print(f"{'全区间跨度':<20}{'':>8}{span:>16,.1f}{100 * span / ref:>17.3f}%")

# ---- 逐日费用衰减 ----
# 只有 02 那一支的结算足够干净（Σ price·buy + 5·Σ price·em，电价每天相同），
# 所以衰减曲线只在这一支上做。03/04 那三支含偏差费与逐时电价，口径不通用。
# EINIT_SCRIPTS 挑子集跑时 02 支可能缺席，那两节就没有定义，跳过（CSV 上面已经写完）。
if "02_saa_forecast" not in df["script"].to_list():
    print("\n本次没有跑 02_saa_forecast.py，逐日衰减与斜率两节需要它，跳过。")
    raise SystemExit(0)

price = pl.read_csv("stable_01.csv")["price"].to_numpy()
assert len(price) == SLOTS, "电价序列长度不是 144"


def daily_cost(e_init: float, stem: str) -> np.ndarray:
    d = pl.read_csv(f"{OUT_DIR}/{e_init:g}__{stem}.csv")
    buy = d["buy_kwh"].to_numpy().reshape(-1, SLOTS)
    em = d["emergency_kwh"].to_numpy().reshape(-1, SLOTS)
    return (buy + RATIO * em) @ price


# 自检：从 CSV 复算的全年费用必须与日志里的汇总行对得上（CSV 里 kWh 只留 4 位小数，
# 48096 行的舍入累计到几元，所以容差给 10 元 = 基线的 1e-6）。
base = daily_cost(6000.0, "02_saa_forecast")
logged = df.filter((pl.col("script") == "02_saa_forecast") & (pl.col("e_init") == 6000.0))[
    "total"
][0]
resid = abs(base.sum() - logged)
assert resid < 10.0, f"从 CSV 复算的全年费用与日志差 {resid:.1f} 元，口径不一致"
print(f"\n复算校验：E_INIT=6000 的 02 支路，CSV 复算 {base.sum():,.1f} 元 vs "
      f"日志 {logged:,.1f} 元，差 {resid:.2f} 元")

others = [v for v in (1200.0, 3600.0, 8400.0, 10800.0)]
curves = {v: daily_cost(v, "02_saa_forecast") - base for v in others}
print("\n逐日总费用相对 E_INIT=6000 的差（元），02 支路，前 20 天")
print("     天次  " + "".join(f"{v:>10g}" for v in others))
for d in range(20):
    print(f"  {d + 1:>6d}  " + "".join(f"{curves[v][d]:>10.2f}" for v in others))

print("\n衰减长度（02 支路，|逐日差| 最后一次 ≥ 1 元的天次）")
for v, c in curves.items():
    nz = np.nonzero(np.abs(c) >= 1.0)[0]
    if nz.size:
        last = int(nz[-1])
        print(f"  E_INIT={v:g}：第 {last + 1} 天 {c[last]:+,.2f} 元，此后全程 < 1 元")
    else:
        print(f"  E_INIT={v:g}：全程逐日差 < 1 元")

print("\n全年差 vs 第 1 天的差（02 支路）")
for v, c in curves.items():
    print(f"  E_INIT={v:g}：第 1 天 {c[0]:+,.2f} 元，全年 {c.sum():+,.2f} 元")

# ---- 斜率 ----
# 日末无终端约束时，初值那点电最终会被全部用掉（期末一律停在 E_MIN），所以预期
# Δ费用 ≈ −η × δ × (被替代的那度电的价)，斜率应基本恒定。拿 02 支路的购电加权
# 平均电价做基准，斜率明显偏平说明撞上了功率/容量墙。
sub = df.filter(pl.col("script") == "02_saa_forecast").sort("e_init")
k, b = np.polyfit(sub["e_init"].to_numpy(), sub["total"].to_numpy(), 1)
d6 = pl.read_csv(f"{OUT_DIR}/6000__02_saa_forecast.csv")
buy6 = d6["buy_kwh"].to_numpy().reshape(-1, SLOTS)
wavg = float((buy6 @ price).sum() / buy6.sum())  # 购电加权平均电价，不是时序平均
print(f"\n02 支路线性拟合：斜率 {k:+.4f} 元/kWh，截距 {b:,.0f} 元")
print(f"基准（η=0.9 × 购电加权平均电价 {wavg:.4f}）：{-0.9 * wavg:+.4f} 元/kWh")

print("\n写入 einit_sensitivity.csv")
PY
    exit 0
fi

# ---------------------------------------------------------------- 阵列任务
i=${SLURM_ARRAY_TASK_ID:?未设置 SLURM_ARRAY_TASK_ID；本机跑法见文件头的 xargs 那一行}
E_INIT=${VALUES[$((i / N_SCRIPTS))]}
SCRIPT=${SCRIPTS[$((i % N_SCRIPTS))]}
TAG="${E_INIT}__${SCRIPT%.py}"
LOG="$OUT_DIR/$TAG.log"

# EINIT_SCRIPTS 只挑几支时，其余下标直接跳过（放在 uv sync 之前，省掉无谓的环境同步）
if [[ -n "$EINIT_SCRIPTS" && ",$EINIT_SCRIPTS," != *",$SCRIPT,"* ]]; then
    echo "跳过 E_INIT=${E_INIT} ${SCRIPT}（不在 EINIT_SCRIPTS 里）"
    exit 0
fi

mkdir -p "$OUT_DIR"
uv sync --frozen

export E_INIT SAA_OUT_FILE="$OUT_DIR/$TAG.csv"
# 03_saa_forecast.py 还会写一份"只执行 0:00 计划"的对照。它的默认路径是根目录的
# plan_03_saa_forecast_base.csv —— 5 个 E_INIT 任务会并发抢同一个已跟踪文件，必须改道。
export SAA_BASE_OUT_FILE="$OUT_DIR/$TAG_base.csv"
uv run --frozen python - "$SCRIPT" >"$LOG" 2>&1 <<'PY'
"""在改过 E_INIT 的模块状态下执行目标脚本，不改动任何源文件。"""

import importlib
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())  # `python -` 的 sys.path[0] 不保证是 cwd

e_init = float(os.environ["E_INIT"])
importlib.import_module("02_pe").E_INIT = e_init  # run() 在调用时才读这个全局
importlib.import_module("03_pe").E_INIT = e_init  # 03_pe 在 import 时拷贝了一份，得单独改

runpy.run_path(sys.argv[1], run_name="__main__")
PY

if ! grep -q "全年总购电费" "$LOG"; then
    echo "E_INIT=${E_INIT} ${SCRIPT} 失败，见 ${LOG}" >&2
    exit 1
fi

echo "E_INIT=${E_INIT} ${SCRIPT} 完成：$(grep -m1 -o '全年总购电费 [0-9,.]* 元' "$LOG")"
