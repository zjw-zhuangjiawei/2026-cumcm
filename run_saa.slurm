#!/bin/bash
#SBATCH --job-name=saa
#SBATCH --array=0-9
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --output=logs/saa_%A_%a.out

# 2026 CUMCM C 题 问题 2：SAA 批量求解。
#
# 逐日求解天然串行：第 d 天的初始储电量是第 d-1 天的日末储电量，365 天必须顺序
# 求解，因此**不能**把一天切成一个作业来并行。Solrlm 上能并行的维度是**随机种子**：
# 每个数组任务用不同种子独立跑一遍全年 SAA，得到 SAA 抽样误差的样本，进而给出
# 目标值的均值与置信区间（SAA 的标准做法）。
#
# --cpus-per-task=1：HiGHS 的多线程对这类中小规模模型无增益，实测 22 核与单核持平，
# 多要核只会白占队列资源。
#
# --time=01:30:00：02_saa.py 改成两阶段（储能逐情景、纯 LP）后单日约 1.5 s，
# 365 天约 10 min，留足余量。

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# 每个任务一个独立种子；输出文件按种子分开，避免数组任务互相覆盖
export SAA_SEED=$((20260910 + SLURM_ARRAY_TASK_ID))
export SAA_N_SCEN="${SAA_N_SCEN:-200}"
export SAA_OUT_FILE="plan_02_saa_seed${SAA_SEED}.csv"

uv sync --frozen
uv run --frozen python 02_saa.py

echo "seed=${SAA_SEED} 完成，结果写入 ${SAA_OUT_FILE}"
