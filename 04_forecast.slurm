#!/bin/bash
#SBATCH --job-name=fc04
#SBATCH --array=0-19
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/fc04_%A_%a.out

# 2026 CUMCM C 题 问题 4：滚动外推电价的分片并行。
#
# 各发布日互相独立，所以能按发布日切开并行：训练只读发布日**之前**的实际值，
# h=2 的特征缓冲在同一次迭代内建好又复原，分片只是把 `(i - start) % N == task`
# 的日子挑出来跑。分片不改数值——合并后与单进程跑的结果逐行相同。
#
# 切法取**交错**而非连续区间：晚期发布日的训练集更大、单日更慢，交错能把慢日子
# 摊到每个任务上，避免最后一个分片拖尾。
#
# 每任务约 17 个发布日 × 1 个序列（02 是 2 个序列），单核约 5 分钟，故 --time 取 1 小时。
# 取 N_CHUNKS=20 是因为本机 22 核；换机器就改 --array 与 N_CHUNKS，两处必须一致。
#
# 提交与合并：
#   sbatch 04_forecast.slurm
#   # 全部任务结束后（或 --dependency=afterok:<array_jobid> 提交一个合并作业）：
#   uv run --frozen python 04_forecast.py merge
#
# 本机没有 Slurm 时用同样的分片跑：
#   seq 0 19 | xargs -P 20 -I{} env LGBM_THREADS=1 uv run python 04_forecast.py {} 20

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

N_CHUNKS=20            # 必须与 --array 的上界一致：array=0-(N_CHUNKS-1)
export LGBM_THREADS=1  # 单核作业；不设的话每个任务都开满核，20 个任务互相抢 CPU

uv sync --frozen
uv run --frozen python 04_forecast.py "${SLURM_ARRAY_TASK_ID}" "${N_CHUNKS}"

echo "分片 ${SLURM_ARRAY_TASK_ID}/${N_CHUNKS} 完成"
