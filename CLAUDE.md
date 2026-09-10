# CLAUDE.md

本仓库为 2026 全国大学生数学建模竞赛（CUMCM）C 题的工作目录。使用 `uv` 管理 Python 环境与依赖。

## 环境

- Python 3.12（`.python-version`），由 uv 自动下载与切换。
- 虚拟环境固定在项目根目录 `.venv/`，已加入 `.gitignore`，不要手动创建或修改。
- 依赖：`numpy`、`polars`、`scipy`、`pulp`；构建后端为 `uv_build`，包代码位于 `src/2026_cumcm/`。

## 命令

一律通过 `uv run` 执行 Python，它会自动同步环境后再运行：

```bash
uv run python 01.py          # 运行根目录下的求解脚本
uv run python 01_pulp.py
uv run python -c "import pulp; print(pulp.__version__)"
```

依赖管理：

```bash
uv add pandas                # 添加运行时依赖并更新 pyproject.toml + uv.lock
uv add --dev pytest          # 添加开发依赖
uv remove pandas             # 移除依赖
uv sync                      # 按 uv.lock 同步环境（切换分支、拉取代码后执行）
uv lock --upgrade-package numpy   # 只升级指定包
```

## 约定

- 禁止使用 `pip install`、`python -m venv`、`conda`、`pipenv`、`poetry`。需要安装包时用 `uv add`，不要手改 `pyproject.toml` 的 `dependencies`。
- 禁止裸调 `python` / `python3`。总是用 `uv run python`，否则可能落到系统解释器或错误的环境。
- `uv.lock` 必须提交到版本库；它是可复现求解结果的前提。不要手工编辑。
- 求解脚本写在仓库根目录（如 `01.py`、`02.py`），按题号命名；可复用的通用逻辑才放进 `src/2026_cumcm/`。
- 输入数据在 `附件/`，输出结果以 CSV 形式落在根目录（如 `plan_01.csv`）。数据文件用 `polars` 读写。
- 求解结果需要可复现：固定随机种子，脚本重复运行应得到相同输出。
- 提交信息禁止添加 `Co-Authored-By` trailer 及任何形式的 Claude 署名，commit 保持单一作者（Zhuang Jiawei）。若已推送到远端才发现带署名，改写历史后 force-push。

## 工作流

1. 改动依赖 → 说明改了什么、为什么。
2. 写完求解脚本 → 用 `uv run python <脚本>` 实跑一遍，确认无报错且输出文件已生成。
3. 提交前执行 `uv sync` 确认 `uv.lock` 与 `pyproject.toml` 一致。
