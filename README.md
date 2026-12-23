# JevDrive — 用类型化决策模型（Jev）做闭环自动驾驶决策

把路况图像 + 自车/感知状态输入 Jev（候选动作选择），在 MetaDrive 上做闭环评测；
先用规则专家（teacher/oracle）做数据标注，再通过「采集 → 配平 → 训练 → 闭环评测 → 归因」循环迭代到 0 碰撞。

仓库：<https://github.com/TongLi0406/Jev>

## 当前状态（tag `v5`）

- Jev v4（图像 + 结构化状态，LoRA SFT，纯模型无安全罩）：
  - dev（200–211）：0.3 12/12、0.5 12/12 安全（**0 碰撞 0 出界**，均 117.3m / 100.3m）
  - 独立 test（300–319）：0.3 20/20、0.5 20/20 安全（**0 碰撞 0 出界**，均 116.0m / 95.0m）
- 关键修复：路口/弯道内转向改为跟随当前所处弯曲车道（而非过期导航车道），避免路口内变道后被甩出路面。
- 规则专家参照：dev 双密度 12/12；test 0.3 20/20；test_dense 19/20（seed 306 撞车，teacher 非完美）。

## 目录

| 路径 | 说明 |
|---|---|
| `scenarios.py` | 场景注册表：dev 200–211 / test 300–319，traffic 0.3 / 0.5 |
| `loop_eval.py` | 统一闭环评测：`--policy expert|jev`、`--checkpoint`、`--scenario`、`--shield` |
| `driver.py` | 底层驾驶执行器（车道保持、持久变道、路口限速、待完成变道蠕动） |
| `md_common.py` | 环境构造、状态抽取、障碍/车道/碰撞预测/路口特征、状态文本 |
| `expert_policy.py` | 规则专家（标签生成 teacher；含路口靠右避让、预测碰撞、慢车变道） |
| `safety.py` | 确定性安全罩（可选 `--shield`） |
| `collect_labeled.py` | 采集专家标签数据（支持多种子区间、多密度） |
| `make_balanced.py` | 类别配平 / 可选低速变道标签清理 |
| `collect_dagger.py` | DAgger 采集工具 |
| `eval_checkpoint.py` | 离线验证集评测 |
| `trace_seed.py` | 单种子逐步诊断 |
| `train_drive_v*.toml` | JevAny 训练配置（v3 / v3_fix1 / v4） |
| `results/loop/` | 各轮闭环结果（`*.summary.json` / `*.jsonl`） |
| `data/`、`runs/`、`models/` | 本地生成数据、训练产物、基座模型（**未上传 GitHub**） |

## 模型链接（不随仓库上传，本地保存）

- 基座模型：`Qwen/Qwen3.5-4B`（ModelScope: <https://modelscope.cn/models/Qwen/Qwen3.5-4B>）
- JevAny 代码：<https://github.com/SimpleJev/JevAny>（本地 `JevAny/`，含 ROCm/PIL 适配补丁）
- JevAny 预训练 LoRA：本地 `models/JevAny-Qwen3.5-4B-LoRA`
- 本仓库训练的决策 LoRA（已随仓库上传 `runs/drive_sft_*/`，每个约 62MB；仅保留最终产物，中间 `checkpoints/` 与 `trainer_state.pt` 因体积未上传）：
  - `runs/drive_sft_v1`、`runs/drive_sft_v2`、`runs/drive_sft_v3`、`runs/drive_sft_v3_fix1`、`runs/drive_sft_v4`
  - 每个目录包含 `adapter_model.safetensors`、`adapter_config.json`、`head.pt`、`training_config.json`、`training_metrics.json`、`trainer_state.json`
- 训练/评测数据：`data/drive_sft_v4/`（`records_*.jsonl`、`train_bal.jsonl`）

## 复现命令（Windows / ROCm，`.venv` 复用 `C:\Users\TL\rocm-env`）

```powershell
# 专家闭环
.venv\Scripts\python.exe loop_eval.py --policy expert --scenario dev --tag exp_dev
.venv\Scripts\python.exe loop_eval.py --policy expert --scenario dev_dense --tag exp_dev_dense

# 采集 + 配平
.venv\Scripts\python.exe collect_labeled.py --train-seeds 100-111 --val-seeds 140-143 --traffic 0.3,0.5 --out data/drive_sft_v4
.venv\Scripts\python.exe make_balanced.py --out-dir data/drive_sft_v4 --records records_train.jsonl --out-name train_bal.jsonl --caps "keep_lane:420,accelerate:440,brake:240,coast:280,nudge:260,change:120"

# 训练（需先 import jev_local 的补丁链；训练设 USE_HUB_KERNELS=NO）
$env:USE_HUB_KERNELS='NO'; .venv\Scripts\jevany.exe train --config train_drive_v4.toml

# Jev 闭环
.venv\Scripts\python.exe loop_eval.py --policy jev --checkpoint runs/drive_sft_v4 --scenario dev --tag v4_dev
```

## 版本记录

- `v1`：专家 dev 双档 0 碰撞 + Jev v3/v3_fix1
- `v2`：路口交通规则化专家（谨慎接近、左侧来车靠右避让）+ 路口状态特征
- `v3`：v4 模型 + 训练配置（含路口内禁止变道的驱动限制）
- `v4`：回退路口内禁止变道（会修复 0.3 出界但导致 dense 210 碰撞）；保留 v4 模型结果
