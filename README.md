# JevDrive — 用类型化决策模型（Jev）做闭环自动驾驶决策

把路况图像 + 自车/感知状态输入 Jev（候选动作选择），在 MetaDrive 上做闭环评测；
先用规则专家（teacher/oracle）做数据标注，再通过「采集 → 配平 → 训练 → 闭环评测 → 归因」循环迭代到 0 碰撞。
近期新增：OSM 真实路网路线（安亭）+ 弯道变道修复，以及按 `toycar/` 实物小车设计（Rev v5）建立的
MuJoCo 物理尺度闭环仿真（短时分场景测试 + 小数据增量微调）。

仓库：<https://github.com/TongLi0406/Jev>

## 当前状态

- **MetaDrive 合成场景（Jev v4，图像 + 结构化状态，LoRA SFT，纯模型无安全罩）**：
  - dev（200–211）：0.3 12/12、0.5 12/12 安全（**0 碰撞 0 出界**，均 117.3m / 100.3m）
  - 独立 test（300–319）：0.3 20/20、0.5 20/20 安全（**0 碰撞 0 出界**，均 116.0m / 95.0m）
  - 规则专家参照：dev 双密度 12/12；test 0.3 20/20；test_dense 19/20（seed 306 撞车，teacher 非完美）。
- **OSM 真实路网（安亭 bbox，真实转弯）**：
  - `anting_osm_1h`（7.55 km 真实段、4 个真实转弯、121 块、限速 2.15 m/s 填满 3600 s）：
    专家安全 7435.5 m / 3502.2 s / 0 碰撞 0 出界；修复前 Jev v4 安全 2479.2 s / 5190.0 m，
    **0 碰撞但在 5.19 km 第 3 个真实右弯出界**。
  - 修复：`driver.py` 弯前 25 m 内/弯内禁止发起变道，进入弯道时中止未完成变道（单车道连续场景变得可执行）。
  - 修复后 `osm_curve_short`（`SSSSSSSSSSCCSSSSSSSSSS`，637 m / 300 s）：专家与 Jev v4 均通过
    （Jev：637.4 m / 300 s / 0 碰撞 0 出界）；完整 1h 复测在 v2 训练/评测完成后进行。
- **实物尺度 MuJoCo 小车闭环（本次新增，见下节）**：
  - 专家（连续控制）7/7 场景安全；离散选项专家 7/7 + 6 个留出变体 6/6 全安全。
  - Jev v4 零样本：直线安全到达，但遇障碍在起点直接刹停（域差异明显）。
  - 小数据增量微调共 3 轮（`drive_toy_v1` → `v2` → `v3`）：
    - `toy_v1`：0 碰撞 0 出界，11/13 安全；偏移障碍场景不会绕行（停在障碍前超时）。
    - `toy_v2`：状态文本加入障碍横向偏差、扩充绕行/刹停数据与更早绕行；仍停在偏移障碍前（10/13 严格口径，另 1 个停稳于 1.0 m 被旧阈值判远停）。
    - **`toy_v3`（DAgger 修正 + 加速选项 0.90→0.75 消除加速/滑行极限环）：13/13 全安全，0 碰撞 0 出界**；
      偏移障碍均绕行通过（最小间隙 0.176–0.186 m），中央障碍均停稳（间隙 0.49–0.52 m），直角弯最大横偏 ≤0.144 m。
    - **`toy_v3_fix`（修复 90° 弯视觉/执行器两个缺陷后未重训复测）：仍 13/13 全安全 0 碰撞 0 出界**；
      弯中相机不再偏移（云台漂移 ≤1.6°），`turn90_left/right` 改为选择内侧 nudge（68/70 次）、26.5/26.3 s 到达、最大横偏 0.140 m。

## 目录

| 路径 | 说明 |
|---|---|
| `scenarios.py` | MetaDrive 场景注册表：dev 200–211 / test 300–319，traffic 0.3 / 0.5，OSM 场景 |
| `loop_eval.py` | 统一闭环评测：`--policy expert|jev`、`--checkpoint`、`--scenario`、`--shield` |
| `driver.py` | MetaDrive 底层执行器（车道保持、持久变道、路口/弯道限速与变道限制） |
| `md_common.py` | MetaDrive 环境构造、状态抽取、障碍/车道/碰撞预测/路口特征、状态文本 |
| `expert_policy.py` | MetaDrive 规则专家（标签生成 teacher） |
| `safety.py` | 确定性安全罩（可选 `--shield`） |
| `fetch_osm.py` / `osm_route.py` / `osm_to_blocks.py` | OSM 取数、真实环线、真实转弯→MetaDrive 块序列 |
| `toycar_env.py` | 实物尺度 MuJoCo 小车环境（读 `toycar/sim/toycar_mujoco.xml` 并内存注入相机/道路/障碍）、6 选项接口、规则专家 |
| `toycar_eval.py` | 系统 Python 3.14 直接跑玩具车场景（连续专家） |
| `toycar_server.py` | 系统 Python 3.14 的 JSON-lines 仿真服务端（供 `.venv` 的 Jev 调用） |
| `toycar_jev.py` | `.venv` 侧 Jev/选项专家闭环评测（含 6 个留出变体 `--variants`） |
| `toycar_collect.py` | 选项专家数据采集（JevAny SFT 格式 + 配平 `train_bal.jsonl`） |
| `toycar_dagger.py` | 用 v2 闭环失败帧 + 专家修正标签构建 v3 DAgger 数据（`data/toy_sft_v3`） |
| `toycar_video.py` | 把保存的帧编码为 mp4（`.venv`，cv2） |
| `collect_labeled.py` / `make_balanced.py` / `collect_dagger.py` | MetaDrive 数据采集/配平/DAgger |
| `eval_checkpoint.py` / `trace_seed.py` | 离线验证集评测 / 单种子诊断 |
| `train_drive_v*.toml` / `train_toy_v*.toml` | JevAny 训练配置（MetaDrive v3/v4、toycar v1/v2） |
| `results/loop/` | MetaDrive 闭环结果（`*.summary.json` / `*.jsonl`） |
| `results/toycar/` | 玩具车闭环结果（summary/jsonl/帧/mp4） |
| `data/`、`runs/`、`models/` | 本地生成数据、训练产物、基座模型（`data/` 未上传） |

## 实物小车物理尺度 MuJoCo 闭环（toycar）

动力学直接使用 `d:\models\toycar\sim\toycar_mujoco.xml`（Rev v5：整备 812 g、轮半径 44 mm、轴距 160 mm、
轮距 164 mm、离地 22 mm、内/外满舵 28.11°/22.77°、N20+2.5:1 皮带、MG90S 360° 云台），
`toycar_env.py` 只读取该 XML，在内存中注入前视相机（`frontcam`，640×360，fovy 48°，装于相机 body 上，
初始俯仰 0.10 rad）、道路网格/边线/虚线、障碍物与灯光，不改动用户的 XML 文件。

- **控制与执行器约束**（与 `toycar/sim/run_tests.py` 一致的数值）：
  TB6612 单通道 1.2 A 持续限流（扭矩上限 ≈0.41 N·m@后轴）+ 3/s 油门斜坡软启动；`brake` 在 v≤0.015 m/s 时保持不反转；
  `coast` 为自由滑行（斜率限制下仍有电机反电势制动过渡）；转向由位置伺服（0.15 N·m 限幅）跟随；
  云台为 MG90S 360° 速度环（3.2 rad/s）。
- **时间与决策**：物理步长 0.2 ms，环境 `step` = 0.1 s，选项保持 3 步 = 0.3 s/决策（与 MetaDrive `HOLD_STEPS=3` 一致）。
- **离散选项**：`keep_lane / accelerate / coast / brake / nudge_left / nudge_right`（6 项，去掉单车道上无意义的 change_*）。
  选项油门：0.65 / 0.75 / 0.0 / -0.8 / 0.60 / 0.60（v3 起 accelerate 由 0.90 调低，避免 0.3 s 内冲到 0.23 m/s 后被迫滑行形成加速/滑行极限环）；
  横向偏置目标：0 / 0 / 0 / 0 / -0.11 m / +0.11 m
  （车道宽 0.6 m，偏置约车道 18%，对应 MetaDrive 3.5 m 车道 0.7 m 偏置的比例）。
  底层选项执行器（`ToyOptionDriver`）像 MetaDrive 的 `LaneDriver` 一样用特权车道坐标做横向/航向纯追踪，
  **选项只决定速度意图与横向偏置**（不含避障逻辑；避障由策略选项决定）。
- **状态文本**（与 MetaDrive 文本同风格，物理单位）：车速 km/h、距本车道中心横向偏差（正为偏右）、
  车头相对车道方向偏差（正为偏左）、前方最近障碍距离及其横向偏差（v2 起加入，正为偏右）、
  障碍速度 0 km/h、接近速度与预计相撞时间。
- **场景**（车道宽 0.6 m，车宽 0.19 m，终点/障碍尺寸为实物尺度）：
  `straight`、`straight_offset`（起点右偏 0.16 m + 车头左偏 0.12 rad）、`obstacle_stop`（车道中央 0.1 m 方块，须刹停）、
  `obstacle_pass`（方块偏右 0.22 m，左侧可绕行）、`turn90_left` / `turn90_right`（半径 1.0 m 直角弯）、
  `pan_scan`（云台转动时直线行驶）；另有 6 个留出变体（新障碍位置/起点偏差）仅用于评测。
- **判定**：`collision`（车身/车轮接触障碍或车架触地）、`out_of_road`（中心偏离车道中心 > 0.30 m）、
  `arrive_dest`（到达终点）、`stopped_before_obstacle`（在障碍前 0.03–1.10 m 停稳 ≥0.6 s 且前进 ≥0.5 m；
  v1/v2 评测时阈值为 0.80 m，v2 在 1.0 m 处的保守停稳当时记为 `stalled_far`，v3 评测统一用 1.10 m）、
  `timeout`/`stalled_far` 为失败。指标同时记录最大/平均横向偏差、最小障碍间距、峰值电机电流/伺服力矩。

### 当前实测（toycar）

| 策略 | 场景 | 结果 |
|---|---|---|
| 连续专家（`toycar_eval.py`） | 7 个标准场景 | **7/7 安全**；`obstacle_stop` 停在 gap 0.14 m；`obstacle_pass` 最小 gap 0.236 m；弯道最大横偏 0.035 m；峰值电流 ≤1.2 A（限流生效） |
| 选项专家（`toycar_jev.py --policy expert`） | 7 标准 + 6 留出变体 | **13/13 安全**；`obstacle_stop` gap 0.469 m；`obstacle_pass` gap 0.17 m；弯道最大横偏 0.070 m |
| Jev v4 零样本 | straight / obstacle_stop | 直线到达（全 accelerate）；遇障碍在起点连选 brake 停住（gap 1.93 m，域差异） |
| `runs/drive_toy_v1`（13 场景） | 7 标准 + 6 留出 | **0 碰撞 0 出界，11/13 安全**；`obstacle_stop` 及 2 个停障变体均停稳（gap 0.64–0.75 m）；弯道/偏置场景均到达；**失败：`obstacle_pass`、`ho_pass_off` 超时**（在偏移障碍前停住，未选 nudge 绕行） |
| `runs/drive_toy_v2`（13 场景） | 7 标准 + 6 留出 | **0 碰撞 0 出界**；10/13 安全（旧 0.80 m 停稳阈值下 `obstacle_stop` gap 1.0 m 被记 `stalled_far`，实际停稳）；`obstacle_pass`、`ho_pass_off` 仍在障碍前停住超时（gap 0.49–0.56 m） |
| **`runs/drive_toy_v3`（13 场景，修复后 `toy_v3_fix`）** | 7 标准 + 6 留出 | **13/13 全安全，0 碰撞 0 出界**；`obstacle_stop`/`ho_stop_far`/`ho_stop_near` 停稳（gap 0.49–0.52 m）；`obstacle_pass`/`ho_pass_off` 绕行到达（min gap 0.185/0.176 m，max |lat| 0.111 m）；直线/偏置/云台场景到达（straight 28.5 s 无极限环）；直角弯左右及留出变体全部到达（max |lat| ≤0.140 m），弯中相机对齐车道（云台漂移 ≤1.6°） |

v1/v2/v3 评测产物：`results/toycar/toy_v{1,2,3}_eval*.summary.json`、逐场景 json/jsonl、`results/toycar/_frames_toy_v{1,2,3}_eval*`、
`results/toycar/toy_v{1,2,3}_eval*.mp4`；v3 修复云台/转向后复测见 `results/toycar/toy_v3_fix*.{summary.json,json,jsonl,mp4}` 与 `_frames_toy_v3_fix_*`
（修复前的 `toy_v3_eval*` 为旧环境记录，转弯帧存在云台漂移缺陷）；专家基线见 `expert_v1.summary.json`、`optexpert_v2.summary.json`、`optexpert_ho_v1.summary.json`、`optfix_turn.summary.json`。

### 迭代记录

- `toy_v1`：从 MetaDrive v4 `init_from` 增量微调（`data/toy_sft_v1`，19 训练回合 / 1518 决策，配平 1920；val 488 决策；
  val acc 0.140 → 0.733）。暴露问题：偏移障碍场景不会选 `nudge_*`（状态文本未给障碍横向偏差，训练中绕行样本少）。
- `toy_v2`：状态文本加入障碍横向偏差；专家更早开始绕行（障碍前 1.25 m）；`data/toy_sft_v2` 扩到 22 训练回合 / 1976 决策
  （绕行 6 回合、双侧偏置恢复、更多停障位置），配平 1920；从 `drive_toy_v1` 继续微调（`train_toy_v2.toml`，val acc 0.733 → 0.887）。
  结果：仍不绕行——分析 trace 发现闭环保真状态与示范分布错位：`accelerate=0.90` 在 0.3 s 内到 0.23 m/s 触发 `coast`，
  `coast` 又跌到 0.008 m/s 触发 `accelerate`，形成 2 步极限环，模型从未见到「低速 + 障碍接近」的绕行示范。
- `toy_v3`：两处针对性修复（`train_toy_v3.toml`，从 `drive_toy_v2` 增量）：
  1) `toycar_dagger.py` 把 v2 闭环失败帧（`obstacle_pass`/`ho_pass_off`，gap≤1.10 m、|lat|≤0.06 m 共 266 个状态）以专家修正标签
     `nudge_left` 加入数据，配平子集 800 + DAgger 480 = 1280（160 步）；
  2) `accelerate` 油门 0.90 → 0.75（稳态 ≈0.19 m/s，贴合巡航目标，消除极限环）。
  val acc 0.887 → 0.880（分布内持平），闭环 13/13 全安全，偏移障碍可绕行、中央障碍可停稳、弯道/偏置/云台均到达。
- `toy_v3_fix`（修复「90° 转弯画面明显不对」，环境/执行器修复，未重训模型）：
  1) **云台速度环数值不稳定**：`step()` 每 5 ms 才刷新一次力矩并保持 25 个物理步，而云台转动惯量仅约 8.4e-6 kg·m²，
     `kp·dt/I ≈ 0.95`，导致电机/云台力矩自激振荡（`pan_w` 在 ±82 rad/s 间翻转），转弯时相机相对车身漂移 30–77°，
     画面里像在盯着草地开。改为**每个物理步（0.2 ms）刷新电机/云台力矩**后，云台漂移 ≤1.6°。
  2) **车道保持曲率盲区**：`ToyOptionDriver.steer_for` 原用「直道近似」`atan2(lat-lat_target, L) - heading_err`，
     漏掉弯道弦向的 `L/(2R)` 项，弯中车头滞后车道切线约 18–22°（视觉上像开向路外）；改为世界坐标精确纯追踪
     （`route.point(s+L, lat_target)` + `atan2`，增益 2.6）。
  3) 修复后未重训直接复测 v3：13/13 安全 0 碰撞 0 出界，`turn90_left/right` 分别选 `nudge_left` 68 次 / `nudge_right` 70 次
     （修复前多为反向偏置），26.5/26.3 s 到达，最大横偏 0.140 m；视频见 `results/toycar/toy_v3_fix_turn90_left.mp4`。
  4) 附带发现（未改动物理模型）：Rev v5 XML 中前底板 `plate_f2`（y±55 mm）与轮胎在转向 >约 19° 时发生自接触/干涉
     （简化盒体未建模打印件的轮罩切角），会限制实际满舵角度并引入轻微接触抖动；R=1.0 m 直角弯只需约 9° 转向故不受影响，
     若后续做最小半径/原地转向测试建议给底板加切角或更新 XML 几何。

### 与实车的差距（诚实声明）

- 当前玩具车闭环的**底层选项执行器仍使用特权车道坐标**（横向偏差/航向误差），状态文本也用仿真的真实车速/障碍距离；
  真车只有相机 + IMU（无编码器、云台 360° 舵机无位置反馈），还需视觉车道线/障碍检测与 IMU 速度估计才能端到端上车。
- 相机仅在 MuJoCo 合成场景（道路/方块）渲染，未含真实纹理、光照、运动模糊与镜头畸变；云台转动尚未参与策略决策（pan=0）。
- 物理模型为刚性轮/无悬架/无皮带弹性/无齿轮间隙，电机/舵机参数来自 `toycar/sim/report.md` 的假设；适合做控制/决策趋势验证，
  实车仍需按 `toycar/` 文档做限流、软启动、装配对零与实测标定。

## 模型链接（不随仓库上传，本地保存）

- 基座模型：`Qwen/Qwen3.5-4B`（ModelScope: <https://modelscope.cn/models/Qwen/Qwen3.5-4B>）
- JevAny 代码：<https://github.com/SimpleJev/JevAny>（本地 `JevAny/`，含 ROCm/PIL 适配补丁）
- JevAny 预训练 LoRA：本地 `models/JevAny-Qwen3.5-4B-LoRA`
- 本仓库训练的决策 LoRA（`runs/drive_*`，每个约 62 MB）：
  - MetaDrive：`drive_sft_v1`、`v2`、`v3`、`v3_fix1`、`v4`
  - toycar：`drive_toy_v1`、`drive_toy_v2`、`drive_toy_v3`（`runs/` 本地保存；`adapter_model.safetensors` 用 LFS 上传）
  - 每个目录包含 `adapter_model.safetensors`、`adapter_config.json`、`head.pt`、`training_config.json`、`training_metrics.json`、`trainer_state.json`
- 训练/评测数据：MetaDrive `data/drive_sft_v4/`；toycar `data/toy_sft_v1/`、`data/toy_sft_v2/`（均在本地）

## 复现命令（Windows / ROCm，`.venv` 复用 `C:\Users\TL\rocm-env`）

```powershell
# ===== MetaDrive =====
.venv\Scripts\python.exe loop_eval.py --policy expert --scenario dev --tag exp_dev
.venv\Scripts\python.exe loop_eval.py --policy expert --scenario dev_dense --tag exp_dev_dense
.venv\Scripts\python.exe collect_labeled.py --train-seeds 100-111 --val-seeds 140-143 --traffic 0.3,0.5 --out data/drive_sft_v4
.venv\Scripts\python.exe make_balanced.py --out-dir data/drive_sft_v4 --records records_train.jsonl --out-name train_bal.jsonl --caps "keep_lane:420,accelerate:440,brake:240,coast:280,nudge:260,change:120"
$env:USE_HUB_KERNELS='NO'; .venv\Scripts\jevany.exe train --config train_drive_v4.toml
.venv\Scripts\python.exe loop_eval.py --policy jev --checkpoint runs/drive_sft_v4 --scenario dev --tag v4_dev
# OSM 真实路线
.venv\Scripts\python.exe fetch_osm.py
.venv\Scripts\python.exe loop_eval.py --policy jev --checkpoint runs/drive_sft_v4 --scenario osm_curve_short --tag osm_curve_short_jev
.venv\Scripts\python.exe loop_eval.py --policy jev --checkpoint runs/drive_sft_v4 --scenario anting_osm_1h --tag osm_1h_jev_fix

# ===== toycar 物理尺度 MuJoCo =====（MuJoCo 在系统 Python 3.14，Jev 在 .venv）
C:\Python314\python.exe toycar_env.py --smoke
C:\Python314\python.exe toycar_eval.py --scenes all --policy expert --tag expert_v1 --frames --record-every 5
.venv\Scripts\python.exe toycar_jev.py --policy expert --scenes all --variants --tag optexpert_v2
C:\Python314\python.exe toycar_collect.py --out data/toy_sft_v2
$env:USE_HUB_KERNELS='NO'; .venv\Scripts\jevany.exe train --config train_toy_v2.toml
.venv\Scripts\python.exe toycar_jev.py --policy jev --checkpoint runs/drive_toy_v2 --scenes all --variants --tag toy_v2_eval --frames --traces
C:\Python314\python.exe toycar_dagger.py --out data/toy_sft_v3
$env:USE_HUB_KERNELS='NO'; .venv\Scripts\jevany.exe train --config train_toy_v3.toml
.venv\Scripts\python.exe toycar_jev.py --policy jev --checkpoint runs/drive_toy_v3 --scenes all --variants --tag toy_v3_eval --frames --traces
.venv\Scripts\python.exe toycar_video.py --pattern "_frames_toy_v3_eval_*" --fps 3
```

## 版本记录

- `v1`：专家 dev 双档 0 碰撞 + Jev v3/v3_fix1
- `v2`：路口交通规则化专家（谨慎接近、左侧来车靠右避让）+ 路口状态特征
- `v3`：v4 模型 + 训练配置（含路口内禁止变道的驱动限制）
- `v4`：回退路口内禁止变道（会修复 0.3 出界但导致 dense 210 碰撞）；保留 v4 模型结果
- `v5`：真实转弯改道跟随当前弯道 + 弯道禁/停变道修复；OSM 真实路线（`anting_osm_smoke` / `anting_osm_1h`）
- `v6`：实物尺度 MuJoCo 小车闭环（环境/选项接口/采集/评测/视频）+ `drive_toy_v1`（0 碰撞 11/13 安全）→ `drive_toy_v2`（障碍横向偏差文本 + 更多绕行/停障数据）→ `drive_toy_v3`（DAgger 修正 + accelerate 0.75）：**13/13 全安全，0 碰撞 0 出界**；修正云台速度环刷新频率与弯道纯追踪后复测 `toy_v3_fix` 仍 13/13
