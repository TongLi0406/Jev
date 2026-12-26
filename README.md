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
    （Jev：637.4 m / 300 s / 0 碰撞 0 出界）。
  - **完整 1h 复测（`osm_1h_jev_fix`）通过**：Jev v4 安全行驶 4284.9 m / 3510 s（实际轨迹累计 7411.5 m，
    11700 决策，限速 2.15 m/s），**0 碰撞 0 出界**，`end_reason=arrive_dest`（结果 `results/loop/osm_1h_jev_fix.*`）。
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
    - **视觉/IMU 去特权（`toycar_percept.py`，不重训模型直接闭环）：Jev v3 纯传感器 13/13 全安全，0 碰撞 0 出界**；
      状态文本与选项执行器不再读取任何仿真真值（仅前置相机 + IMU，云台无反馈死推 3% 种子失配），
      选择动作与特权基线几乎一致；误差与局限见下节。
- **无车道可通行空间第一阶段（仿真闭环，见下节）**：
  - 不再假设“暗灰沥青 + 车道线 + 红色方块”，改为随机障碍物之间的自由空间 + 目标点导航：
    20 块随机场地中，真值占据规划 20/20 安全到达；**模拟深度相机投影 + 局部规划 19/20 安全到达**
    （仅 seed12 侧后方盲区擦碰 1 次）；纯 RGB 小网络 1/10（对比说明单目 RGB 几何不足，ToF/双目/深度应作为主传感器）。
  - 自动生成无车道 RGB->BEV 数据集 1523/236 帧，训练 1.18M 参数小 CNN 约 23 s（7900 XTX）；
    离线 F1 0.442 / IoU 0.284，空间扇区摘要 `space_summary` 已留好给 Jev 高层/导航接口；尚未重训 LoRA。
- **无车道可通行空间第二阶段：出发前「环视一圈」360° 深度记忆（仿真闭环）**：
  - 云台物理连续转满 360° 采 12 帧深度写入持久世界占据/自由地图（0.05 m），行驶中持续更新；
    全局 Dijkstra 导航势场 + 纯追踪跟随 + 记忆安全校验；倒车先转后视并保持后视，右转前停稳先看左 60° 再看右 60° 再回正。
  - 20 块随机场地：**深度记忆 20/20 安全到达，0 碰撞/出界，平均 36.7 s（含 2.0 s 环视与右转观察，30.2–45.3 s）**；
    修复第一阶段 seed12 侧后方擦碰；18/20 场地共触发 28 次右转左右观察；最小间隙 0.17 m；真值上界仍 20/20（平均 38.7 s）。
- **无车道可通行空间第三阶段：空间记忆接回高层决策（7 方向选项 + DAgger，仿真闭环）**：
  - Jev 每 0.3 s 从 7 个方向选项（`hard_left/left/slight_left/straight/slight_right/right/hard_right`）中选一个；
    状态 = 车速/目标方位 + 360° 记忆 8 扇区射线/最近障碍 + 7 个候选方向在记忆地图上的净空/导航势能/目标进展 + 记忆连通方向；
    低层把选项映射为车体前方 0.80 m 世界目标点纯追踪（选项对应舵角与专家分箱对齐，修复了此前目标点过偏导致护栏频繁接管），
    仍保留 360° 记忆短弧安全校验、右转看左右、倒车后视与终点视觉伺服归位。
  - **独特空间决策模型 MLP**（72→96→96→7，约 1.7 万参数，纯 NumPy 推理 <1 ms）：20 个训练场地专家特征 + 28 场地 DAgger
    2722 帧重标注后，验证集 550 帧 exact 0.745 / 相邻选项 0.998；20 块未见场地 **20/20 安全到达，平均 37.12 s（30.0–58.0），
    0 碰撞/出界，最小间隙 0.191 m，与专家决策一致率 77.6%，右转左右观察 25 次**；关闭低层护栏纯策略同样 **20/20 安全，平均 33.78 s**；
    分层专家 20/20（36.88 s，选项目标对齐后护栏修正 151→19 次）。
  - **Jev LoRA v1 实验**：28 场地 SFT 2862/783 帧（配平 1784），从 `drive_toy_v3` 暖启动训练到 120 步（共 223 步/epoch）验证
    acc 0.412；闭环探针 seed0 安全 34.2 s、seed12 超时（80 s），推理 238 ms/决策；瓶颈是 8 扇区粗摘要 + 28 布局对未见场地泛化不足。
  - **Jev LoRA v2（增强空间摘要，完整 2 轮训练）**：状态文本补充「记忆路径引导 + 7 个候选方向在记忆地图上的净空/导航势能/势能改善/目标缩短评估」
    （与前视 RGB 一起输入 4B VLM；与 MLP 共用 `spatial_summary`，72 维特征逐值不变），在 100–127/200–207 场地重采 2723/705 帧并配平 1818，
    从 v1 step-120 暖启动训练 2 轮 456 步（77.8 min）；训练期 160 帧验证 exact 从 0.381 升至 **0.950**（全量 705 帧 exact 0.894 / 相邻 0.963，
    排除专家自身超时的 seed207 后 628 帧 **0.922 / 0.997**）。20 块未见场地带低层护栏 **20/20 安全到达，平均 36.73 s，与专家逐决策一致率 93.5%**；
    关闭护栏纯策略同样 **20/20 安全，平均 33.17 s（一致率 95.0%，0 护栏修正）**，推理中位 368 ms/决策。轻量 MLP（<1 ms）仍作为纯 NumPy 部署方案保留，
    Jev v2 证明 4B VLM 可以直接从「360° 深度记忆 + 候选方向评估」文本中学会无车道选向与避障。
  - **实车 RGB-D 对齐（Orbbec Astra Mini S）+ 仿真/Jev/MLP v3**：实车拍板换 **Astra Mini S**（3D 结构光，USB 2.0，84.9×20.0×19.6 mm，0.4–2.0 m，深度/彩色 640×480@30，
    深度 FOV H58.4°×V45.5°，<2.4 W，DF13-5P）；FreeCAD 重做 `camera_bracket`（相机中心前移 +22.5 mm 至 (110,0,174.2)，下俯 0.10 rad，夹持式，校验干涉 0），
    导出 `camera_bracket.stl` + PrusaSlicer 切片 `gcode/camera_bracket.gcode`（PETG 40%、3 圈壁、含支撑、约 4h32m）；同步更新 `toycar/` 设计/BOM/机械文档。
    MuJoCo 空间仿真对齐实车传感器：**160×120（4:3）、fovy 45.5°、有效深度 0.40–2.00 m（<0.4 m 盲区）+1.5% 随机丢点、相机位置 (110,0,174.2)、质量估 60 g**。
    重采 SFT 2747/766 帧（配平 1793，最长状态 777 token）与 MLP 特征 1933/560 + DAgger 2770；新基准下分层专家 **19/20**（seed19 80 s 超时，平均 40.24 s），
    MLP v3b 验证 0.786/0.998、闭环带护栏 19/20（40.1 s，同样仅 seed19 超时）、no-guard **20/20（33.48 s，一致率 77.2%）**；Jev v3（暖启动 v2 step456 微调 45 步）
    全量验证 **0.940/0.999**（v2 zero-shot 0.944/0.999）、闭环 no-guard **20/20（34.02 s，一致率 92.2%，0 护栏修正）**、带护栏 **19/20（39.9 s，一致率 93.0%）**，
    唯一失败同为 seed19（与专家/MLP 一致，护栏反打/倒车陷入循环）；演示 `space_jev_v3_astra_demo_seed12.mp4`。
- **无车道可通行空间第四阶段：微缩安亭城市长路线（本次新增，见下节）**：
  - `toycar_space_city.py`：安亭真实路线前 2700 m（1:160 → 16.81 m 模型路线）+ 道路两侧真实 OSM 建筑（106 栋）微缩成 14.08×11.71 m 封闭街道，
    补建临街立面/转角塔楼/封口/补缝塔楼 78 栋（合计 184 栋）+ 临街随机小障碍 13 个；空间记忆地图按 `map_bounds` 动态扩到 288×241（0.05 m），
    建筑写入静态地图先验、小障碍不写入需 360° 深度实时观测；低层新增 city 专用急弯路径 0.45 m 前视回退（短场地不启用）。
  - **云台控制修复（v14.1，本次）**：`pan_cmd_toward` 由 `min_cmd=0.25` + 0.02 rad 死区（每 0.1 s 至少转 4.6°→回中必过冲反向、±2–3° 极限环）改为
    纯比例速度指令（`min_cmd=0`）+ 0.006 rad 死区；相邻视频帧水平抖动 `mean|dx|` 11.2 px→4.0 px、方向翻转率 97%→8%（no-guard 5.35 px / 16%）。
    相机变稳后深度地图更准，主路线窄口暴露护栏降级档贴边界选转向的倒车死锁，`_guard_steer` 0.15 m 降级档改为取安全转向区间中部；短场地专家复测仍 19/20（仅 seed19 80 s 超时，与 v13 基准一致）。
  - 主路线（anting_2700, seed 9001，无重训，v14.1 刷新）：**专家带护栏 1/1（135.5 s / 394 决策，护栏 66 决策/172 步）；MLP v3b 带护栏 1/1（142.9 s）/ no-guard 1/1（100.6 s）；
    Jev v3 step45 带护栏 1/1（131.1 s，一致率 91.1%，护栏 76 决策/196 步，最小净空 0.171 m）/ no-guard 1/1（96.3 s，一致率 84.8%，0 护栏修正，最小净空 0.121 m）**；
    专家关闭地图先验 120 s 超时（0/1，倒车 124 步，离目标 11.58 m）。
  - 留出障碍布局 B（seed 9002）：专家/Jev 带护栏仍卡在紧凑异侧双障碍的护栏窄口（0/1）；**no-guard MLP 109.4 s、Jev 103.6 s 均 1/1 到达**，
    说明高层选向可泛化、护栏对窄口仍偏保守。演示 `space_city_anting_2700_jev_guard.mp4` / `.png` 与 `..._jev_noguard.mp4` / `.png`（已按修复后云台重渲染）。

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
| `toycar_env.py` | 实物尺度 MuJoCo 小车环境（读 `toycar/sim/toycar_mujoco.xml` 并内存注入相机/道路/障碍）、6 选项接口、规则专家、IMU 噪声模型 |
| `toycar_percept.py` | 仅依赖 numpy 的相机 + IMU 去特权状态估计（BEV 车道线/同心圆拟合、障碍模板匹配、黄色虚线速度互相关、云台死推） |
| `toycar_eval.py` | 系统 Python 3.14 直接跑玩具车场景（连续专家） |
| `toycar_server.py` | 系统 Python 3.14 的 JSON-lines 仿真服务端（供 `.venv` 的 Jev 调用） |
| `toycar_jev.py` | `.venv` 侧 Jev/选项专家闭环评测（含 6 个留出变体 `--variants`） |
| `toycar_collect.py` | 选项专家数据采集（JevAny SFT 格式 + 配平 `train_bal.jsonl`） |
| `toycar_dagger.py` | 用 v2 闭环失败帧 + 专家修正标签构建 v3 DAgger 数据（`data/toy_sft_v3`） |
| `toycar_video.py` | 把保存的帧编码为 mp4（`.venv`，cv2） |
| `toycar_space_env.py` | 无车道随机空间场地（系统 Python/MuJoCo）：随机障碍体积/地面纹理块/终点/边界，**160×120 4:3 RGB-D（对齐实车 Astra Mini S：fovy 45.5°、有效深度 0.40–2.00 m、1.5% 丢点、相机中心 (110,0,174.2)、质量估 60 g）**，可达性 BFS；MG90S 云台物理转动、出发前 360° 全景深度扫描 `scan_panorama` |
| `toycar_space_planner.py` | 无车道空间 BEV 栅格（28×20，0.07 m）、真值/深度投影、候选弧局部规划、`space_summary` 空间扇区摘要（第一阶段） |
| `toycar_space_memory.py` | 第二阶段：360° 深度世界占据/自由地图（0.05 m 栅格，`set_map_bounds` 支持长路线动态扩图）、全局 Dijkstra 导航势场、纯追踪 + 记忆安全校验、带倒车候选弧的记忆规划 |
| `toycar_space_data.py` | 自动生成 RGB -> BEV 占据监督数据（默认 `data/space_v1`，本地） |
| `toycar_space_train.py` | `.venv`/PyTorch 训练小型 RGB->BEV CNN 并导出纯 NumPy 权重 `results/toycar_space/space_cnn.npz` |
| `toycar_space_eval.py` | 无车道闭环评测：oracle / depth（360° 记忆+主动视觉）/ depth_nomem（第一阶段基线）/ rgb |
| `toycar_space_choices.py` | 第三阶段 7 个高层方向选项、车体前方目标点与专家转向分箱阈值（系统 Python/.venv 共用） |
| `toycar_space_agent.py` | 第三阶段高/低层会话：环视记忆、选项纯追踪（city 长路线急弯沿记忆路径 0.45 m 前视回退）、静态地图先验、记忆短弧护栏、右转左右看、倒车后视、终点归位、72 维空间特征 + 增强状态文本（记忆路径引导/7 候选方向评估） |
| `toycar_space_city.py` | 第四阶段长路线微型城市场地生成：安亭真实路线/真实建筑微缩 + 临街立面/转角塔楼/封口/补缝塔楼 + 临街小障碍 + 泄漏检查/可达性 BFS + 俯视预览（系统 Python） |
| `toycar_space_collect.py` | 第三阶段专家数据采集：JevAny SFT 帧/文本、轻量决策模型特征、分层专家 20 场地评测 |
| `toycar_space_server.py` / `toycar_space_jev.py` | 系统 Python MuJoCo JSON-lines 服务端 / `.venv` 客户端（`jev|expert|mlp`、trace、DAgger 采集） |
| `toycar_space_policy_train.py` / `toycar_space_policy_dagger.py` | 轻量空间决策 MLP 训练导出 / 闭环 DAgger 重标注采集 |
| `toycar_space_video.py` | 第三/四阶段演示视频：前视帧 + 真实场地俯视轨迹 + 决策/护栏叠加（城市场地额外绘制建筑/小障碍/真实路线/比例尺信息，`.venv` cv2/PIL） |
| `collect_labeled.py` / `make_balanced.py` / `collect_dagger.py` | MetaDrive 数据采集/配平/DAgger |
| `eval_checkpoint.py` / `trace_seed.py` | 离线验证集评测 / 单种子诊断 |
| `train_drive_v*.toml` / `train_toy_v*.toml` / `train_space_v1.toml` / `train_space_v2.toml` / `train_space_v3_astra.toml` | JevAny 训练配置（MetaDrive、toycar、无车道空间高层 Jev 实验 v1/v2/v3-Astra） |
| `results/loop/` | MetaDrive 闭环结果（`*.summary.json` / `*.jsonl`） |
| `results/toycar/` | 玩具车闭环结果（summary/jsonl/帧/mp4） |
| `results/toycar_space/` | 无车道空间结果（阶段一/二/三/四 json、记忆地图、MLP 权重、Jev 验证/闭环与演示 mp4/海报、微缩安亭城市长路线结果与视频） |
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

### 视觉/IMU 去特权（sensor-only）

`toycar_percept.py`（仅依赖 numpy，系统 Python 与 `.venv` 共用）仅用前置相机 `frontcam`（640×360，fovy 48°，
`cam_pos=(0.100,0,0.173) m`、俯仰 0.0996 rad，环境通过 MuJoCo `cam_xpos/cam_xmat` 自动读取装车几何）
和 IMU（前向比力积分，σ=0.015 m/s²；yaw 陀螺含常值偏置 N(0,0.0008)+噪声 N(0,0.003) rad/s）替换全部仿真真值：
车道横向偏差/航向误差、障碍距离/横向偏差、车速、云台角。估计输出 dict 与 `toy_state_text` 兼容。

- **BEV 车道线**：地面采样 BEV（fwd 0.26–1.52 m，横向 ±0.90 m），分割暗灰路面 / 亮白边线 / 黄虚线；
  逐行只取离预测中心最近且**外侧邻接 cell 有效**（防 FOV 裁剪假边界）的 run，全宽行给中点+左右边界、
  单边行给可见边界，黄虚线连通块质心为直接中心点。
- **模型选择**：f≤1.0 中心点稳健直线拟合（rms<0.006 且 |p1|<0.5）→ `line`；否则二次拟合初值 +
  同心圆 Gauss-Newton（左右边界圆半径 R∓0.28，黄虚线中心点半径 R 且不参与 trimming，仅取 near_cap≤0.95 m）→ `circle`，
  失败回退 `quad`。进弧/出弧 transition 只更新 look-ahead `cL`，近场位姿靠 IMU 惯性预测并冻结 κ；
  视觉拟合与惯性预测几何不一致（|Δhead|>0.07 rad 或 |Δlat|>0.18 m）时拒收并惯性死推；
  reinit 仅允许在 `line / rms<0.005 / 陀螺静止 / 云台不转` 时发生。
- **障碍**：红/橙掩码 bbox 与 0.1 m 立方体 3D 投影 bbox 做 IoU 模板匹配
  （f 0.22–3.25 m、lat ±0.85 m、自车航向差 θ ±0.30 rad 粗网格 → 局部细网格），`gap = fwd_center − 0.125 − 0.05`；
  最近一次检测后 1.2 s 内消失则按估计车速死推。
- **车速**：IMU 前向积分得到 `v_pred`，与沿拟合中心线的黄色虚线剖面做 1D 互相关（±10 样本、抛物线亚像素），
  相关≥0.65 且 `|v_vis−v_pred|≤0.06 m/s` 才以 30% 权重融合；云台转动或车道无效时只用 IMU 死推。
- **云台**：MG90S 360° 无位置反馈，`pan += pan_cmd·3.2·0.97·dt`（故意注入 3% 速度失配）；
  扫描时禁用视觉 reinit，整个 `pan_scan` 靠 IMU 惯性保持直行。
- **执行器与状态**：`ToyOptionDriver(env, percept=...)` 的纯追踪目标 `cL` 与油门/刹车判据全部改用估计值；
  server 每 0.1 s 渲染一帧并 `percept.update`，返回 `est`，策略输入文本也由估计状态生成。

| 策略（sensor-only） | 场景 | 结果 |
|---|---|---|
| 选项专家 + 传感器执行器（`tag=per_exp_v3`） | 7 标准 + 6 留出 | **13/13 安全**，0 碰撞 0 出界（257.5 s）；`obstacle_stop` gap 0.472 m，`obstacle_pass` min gap 0.182 m，弯道 max |lat| 0.063–0.071 m |
| **Jev v3 + 传感器状态/执行器（`tag=jev_v3_perc5`，不重训）** | 7 标准 + 6 留出 | **13/13 安全**，0 碰撞 0 出界（648.2 s）；停障 gap 0.491–0.501 m，绕障 min gap 0.172–0.184 m，弯道 max |lat| 0.182–0.198 m（留出弯 0.132–0.135 m），`pan_scan` max |lat| 0.014 m；相对于上一版鲁棒化修改，动作选择更敏感导致弯道横偏变大但仍在安全界内 |
| Jev v3 特权基线（`tag=jev_v3_priv`） | 7 标准 + 6 留出 | 13/13 安全；stationary / turn / pan 行为与 sensor-only 对照 |

最终纯传感器逐场景估计误差（`jev_v3_perc5`，均值/最大；横向 m、航向 °、车速 m/s、障碍 gap m、云台 rad）：

| 场景 | 横向偏差 | 航向误差 | 车速误差 | 障碍 gap / 横向偏差 | 云台角误差 |
|---|---|---|---|---|---|
| `straight` | 0.000 / 0.001 | 0.008 / 0.040° | 0.003 / 0.010 | —；— | 0.000 / 0.000 |
| `straight_offset` | 0.002 / 0.036 | 0.579 / 3.822° | 0.004 / 0.010 | —；— | 0.012 / 0.013 |
| `obstacle_stop` | 0.001 / 0.004 | 0.041 / 0.647° | 0.005 / 0.051 | 0.033 / 0.085；0.002 / 0.007 | 0.000 / 0.000 |
| `obstacle_pass` | 0.002 / 0.029 | 0.366 / 2.355° | 0.004 / 0.021 | 0.056 / 0.220；0.014 / 0.092 | 0.006 / 0.010 |
| `turn90_left` | 0.126 / 0.337 | 7.198 / 28.854° | 0.035 / 0.100 | —；— | 0.005 / 0.018 |
| `turn90_right` | 0.017 / 0.099 | 2.284 / 12.135° | 0.020 / 0.086 | —；— | 0.005 / 0.012 |
| `pan_scan` | 0.004 / 0.014 | 0.161 / 0.332° | 0.149 / 0.201 | —；— | 0.298 / 0.595 |

> 注：`turn90_left` 的估计误差变大来自长盲区虚拟车道 hold 期间**上报位姿被冻结**（控制使用虚拟相对车道仍安全），
> 但这也说明该 hold 不是长期重捕方案，详见下方域随机化章节的残留失败分析。

产物：`results/toycar/jev_v3_perc5.*`（13 场景 json/jsonl + `_frames_jev_v3_perc5_*` + 13 个 mp4）、
`results/toycar/per_exp_v3.*`、特权基线 `results/toycar/jev_v3_priv.*`。

**局限（诚实声明）**：弯道进出弧过渡段航向误差瞬时可达 10–18°、横向最差约 0.15 m（仍在 0.30 m 出界阈值内）；
障碍假设单个 0.1 m 立方体、遮挡/多障碍未建模，最近接时（gap≲0.15 m）靠 1.2 s 死推；
速度只估计均值（真值 5 Hz 振荡）；IMU 噪声为简化高斯模型（无随机游走/偏置漂移/坡度滑移）；
云台开环死推在 3% 增益失配下末尾累计 0.68 rad，直道扫描靠门控拒绝视觉仍安全，但**弯道中扫描会失效**；
渲染仍为程序化合成场景（DR 已加入光照/颜色/相机安装/后处理/IMU/延迟扰动，但仍无真实照片纹理与镜头畸变）；
DR 下 Jev 仍有一个 mild 弯道失败（见下节），需要 DAgger/微调或执行器安全护栏进一步解决。

### 感知/控制域随机化压力测试（DR）

`toycar_domain.py`（仅 numpy，`sample_domain(level, seed)`，等级 `none/mild/hard`）生成一组固定随机种子的扰动，
通过 `toycar_env.py` / `toycar_server.py` 注入渲染、传感器与执行链路，`toycar_jev.py` 新增
`--domain {none,mild,hard} --dr-seed N`：

| 扰动项 | mild | hard |
|---|---|---|
| 视觉渲染 | 太阳方向/强度/色温、环境光、fill、skybox、地面 checker（草地/黄土/地砖/混凝土）、道路/边线/虚线颜色、阴影（hard 45% 关闭） | 同左，范围更大 |
| 相机 | 安装位姿 `yaw/pitch/roll/位置/fovy`（±0.45×） | 同左（1×） |
| 残余标定误差 | 感知相机 `dpitch/dyaw/dpos/fovy`（0.5×） | 同左（1×） |
| 图像后处理 | 曝光/gamma/颜色增益、像素噪声 σ 2–4、运动模糊（上一帧 0.15–0.30）、轻度高斯模糊、暗角 | 噪声 σ 3–10、更强模糊/暗角 |
| IMU | 启动 200 样本静止标定；bias N(0,.015)/N(0,.0012)、scale ±1%、noise、随机游走（accel 5e-4 / gyro 3e-5） | bias N(0,.030)/N(0,.0025)、scale ±3%、noise 更大、随机游走（accel 2e-3 / gyro 1.5e-4） |
| 执行 | 舵机/油门命令延迟 U(0,40 ms)、云台增益 U(0.94,1.02) | 延迟 U(20,80 ms)、云台增益 U(0.90,1.04) |

DR 暴露并已修复的鲁棒性问题（均在 `toycar_percept.py` 等）：
1. **绝对颜色阈值脆弱**：改为以近场路面中位 RGB 为参考的相对亮度/chromaticity 掩码；黄虚线改为连通块 + 尺寸/道路嵌入/预测距离过滤，避免黄土/阴影/地面伪黄色；单边界圆弧用双符号 + 道路 support 消歧。
2. **视觉速度门限 0.06 m/s 不可恢复**：IMU 偏置使估计漂移后永久拒收，放宽为 0.45 m/s 且误差大时 60% 融合，弯道速度可恢复。
3. **停车低速噪声**：估计车速 <0.035 m/s 死区归零，避免已停车后 Jev 仍选 accelerate（修复 hard `obstacle_stop` 碰撞，gap 0.004 → 0.470 m）。
4. **长盲区/云台扫描位姿漂移**：盲区 >1.2 s（或云台转动立即）启用虚拟车道 hold + 速度向 hold 值缓慢泄漏（τ=6 s）；云台开环转动期间强制禁用视觉绝对位姿，修复 hard `pan_scan` 由 out_of_road (lat 0.295) → maxlat 0.043 m。
5. **IMU 启动标定**：reset 采样静止 bias，避免固定偏置在 30 s 盲区积分成虚假航向/横向漂移。

最终结果（`C:\Python314`/`.venv`，严格单进程顺序评测）：

| 策略 | 域/种子 | 场景 | 结果 |
|---|---|---|---|
| 专家 + 传感器执行器 | none (`per_exp_v3`) | 13 | **13/13 安全**（257.5 s） |
| 专家 + 传感器执行器 | mild s1 (`dr_exp_mild_s1_fix`) | 13 | **13/13 安全**（335.2 s）；弯道 max |lat| 0.064–0.071 m |
| 专家 + 传感器执行器 | hard s1 (`dr_exp_hard_s1_fix`) | 13 | **13/13 安全**（328.2 s）；停障 gap 0.418–0.448 m，绕障 min gap 0.173–0.185 m，弯道 max |lat| 0.064–0.070 m |
| **Jev v3 + 传感器执行器** | none (`jev_v3_perc5`) | 13 | **13/13 安全**（648.2 s） |
| **Jev v3 + 传感器执行器** | mild s1 (`dr_jev_mild_s1`) | 7 标准 | **6/7 安全**；`straight/offset/stop/pass/turn_right/pan_scan` 全部安全（停障 gap 0.471 m、绕障 gap 0.177 m、右弯 maxlat 0.180 m、`pan_scan` 0.018 m）；**失败：`turn90_left` out_of_road（t=25.5 s，max |lat| 0.266 m）** |
| **Jev v3 + 传感器执行器** | hard s1 (`dr_jev_hard_s1`) | 7 标准 | **7/7 安全**（428.8 s）；停障 gap 0.470 m、绕障 gap 0.184 m、左/右弯 maxlat 0.194/0.153 m、`pan_scan` maxlat 0.043 m |

DR hard Jev 逐场景估计误差（均值/最大；横向 m、航向 °、车速 m/s、障碍 gap m、云台 rad）：

| 场景 | 横向偏差 | 航向误差 | 车速误差 | 障碍 gap / 横向偏差 | 云台角误差 |
|---|---|---|---|---|---|
| `straight` | 0.007 / 0.010 | 0.843 / 1.146° | 0.006 / 0.041 | —；— | 0.000 / 0.001 |
| `straight_offset` | 0.003 / 0.009 | 0.147 / 0.607° | 0.005 / 0.031 | —；— | 0.011 / 0.013 |
| `obstacle_stop` | 0.006 / 0.011 | 0.818 / 1.238° | 0.008 / 0.041 | 0.030 / 0.085；0.018 / 0.033 | 0.000 / 0.000 |
| `obstacle_pass` | 0.008 / 0.035 | 0.838 / 2.939° | 0.006 / 0.041 | 0.043 / 0.205；0.035 / 0.208 | 0.003 / 0.007 |
| `turn90_left` | 0.028 / 0.137 | 3.115 / 13.848° | 0.027 / 0.106 | —；— | 0.006 / 0.017 |
| `turn90_right` | 0.011 / 0.058 | 2.164 / 10.428° | 0.010 / 0.047 | —；— | 0.006 / 0.011 |
| `pan_scan` | 0.025 / 0.050 | 0.378 / 0.854° | 0.167 / 0.201 | —；— | 0.279 / 0.606 |

修复前后掉点对比（关键证据）：
- **pre-fix mild**：7 标准虽全安全，但 `pan_scan` 最大横偏 0.227 m、速度误差均值/最大 0.194/0.295 m/s，动作偏离基线（`nudge_right` 69、`accelerate` 19、`keep_lane` 10）；修复后 maxlat 0.018 m、选择 `accelerate` 79/`keep_lane` 4。
- **pre-fix hard**：`obstacle_stop` 停车后速度估计残差 0.03 m/s 使 Jev 误选 `accelerate/nudge` 碰撞（gap 0.004）；死区修复后稳定停住 gap 0.470 m。`pan_scan` 因 IMU 未标定 + 盲区航向积分 out_of_road（maxlat 0.295）；标定 + hold + panning 抑制后 0.043 m。弯道速度估计曾因视觉速度门限永久拒收产生 0.125–0.277 m/s 误差，融合门限放宽后恢复。
- **残留失败（mild `turn90_left`）**：`dr_jev_mild_s1` 的 mild 相机/后处理噪声让弧线入口视觉被拒收超过 1.2 s，触发虚拟车道 hold 后上报位姿冻结（横向/航向误差均值 0.095 m / 20.6°，最大 0.335 m / 64.5°）；Jev 在左弯持续选 `nudge_left`（偏置 -0.11 m）叠加估计偏差不断向弯内切，最终在 t=25.5 s 越过道路边界（maxlat 0.266 m）。hard 种子下同场景反而通过（maxlat 0.194 m），说明该失败是策略对状态文本的敏感性 + 长盲区 hold 不可重捕共同导致，而非单纯传感器误差；后续需要 DAgger/微调（或执行器层在 |lat| 较大时屏蔽持续内切偏置 + 视觉重捕门控）来解决。

产物：`results/toycar/dr_jev_hard_s1.*`、`results/toycar/dr_jev_mild_s1.*`（7 标准）、
`results/toycar/dr_exp_{mild,hard}_s1_fix.*`（13 场景）、对应 `_frames_*` 与 `dr_jev_{mild,hard}_s1_*.mp4`。
复现命令见文末。局限：DR 为程序化随机化且每档仅测种子 1；未覆盖真实照片纹理/镜头畸变/舵机死区/轮胎打滑；
hold 冻结上报位姿会让长弯道估计指标变差，后续可改为“虚拟相对控制 + 绝对位姿重捕”双状态。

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

- 去特权闭环（`toycar_percept.py`）已用相机 + IMU 估计替换仿真真值，并加入程序化视觉/相机/IMU/延迟域随机化（见 DR 章节），
  但仍是 **MuJoCo 合成场景内的感知**：未含真实照片纹理、镜头畸变/卷帘快门与实际装配标定误差；IMU 为高斯噪声/随机游走模拟
  （真实 MEMS 还需温漂/比例因子标定）；云台无反馈开环死推在弯道扫描时会失效（`pan_scan` 仅直道）；无车道空间第一/二阶段仍为
  平地随机静态障碍、模拟深度和简化局部规划（无真实坡度/松软地面/轮胎滑移/动态障碍），实车端到端上车还需按 `toycar/` 文档做舵机/电机/相机/深度
  标定、限流软启动与实际装配对零。
- 物理模型为刚性轮/无悬架/无皮带弹性/无齿轮间隙，电机/舵机参数来自 `toycar/sim/report.md` 的假设；适合做控制/决策趋势验证，
  实车仍需按 `toycar/` 文档做限流、软启动、装配对零与实测标定。

### 无车道可通行空间第一阶段（仿真闭环）

目标不是继续拟合“标准柏油路 + 车道线”，而是把驾驶拆成三个明确问题：**什么是空间 / 障碍物 / 路（障碍物之间的可通行自由空间）**，再叠加**导航目标**与**局部规划控制**。本阶段先在没有车道的仿真里验证前两件事。

实现（不改用户 `toycar/sim/toycar_mujoco.xml`；全部在内存中构建新场景）：

- `toycar_space_env.py`：每个随机场地有 6–9 个随机形状/颜色/朝向的三维障碍物（方箱/圆柱，边长约 0.11–0.44 m、高 0.12–0.38 m）+ 4 面低墙、4–7 块非碰撞地面纹理（草地/泥土/地砖/混凝土色块）、随机光照与地面基色、绿色终点圆盘；所有地面都默认可通行，没有车道线和固定路面语义。随机起点/终点通过 0.09 m 栅格 BFS + 0.16 m 车体余量验证可达（不可达自动换种子）。默认 160×96 前置 RGB + 深度相机。
- `toycar_space_planner.py`：车体 BEV 栅格 28×20（单元 0.07 m，覆盖前向 0–1.96 m、横向 ±0.70 m）。真值 `gt_bev` 用障碍几何 3×3 子采样标注；`depth_to_bev` 把 MuJoCo 深度按相机外参反投影为占据/可见自由/未知（可加深度噪声 σ=4 mm；地面可见从 0.40 m 开始，更近处只信任高障碍检测）。局部规划器评估 11 条固定曲率候选弧（最长 1.40 m），障碍按 2.7 单元（约 0.19 m）膨胀，严格轮同时约束未知区域，全堵时松弛未知区域；目标前弧段才评估碰撞避免被目标后的墙误杀；近目标切换为反馈归位（侧后方倒车）；完全无解时带转向倒车脱困。`space_summary` 输出 6 个距离扇区的阻塞比例/中心阻塞，作为下一步 Jev/导航输入。
- `toycar_space_data.py` / `toycar_space_train.py`：24 块训练场地 + 6 块验证场地自动生成 1523/236 帧 RGB→BEV 监督（含约 55% 正样本配比）；训练一个 4 层 stride-2 Conv + 2 层 FC 的小 CNN（约 1.18M 参数），导出纯 NumPy 权重 `results/toycar_space/space_cnn.npz` 供系统 Python 闭环推理。

闭环评测（`toycar_space_eval.py`，20 块随机场地 seeds 0–19，单场景最长 65 s，同一局部规划器/控制器）：

| 感知来源 | 到达目标 | 碰撞/出界 | 到达平均耗时 | 说明 |
|---|---|---|---|---|
| 真值 BEV（oracle 上界） | **20/20** | 0 | 38.7 s | 验证规划/控制/物理闭环无车道也可行 |
| **模拟深度相机投影（推荐）** | **19/20** | 1 碰撞 | 38.1 s（29.9–57.6 s） | 唯一失败 seed12：侧后方盲区擦碰；深度噪声 σ=4 mm |
| 纯 RGB 小 CNN（1/10 场地） | 1/10 | 9 碰撞 | 35.8 s | 验证集 acc 0.889 / P 0.391 / R 0.510 / F1 0.442 / IoU 0.284 / frame_hit 0.952；单目 RGB 小模型几何不足以安全闭环 |

离线训练（7900 XTX，22.7 s）：1523 训练 / 236 验证帧，验证集最优阈值 0.55 时 F1 0.442、IoU 0.284；`space_cnn_metrics.json` 记录全部指标。

结论与下一步：

1. **“路 = 障碍之间的自由空间”在仿真闭环里成立**：不做车道线/颜色规则，仅用三维障碍占据 + 目标点，规划器就能在 20 个未见场地中 19/20 到达；剩余失败是侧后方无记忆的擦碰，不是“不认识路”。
2. **传感器选型得到量化依据**：单目 RGB 小 CNN 只有 1/10 安全，而深度投影 19/20；实车采用 ToF/双目/深度作为主几何传感器是正确的，RGB 更适合做语义/地形偏好/高层决策。
3. **Jev LoRA 暂未重训**：本阶段先验证几何与局部导航闭环；下一步把 `space_summary`（扇区阻塞、最近障碍距离/方位、目标方位、地形类别）和导航目标作为状态文本，让 Jev 做高层“往左绕/往右绕/减速/停车/探索”选择，并在仿真里做 DAgger；这比直接让 4B 模型端到端回归像素到转向更可靠。
4. **近期工程清单**：加入局部障碍记忆/滚动世界地图（消掉 seed12 类侧擦碰）、把倒车纳入规划候选、用更大/带深度的几何网络或稀疏深度融合提升 RGB 分支、加全局 A*/路点导航与多地形（坡面/松软地面）代价；之后再做实车相机/深度标定与仿真到实车。

产物：`results/toycar_space/space_eval_v1.json`、`space_eval_rgb_v1.json`、`space_cnn_metrics.json`、`space_cnn.npz`、`space_demo_seed0.png`；数据 `data/space_v1/`（本地，不提交）。

### 无车道可通行空间第二阶段：出发前「环视一圈」360° 深度记忆（仿真闭环）

核心思路（对应“出发前先环视一圈，把深度特征记下来；倒车时相机转到后面；右转先看左再看右”）：

- **出发前环视一圈（`scan_panorama`）**：车停稳，MG90S 云台用真实速度环连续匀速转满 360°（约 2.0 s），每 30° 采一帧 160×96 深度（12 视角）；每帧用 MuJoCo 实际相机外参反投影到**世界坐标**（`toycar_space_memory.py`，深度噪声 σ=4 mm），累加为 0.05 m 栅格（122×76，覆盖场地 -0.55..5.55 m × -1.95..1.95 m）的持久占据/自由地图。障碍点（高度 >0.045 m）写入后永久保留，地面可见点写为已知自由；行驶中每一步当前视角深度继续写入同一张地图（最终 20 场地平均 336 帧视角），**障碍物不会离开视野就被忘记**。云台物理上转满一圈后视角归一化回车头方向。
- **记忆地图上的全局导航 + 局部安全**：`build_nav_field` 在记忆世界上从终点做 Dijkstra 导航势场——障碍/墙按 0.19 m 膨胀后不可通行，已观测自由空间权重 1，未知单元权重 3（可探索但不优先），靠近障碍额外加权使路径走通道中间；`follow_nav` 沿势场提起路径，用 0.45 m 前视纯追踪（增益 2.0）输出连续转向，并在执行前用记忆地图检查 0.50 m 前瞻弧（车体中心安全半径 0.18 m，应急 0.15 m；被挡时在最接近期望转角的候选里重选，0.90 m 弧受挡则降速）。全局势场每 8 个控制步随新记忆重建。
- **倒车看后视**：当回退/脱困/近目标归位需要倒车（或原始弧规划 `plan_memory` 选择倒车弧）时，先在原地把车停稳、云台转 π 到车后并采后视深度写入记忆，再让相机保持朝后（速度环持续对准 π）慢速倒车；脱困倒车承诺连续 5 拍，避免前/后往复抖动。实测云台后视光轴与车头方向点积 -0.995（正后方），倒车 0.8 s 位移 -0.10 m 且相机稳定朝后。注：最终 20 个评测场地的全局路径都无需倒车（`reverse_steps=0`），倒车分支主要作为窄缝/死路脱困与归位保底，已单独验证可工作。
- **右转先看左再看右**：前进/跟随规划连续 2 拍请求明显右转（转向 < -0.32）、距终点 >0.75 m、距离上一次观察 >3.5 s 且已出发 >3 s 时，原地停稳，相机依次转左 60°（+1.05 rad）→ 右 60°（-1.05 rad）→ 回正 0，每个视角深度都写入记忆，再重新规划通过。20 个场地中 18 个触发、共 28 次（每场 0–3 次，平均 1.4 次），右侧与侧后方近距离障碍因此进入同一张记忆地图。
- **记忆弧规划兜底（`plan_memory`）**：纯追踪/短弧被挡或需要倒车时，在世界地图上评估 17 个前进弧（1.40 m）与倒车弧（0.85 m），障碍按 0.18/0.15 m 两轮膨胀，前进优先（只有前进无解才倒车），用导航势场终点代价 + 安全间隙/转角平滑选弧。第一阶段的前视 BEV 局部规划器（`toycar_space_planner.plan_local`）保留为 `depth_nomem` 对比基线；`oracle` 仍用真值 BEV 上界。

闭环评测（`toycar_space_eval.py`，20 块随机场地 seeds 0–19，单场景最长 75 s，深度噪声 σ=4 mm，同一 `SpaceEnv` 车辆物理/限流/软启动）：

| 感知/规划方法 | 安全到达 | 碰撞/出界 | 到达平均耗时 | 说明 |
|---|---|---|---|---|
| 真值 BEV（oracle 上界） | **20/20** | 0 | 38.7 s（29.8–48.5） | 与第一阶段一致，验证物理/控制闭环 |
| 第一阶段：前视深度 + BEV 局部弧（v1） | 19/20 | 1 碰撞 | 38.1 s（29.9–57.6） | 仅 seed12 侧后方盲区擦碰；max-time 65 s |
| **第二阶段：环视记忆 + 全局势场/纯追踪（v2）** | **20/20** | 0 | **36.7 s（30.2–45.3，含 2.0 s 环视）** | seed12 修复为 43.1 s 安全到达；最小间隙 0.17 m；右转观察 18 场地 28 次；倒车 0 次（分支单独验证） |
| 纯 RGB 小 CNN（v1，1/10 场地） | 1/10 | 9 碰撞 | 35.8 s | 单目 RGB 几何不足，未在第二阶段重训 |

结论：

1. **“先环视一圈记住深度”对安全闭环是决定性的**：第一阶段 seed12 的侧后方擦碰被持久世界记忆 + 全局导航势场彻底消除，20/20 全部安全；加入 2 s 环视与右转观察后平均耗时反而从 38.1 s 降到 36.7 s，因为全局 Dijkstra 势场 + 纯追踪避免了第一阶段局部贪心弧的绕路和卡死。
2. **“倒车看后视、右转看左右”已做成真实云台物理动作而非状态标志**：云台速度环、视角外参、深度更新都走同一套代码；右转观察在 18/20 场地实际触发并写入记忆；倒车后视分支完成专项验证，但本批 20 场地的全局路径未需要倒车。
3. **局限**：仍是合成静态场地与模拟深度（无动态障碍/坡面/松软地面/真实镜头与云台标定误差）；记忆是表面点占据而非实心体素重建；未知区域只按软代价探索；尚未把空间摘要接回 Jev LoRA，下一步可把 `space_summary` / 记忆连通方向 / 目标方位喂给高层策略做 DAgger，并在实车深度相机上复现环视与转头时序。

产物：`results/toycar_space/space_eval_v2.json`、`space_memory_demo.png`（seed12 环视记忆地图 + 全局路径 + 实际轨迹 + 2 次右转左/右观察标记）、`results/toycar_space/space_eval_v1.json`（第一阶段基线）；代码 `toycar_space_memory.py`、更新后的 `toycar_space_env.py` / `toycar_space_eval.py`。

### 无车道可通行空间第三阶段：空间记忆接回高层决策（7 方向选项 + DAgger，仿真闭环）

把第二阶段的空间记忆真正接回“学会做选择”的高层策略：不再直接输出连续舵角，而是每 0.3 s 从 7 个方向选项里选一个，低层负责安全执行。

- **高层选项与低层执行对齐（`toycar_space_choices.py` / `toycar_space_agent.py`）**：
  7 个选项为 `hard_left / left / slight_left / straight / slight_right / right / hard_right`，每个选项映射为车体前方 0.80 m 处的固定世界目标点
  （横向 0 / ±0.129 / ±0.274 / ±0.392 m，纯追踪初始等效舵角 0 / ±0.32 / ±0.66 / ±0.91，正好落在专家转向分箱
  `(0.82, 0.50, 0.145, -0.145, -0.50, -0.82)` 的 bin 中心）。此前目标点横向偏大（0.12/0.38/0.50 m）导致选项实际舵角
  越过自身 bin（如 `left` 打出约 0.89 的急左舵），是专家层次基线护栏频繁接管（20 场地 151 次）与策略在 seed12 反复转向撞障的原因；
  对齐后专家护栏修正降到 19 次，MLP 在 seed12 也稳定通过。
- **状态特征**：`SpaceSession.rich_features()` 输出 72 维结构化空间特征：车速/目标距离/目标方位 sin·cos（4）；360° 记忆 8 扇区
  射线可通行与最近障碍（16）；最近 3 个障碍距离/方位（6）；7 个候选方向各自在记忆地图上的路径最小净空、目标净空、目标导航势能、
  势能改善量、目标距离缩短量、路径平均势能（7×6=42）；以及全局导航势场路径前视点的**记忆连通方向** sin/cos 与剩余路径长度（4，非专家安全修正后的舵角）。
  前视 RGB 与记忆扇区文本同时保留给 JevAny SFT 分支。
- **独特空间决策模型（`toycar_space_policy_train.py`，纯 NumPy 推理）**：72→96→96→7 MLP（约 1.7 万参数，交叉熵 + 类别权重 +
  label smoothing + 余弦学习率），导出 `results/toycar_space/space_policy_mlp_v2b.npz`，推理 <1 ms/决策。
  训练数据来自 100–119 号 20 个训练场地的专家特征 1897 帧 + 100–127 号 28 个训练场地按策略闭环、用专家重标注的 DAgger 2722 帧
  （`toycar_space_policy_dagger.py`）；验证集 200–205 号独立 6 场地 550 帧 exact 0.745 / 相邻选项 0.998（混淆矩阵见 metrics）。
  DAgger 首轮仅用 68 维粗几何特征时策略闭环总超时，说明仅靠开环精确率不够；加入记忆连通方向并按策略自身轨迹做 DAgger 后闭环才稳定。
- **低层安全与主动视觉（沿用第二阶段，全部保留）**：选项执行前用 360° 记忆做 0.50 m 短弧安全校验（必要时换最近安全转向 / 记忆弧规划 /
  短倒车脱困）；连续 2 次右转选项先停稳看左 60° 再看右 60° 写记忆；倒车时云台转后视；距终点 <0.75 m 自动视觉伺服归位；
  初始出发前仍先物理转满 360° 采 12 视角建 0.05 m 世界占据/自由地图。终点/控制物理与事故限额与第二阶段相同（不改 `toycar/sim/toycar_mujoco.xml`）。

闭环评测（20 块未见随机场地 seeds 0–19，单场景最长 80 s，深度噪声 σ=4 mm，均从 `SpaceSession` 环视开始）：

| 高层策略 | 安全到达 | 碰撞/出界 | 平均耗时（范围） | 护栏修正 | 右转观察 | 说明 |
|---|---|---|---|---|---|---|
| 分层连续专家（`--eval-expert`，选项目标对齐后） | **20/20** | 0 | 36.88 s（30.2–53.3） | 19 | 21 | 教师上界，护栏修正从对齐前 151 降到 19 |
| **独特空间决策 MLP v2b（`--policy mlp`，带低层护栏）** | **20/20** | 0 | **37.12 s（30.0–58.0）** | 22 决策 / 58 步 | 25 | 最小间隙 0.191 m；与专家逐决策一致率 77.6%；倒车 0 步 |
| 独特空间决策 MLP v2b（`--no-guard`，纯策略） | **20/20** | 0 | **33.78 s（28.9–46.1）** | 0 | 24 | 最小间隙 0.191 m；说明避障/选向由策略本身学会，护栏只是额外保守层 |
| Jev LoRA v1 探针（`step-000120`，实验性） | 1/2 | 0 | 34.2 s（seed0）/ seed12 超时 80 s | 1 / 42 | 1 / 2 | 推理中位 238 ms；仅训练到 120/223 步，训练/验证见局限 |
| **Jev LoRA v2（`step-000456`，增强摘要，带低层护栏）** | **20/20** | 0 | **36.73 s（29.9–45.4）** | 21 决策 / 50 步 | 23 | 最小间隙 0.171 m；与专家逐决策一致率 **93.5%**；推理中位 368 ms；倒车 0 步 |
| Jev LoRA v2（`step-000456`，`--no-guard` 纯策略） | **20/20** | 0 | **33.17 s（28.9–39.2）** | 0 | 20 | 最小间隙 0.141 m；一致率 95.0%；说明选向/避障由策略本身学会，护栏只是额外保守层 |

- **演示产物**：`results/toycar_space/space_policy_mlp_v2b_demo_seed12.mp4` 与同名 `.png` 海报（seed12 高难场地：左侧前视 160×96 真实帧，
  右侧真实场地俯视图 + 闭环轨迹，绿点=与专家一致、橙点=不同；叠加决策序号/时间/目标距离/护栏/观察/倒车计数）；
  逐决策 trace 在 `space_policy_mlp_v2b_eval.json` 与 `space_policy_mlp_v2b_demo_seed12.json`（含 arena 几何、每步选择、专家标签、护栏/look/倒车增量）。
- **Jev LoRA v1 实验（未作为最终部署）**：`toycar_space_collect.py --collect` 在 100–127/200–207 号 36 场地采 2862/783 帧
  JevAny SFT（7 选项 choice，配平 1784，标签分布 `hard_left 125 / left 300 / slight_left 300 / straight 300 / slight_right 300 / right 300 / hard_right 159`），
  `train_space_v1.toml` 从 `drive_toy_v3` 暖启动 Qwen3.5-4B LoRA（lr 6e-5，checkpointing=1）训练；到 step 120 时验证 exact acc 0.369
  （step 60 最好 0.412，step 0 为 0.106，训练损失 2.56→1.6 后平台），闭环探针 `space_jev_v1_probe.json` seed0 到达 34.2 s、seed12 超时。原因：
  8 扇区粗摘要 + 仅 28 个训练布局对未见场地的精确分箱泛化不足（仅用 19 维扇区/目标特征的对照 MLP 验证上限约 0.36–0.43，说明瓶颈在观测摘要而非纯优化），
  且 Qwen3.5-4B 视觉训练在此机器上的 `causal_conv1d/flash-linear-attention` 回退路径约 1 s/帧、单 epoch 约 35 min。
  按原课题“训练 LoRA 或独特决策模型”允许的第二种路线，最终闭环部署采用 MLP + DAgger；Jev LoRA 数据/配置/检查点保留为后续在更丰富摘要上重训的实验基线。
- **诚实局限**：仍是 MuJoCo 随机静态平地障碍 + 模拟深度（无动态障碍/坡面/松软地面/真实深度相机与云台标定误差）；MLP 为 20+28 训练场地上的行为克隆，
  不是全局最优策略，换场地分布（首阶段前视 BEV 域外）或真实深度噪声更大时需重新采集/DAgger；专家标签本身是按转向分箱的离散蒸馏，相邻 bin 差异（exact 0.745 而相邻 0.998）
  对驾驶影响小但对指标严格；跨机器未重训、Jev 4B 未完整收敛；终点归位与低层安全校验仍是第二阶段规则控制，非端到端网络输出。

产物：`results/toycar_space/space_policy_mlp_v2b_eval.json`、`space_policy_mlp_v2b_noguard20.json`、`space_policy_mlp_v2b_metrics.json`、`space_policy_mlp_v2b.npz`、
`space_policy_mlp_v2b_demo_seed12.{mp4,png,json}`、`space_hier_expert_eval.json`、`space_jev_v1_probe.json`；代码
`toycar_space_choices.py`、`toycar_space_agent.py`、`toycar_space_collect.py`、`toycar_space_server.py`、`toycar_space_jev.py`、
`toycar_space_policy_train.py`、`toycar_space_policy_dagger.py`、`toycar_space_video.py`、`train_space_v1.toml`；
本地数据 `data/space_sft_v1`、`data/space_policy_v1_v2`（含 `dagger_r1.jsonl`），本地 Jev 实验检查点 `runs/space_jev_v1/checkpoints/step-000120`。

### 无车道可通行空间第三阶段（续）：Jev 4B LoRA v2——增强空间记忆摘要 + 完整 2 轮训练，闭环 20/20

- **增强状态文本（`SpaceSession.spatial_summary` + `format_state_text`）**：在原有任务/车速/目标方位/8 扇区 360° 深度记忆/近障碍之后，新增两段：
  1) **记忆路径引导**：360° 记忆地图上全局最短路径的前视方向（相对车头角度）与剩余路径长度，或提示当前记忆里没有可直接前进的路径；
  2) **7 个候选方向评估**：每个选项沿车头到 0.80 m 目标点采样 4 点，给出路径最小净空、目标净空、导航势能、
     势能改善（当前势能−目标点势能）、目标缩短（目标点比当前位置更接近目标的距离）。
  状态文本与 MLP 的 72 维特征共用同一 `spatial_summary` 计算结果，回归校验原 72 维特征逐值一致（四位小数舍入最大差 5e-5）；
  压缩后状态文本平均 760 token、最长 775（`max_state=1024`，余量 249）。
- **数据（`data/space_sft_v2_enriched`，本地）**：28 个训练场地 100–127 共 2723 帧、8 个验证场地 200–207 共 705 帧；
  按类别上限 300 配平 1818 帧（hard_left 155 / left 291 / slight_left 300 / straight 300 / slight_right 300 / right 281 / hard_right 191），每轮 228 步。
  验证集 seed207 在当前低层规则下连分层专家自身也 80 s 超时（77 决策、护栏修正 38、倒车 85 步），其恢复状态帧仍保留在验证集。
- **训练（`train_space_v2.toml`）**：从 `runs/space_jev_v1/checkpoints/step-000120` 暖启动，lr 5e-5，2 轮 456 步，77.8 min（约 1.26 s/帧；
  `causal_conv1d/flash-linear-attention` 仍走参考回退；checkpointing=1，峰值显存 10.3 GB、峰值 RSS 1.9 GB）。
- **验证曲线**（JevAny 训练期 `eval_records=160`，按优化步）：
  0 步 0.381 → 60 步 0.606 → 120 步 0.850 → 180 步 0.931 → 240 步 0.894 → 300 步 0.913 → 360 步 0.944 → 420 步 0.931 → **456 步 0.950**（NLL 0.135）。
  全量 705 帧（用 `jev_local` 按与 `toycar_space_jev.py` 相同请求格式逐帧推理，中位 341 ms）：**exact 0.894 / 相邻 0.963**；各类召回
  hard_left 1.00 / left 0.60 / slight_left 0.83 / straight 0.95 / slight_right 0.86 / right 0.99 / hard_right 1.00；
  排除专家自身超时的 seed207 后 628 帧 **exact 0.922 / 相邻 0.997**。主要错误是卡死恢复状态里 `left` 被判成 `hard_right`（21 帧）与 `slight_left↔straight` 边界（24 帧）。
- **闭环对比**（20 块未见场地，已并入上表）：Jev v2 带护栏 **20/20、36.73 s、一致率 93.5%**，护栏修正 21 决策 / 50 步（集中在 seed6 36 步、seed18 9 步、
  seed10 3 步、seed5 2 步）；`--no-guard` 纯策略 **20/20、33.17 s、一致率 95.0%、0 护栏修正、最小间隙 0.141 m、右转观察 20 次**。
  相比 MLP v2b（带护栏 37.12 s / 一致率 77.6%；no-guard 33.78 s），Jev v2 在保持 20/20 的同时与专家逐决策一致率更高、平均略快，但推理 368 ms（MLP <1 ms）。
- **结论与取舍**：增强摘要后 4B VLM LoRA 已能从文本中的 360° 记忆与候选方向评估学会无车道选向/避障（纯策略 20/20），v1 的 0.412 瓶颈主要是摘要信息不足而非优化或模型容量；
  MLP（1.7 万参数、<1 ms）仍是实车轻量实时部署首选，Jev v2 作为 VLM 高上限方案与云端/离线决策备份。
- **诚实局限**：仍为 MuJoCo 静态平地 + 模拟深度，未做实车与动态障碍；Jev v2 仅在 28 个训练布局、1 个随机种子训练 2 轮；全量验证含专家失败场地时 exact 0.894、
  相邻 0.963 低于 MLP 的 0.998（差异主要在卡死恢复帧）；闭环只在 20 个随机场地测试；终点归位与低层安全校验仍是第二阶段规则控制，非端到端网络输出。
- **演示产物**：`results/toycar_space/space_jev_v2_demo_seed12.mp4` 与 `.png` 海报、`space_jev_v2_demo.json`（带护栏，seed12：45.2 s / 120 决策 / 0 护栏修正 / 最小间隙 0.191 m）；
  `space_jev_v2_noguard_demo_seed12.mp4` 与 `.png`、`space_jev_v2_noguard_demo.json`（`--no-guard` 纯策略，seed12：39.2 s / 100 决策 / 最小间隙 0.212 m）。
  与 MLP 演示同场地 seed12，左侧为 160×96 真实前视帧，右侧为俯视地图轨迹（绿点=与专家一致，橙点=不同），可直接对比。
- **产物**：`results/toycar_space/space_jev_v2_eval.json`（带护栏 20 场地完整 trace）、`space_jev_v2_noguard20.json`、`space_jev_v2_val_step456.json`
  （全量 705 帧逐帧预测/混淆矩阵）、`space_jev_v2_train_metrics.json`（验证曲线与汇总）、上述演示视频/海报/单场地 JSON；代码 `train_space_v2.toml` 及更新后的
  `toycar_space_agent.py`、`toycar_space_collect.py`、`toycar_space_jev.py`；本地数据 `data/space_sft_v2_enriched`、本地检查点
  `runs/space_jev_v2/checkpoints/step-000456`（最终权重 `adapter_model.safetensors` 用 LFS 上传，`head.pt` 等随仓库保存；60–420 步检查点仅本地保留）。

### 实车 RGB-D 对齐（Orbbec Astra Mini S）+ 仿真 v3 + Jev/MLP 重训闭环

- **实车选型与文档/结构件（`../toycar/`）**：
  - 传感器：**Orbbec Astra Mini S**（3D 结构光，USB 2.0，84.9×20.0×19.6 mm，0.4–2.0 m，深度/彩色 640×480@30 fps，深度 FOV H58.4°×V45.5°、彩色 H63.1°×V49.4°，1 m 精度 ±3 mm 级，<2.4 W/峰值 <500 mA，DF13-5P 连接器），替换原单目 USB 相机装云台。
  - 文档：`toycar/autonomy/design.md` §2/§3/§10 更新感知表、RGB-D 选型说明与决策记录；`toycar/kicad/BOM.csv` 外购模块区新增 `EXT_CAM_RGBD`（Astra Mini S）与 `EXT_CAM_USB`（USB2.0 屏蔽双绞 4 芯线约 35 cm）；`toycar/kicad/design_notes.md` §1 电源预算改为 5V_PI（Pi 5 USB-A 典型 0.35 A / 峰值 0.5 A，经现有 6 线滑环 4 线；**载板无需改线，CSI 座仍 DNP**）；`toycar/freecad/print_notes.md` 更新支架尺寸、装配、走线与打印说明。
  - 新相机支架 `camera_bracket`（`toycar/freecad/build_parts.py` 重做）：相机舱 84.9×20.0×19.6 mm、相机中心 **(110.0, 0, 174.2)**（相对云台轴前移 22.5 mm）、固定下俯 **0.10 rad**；保留原底座四孔/侧塔/滑环顶桥接口与 O6 走线孔；新增倾斜托板（x 22.5..47.5、y ±45.5、z 7.1..10.1）、端夹壁、顶部压条、后角限位（中间留 DF13-5P 出线）、前低挡边与中央垫块，夹持相机机身（泡棉 + 可选扎带，无需打相机螺钉）。外廓 66.7×91.0×57.8 mm、体积 34.1 cm³；FreeCAD 校验：相机包络与支架干涉 **0**、绕云台轴 24×15° 扫掠对中心柱/滑环 Ø13.6 干涉 **0**；导出 `toycar/freecad/stl/camera_bracket.stl`。
  - 切片：PrusaSlicer 2.9.8（MK3S / 0.20mm QUALITY / Generic PETG，240 °C、热床 80 °C、3 圈壁、40% 填充、支撑）生成 `toycar/freecad/gcode/camera_bracket.gcode`（17.1 m 料、预计 4h32m；托板下方与顶部压条下方需支撑，打印后清屑）。**尚未实际打印/装车试样**。
- **MuJoCo 传感器对齐（`toycar_space_env.py` / `toycar_space_memory.py`）**：
  - 渲染分辨率 **160×120（4:3）**（原 160×96），`fovy=45.5°`（水平 FOV≈58.4°）；深度仅 **0.40–2.00 m** 有效（原 0.06–4.5 m；<0.4 m 盲区、>2 m 无效），`render_depth` 每帧约 1.5% 像素随机丢点（0），距离噪声沿用 `noise_sigma=0.004 m`；`depth_to_world` 仅接受 0.40–2.00 m 点。
  - 相机中心由 global (87.5,0,174.2) 前移到 **(110.0,0,174.2)**、下俯 0.10 rad；相机质量按估计 0.060 kg、相机支架 0.022 kg 写入；通过 `build_arena_xml` 在内存中替换，**未修改 `toycar/sim/toycar_mujoco.xml`**；旧车道阶段 `toycar_env.py` 保持旧 640×360 参数不变。
- **重采数据**：`data/space_sft_v3_astra`（训练 100–127 / 验证 200–207）：train 2747 / val 766 / 配平 1793（hard_left 166 / left 288 / slight_left 300 / straight 300 / slight_right 300 / right 246 / hard_right 193；225 步/epoch）；状态文本平均 761 token、最长 777（全部 <1024）；MLP 特征 `data/space_policy_v3_astra` 1933/560（20+6 场地全部安全）；DAgger 2770 帧（MLP v3 闭环采 100–127，26/28 安全）。新传感器下训练 28 场地与验证 8 场地专家均安全到达。
- **新传感器基准（20 未见场地 seeds 0–19）**：

| 策略 | 安全 | 平均时间 | 最小间隙 | 护栏修正 | 右转观察 | 与专家一致率 |
|---|---|---|---|---|---|---|
| 分层专家（带护栏） | 19/20 | 40.24 s | — | 55 步 | 25 | — |
| MLP v3b（带护栏） | 19/20 | 40.10 s | 0.171 m | 53 决策 / 110 步 | 24 | 75.6% |
| MLP v3b（no-guard） | **20/20** | 33.48 s | 0.141 m | 0 | 22 | 77.2% |
| **Jev v3 step45（带护栏）** | 19/20 | 39.90 s | 0.171 m | 37 决策 / 74 步 | 24 | **93.0%** |
| **Jev v3 step45（no-guard）** | **20/20** | **34.02 s** | 0.141 m | 0 | 26 | **92.2%** |

  - 唯一失败均为 **seed19**：专家/MLP v3b/Jev v3 带护栏都在 80 s 超时（78–81 决策、倒车 81–84 步、护栏修正 26–35 步），回到 0.4 m 盲区 + 窄通道下“护栏改向 ↔ 倒车脱困”循环；关闭护栏后 MLP/Jev 都能安全到达 seed19（36.3 s / 36.1 s），说明不是原始策略不会走。与 v2 理想深度下 20/20（专家 36.88 s）相比，新传感器更接近实车但基准本身变难；要恢复 20/20 需叠加实车已有的 TF-Luna 单点（>2 m）/近场补盲（或 VL53L5CX）。
- **Jev v3 训练与验证**：`train_space_v3_astra.toml` 从 v2 step-000456 暖启动，lr 4e-5；160×120 图像使单帧训练耗时约 2.1–2.3 s（checkpointing=1）。160 帧验证在 0/45/90 步为 0.9125 / 0.9188 / 0.9063（NLL 0.237 / 0.445 / 0.341），验证平台后在第 90 步提前停止（26.9 min，保留 step-000045 与 step-000090；原计划 2 轮 450 步未跑完）。全量 766 帧逐帧评测：v2 step456 zero-shot（未见过 Astra 对齐数据）**exact 0.9439 / 相邻 0.9987**；v3 step45 **0.9399 / 0.9987**（推理中位 349.8 ms）；v3 step90 **0.9347 / 0.9987**（340.2 ms）；结论是增强状态文本已把决策信息放在文本侧，图像 160×96→160×120 的视场/条纹变化对 zero-shot 影响很小，少量微调不提升全量精确率，闭环采用 step-000045。各类召回（step45）：hard_left 0.923 / left 1.0 / slight_left 0.857 / straight 0.979 / slight_right 0.885 / right 0.977 / hard_right 1.0。
- **演示产物**：`results/toycar_space/space_jev_v3_astra_demo_seed12.mp4` / `.png` / `space_jev_v3_astra_demo.json`（Astra 对齐、带护栏、seed12：53.0 s、146 决策、0 护栏修正、最小间隙 0.191 m；4:3 前视帧 + 俯视轨迹）。
- **产物**：`results/toycar_space/` 新增 `space_hier_expert_eval_astra.json`、`space_policy_mlp_v3.npz`、`space_policy_mlp_v3_metrics.json`、`space_policy_mlp_v3b.npz`、`space_policy_mlp_v3b_metrics.json`、`space_policy_mlp_v3b_eval.json`、`space_policy_mlp_v3b_noguard20.json`、`space_jev_v3_astra_val_step045.json`、`space_jev_v3_astra_val_step090.json`、`space_jev_v2_val_astra.json`、`space_jev_v3_astra_train_metrics.json`、`space_jev_v3_astra_eval.json`、`space_jev_v3_astra_noguard20.json`、`space_jev_v3_astra_demo.json` 及 mp4/png；代码 `train_space_v3_astra.toml`、`toycar_space_env.py`、`toycar_space_memory.py`、`toycar_space_collect.py`、`toycar_space_jev.py`、`toycar_space_video.py`、`../toycar/freecad/build_parts.py`、`stl/camera_bracket.stl`、`gcode/camera_bracket.gcode`、`print_notes.md`、`autonomy/design.md`、`kicad/BOM.csv`、`kicad/design_notes.md`。
- **诚实局限**：① 仿真深度仍是理想 z-buffer + 高斯 4 mm + 1.5% 随机丢点，未模拟结构光真实失效（强阳光/镜面/透明/黑色吸光、边缘飞点、距离相关噪声），也未模拟 TF-Luna 单点，故盲区/远距下专家与带护栏策略均 19/20；② 新相机/支架质量与质心为估算值，需到货称重；③ 3D 打印 G-code 已生成但未实际打印装车，Astra Mini S 未到货，Pi 5 ARM64 SDK/OpenNI2、USB2 640×480@30 取流与深度/彩色/云台外参标定均待实车验证；④ Jev v3 只微调 90/450 步（验证平台早停），闭环为单次 20 场地结果；⑤ 旧车道阶段仿真与模型仍为 640×360 理想相机，未迁移。

### 无车道可通行空间第四阶段：微缩安亭城市长路线（真实路线 + 真实建筑 + 街道障碍）

- **动机**：短场地（5.8×3.4 m）验证了 7 方向选项 + 360° 深度记忆 + 安全护栏；真实导航则是长距离、多转弯、街道被建筑夹住。把安亭真实路线与沿街建筑微缩成“微型城市”，
  在建筑与障碍之间的自由空间里从起点开到终点（不强制沿路中心线），检验 Jev/MLP 零样本的长路线行驶能力。
- **微缩方法（`toycar_space_city.py`）**：
  - **路线**：`data/osm/anting_route_loop.json`（18.7 km 环线、47 个转向）取前 **2700 m**（关键转向在 285.9 / 851.8 / 1051.6 / 1178.9 / 1353.9 / 1989 / 2006 m），
    equirectangular 投影 + 旋转 90° 横排 + **1:160** 缩放 → 模型路线 **16.81 m**。
  - **真实建筑**：`anting_buildings.json`（152 栋）+ `anting_buildings_sw.json`（302 栋，bbox 31.272–31.2935 / 121.146–121.165）合并去重；
    路线 ±1.8 m 带内的 106 栋 footprint 做最小面积外接矩形（OBB），统一缩放后沿远离路线方向退到临街立面之后（≥0.90 m）作背景/地标，高度按 `clip(3.0*实高/比例, 0.30, 0.70)`。
  - **临街补建**：安亭真实建筑在 1:160 下稀疏且不连续，沿路线两侧连续生成 0.36–0.55 m 开间、0.32–0.40 m 进深、2.5–6 cm 细缝的临街立面（63 段）+ 急弯外侧 6 座圆形转角塔楼 +
    起点/终点封口墙 4 段 + BFS 自动补缝塔楼 9 座（标准档半径 0.36–0.20 m；弯角放不下时松弛到 0.50–0.12 m，且保证圆塔边界离路线 ≥0.405 m）→ 共 **184 栋建筑**（106 真实 + 78 补建）。
    路线两端各延长 0.8 m 布立面，防止起终点后侧漏出。
  - **通道与封闭性**：路线走廊半宽 0.42 m（总宽 0.84 m，可过 90° 弯）；泄漏检查（规划净空 0.08 / 0.12 / 0.15 m）确认起点→终点可达 5329 / 4744 / 4330 格，
    且离路线 >1 m 的自由区域为 0 格（街道被建筑完全封闭；2.5–6 cm 细缝小于车宽 0.19 m 与导航 BFS，车辆无法通过）。
  - **街道小障碍**：13 个随机箱子/圆桶只放临街一侧（`lat=±(r+0.08..0.13)`），限制离弯道 ≥0.80 m、沿路线间距 ≥0.45 m，并按累计 0.19 m 规划净空 BFS 校验起点→终点仍可达（`reachable_bfs=True`）；
    这些小障碍**不写入地图先验**，必须靠 360° 深度相机观测更新记忆。
  - **场地规模**：14.08×11.71 m；`map_bounds=(-0.15, 14.25, -0.15, 11.9)` → 占据地图 **288×241=69,408 格**（0.05 m）；起点 (4.13, 2.50, 178°)，终点 (12.09, 8.62)。
    最终场地 JSON `data/osm/anting_city_anting_2700.json`（本地，`data/` 不上传；结果 JSON 内嵌 arena，可据此复现/查看）。
- **关键代码改动（向后兼容原 20 短场地）**：
  - **云台控制修复（v14.1）**：`toycar_space_env.pan_cmd_toward` 原为 `min_cmd=0.25`（0.8 rad/s，0.1 s 控制步至少转 4.6°）+ 0.02 rad 死区（±1.15°），
    回中时必然过冲反向，形成 ±2–3° 极限环（镜头持续左右晃）；改为纯比例速度指令（`min_cmd=0`）+ `deadband=0.006 rad`（约 0.34°），
    0.1–0.3 s 内收进死区并靠关节摩擦停住。实测相邻视频帧水平抖动（160×120 相位相关）由 `mean|dx| 11.2 px / 方向翻转 97%`（垂直 0.59 px）
    降到 `4.0 px / 8%`（no-guard `5.35 px / 16%`），镜头不再左右摇。
    相机稳定后深度地图更准，暴露出主路线一处窄口（小障碍距路中心约 9 cm，护栏降级档贴边界选转向会进入“下一步所有弧判死”的倒车死锁）；
    同步把 `_guard_steer` 的 0.15 m 降级档从“最贴近 s_ref”改为“安全转向区间中部”（正常 0.18 m 档仍取最贴近 s_ref），
    主路线恢复 1/1；短场地专家复测仍 19/20（仅 seed19 80 s 超时，与 v13 基准一致）。
  - `toycar_space_memory.set_map_bounds(x0, x1, y0, y1, res=None)` 原地更新模块级地图边界/栅格数与 `_OFFSET_CACHE`；`SpaceSession` 构造时按 `arena["map_bounds"]` 切换，
    `WorldMemory` 按当前 `nx/ny` 分配；`agent.py` 中射线/特征/导航清空/护栏采样全部改用 `self.map_x0/...`；短场地默认边界 `(-0.55, 5.55, -1.95, 1.95)` 不变。
  - **静态地图先验**：`arena["map_prior"]=True`（仅城市场地）→ `SpaceSession._seed_map_prior()` 把 `building/wall` 写入 `mem.occ`、其余写入 `mem.free`；`--no-map-prior` 可做消融。
  - **急弯低层回退（仅 `kind=="city"`）**：`_option_target()` 先算原 0.80 m 车头目标；若记忆导航路径 0.80 m 前视方位 >0.35 rad 或与选项方位差 >0.55 rad，进入弯道模式：
    取路径弧长 0.45 m 前视点 + 路径法向横向偏移 `left_t`（沿用选项横向偏移），避免固定目标点落进弯角建筑；短场地不启用该回退（原结果可复现）。
  - `toycar_space_env.build_arena_xml`：当 `bounds` 超出原小场地时动态平移/放大 `ground` 平面与 `grid_mat` 纹理重复；`reset` 默认读取 `arena["start_yaw"]`。
  - `toycar_space_server` 支持 `arena_file` 与 `map_prior`，reset 返回扩展 arena 与 `map_prior`；`toycar_space_jev` 新增 `--arena-file` / `--no-map-prior`；`toycar_space_video` 支持城市场地
    （建筑暖色、小障碍彩色、真实路线细蓝、闭环轨迹粗蓝、起点红圈/终点绿圆、1:160 信息、三行图例、0.26 m 车辆箭头，画布 1520×832）。
- **主路线闭环结果（`anting_2700`, seed 9001；Jev v3 step45 与 MLP v3b 均零样本、不重训；v14.1 云台修复后刷新）**：

| 策略 | 到达 | 时间 | 决策 | 最小净空 | 护栏修正（决策/步） | 右转观察 | 与专家一致率 | 推理中位 |
|---|---|---|---|---|---|---|---|---|
| 分层专家（带护栏） | 1/1 | 135.5 s | 394 | 0.171 m | 66 / 172 | 5 | — | — |
| MLP v3b（带护栏） | 1/1 | 142.9 s | 413 | 0.171 m | 94 / 246 | 6 | 46.3% | <1 ms |
| MLP v3b（no-guard） | 1/1 | 100.6 s | 283 | 0.100 m | 0 | 4 | 48.1% | <1 ms |
| **Jev v3 step45（带护栏）** | **1/1** | **131.1 s** | 393 | 0.171 m | 76 / 196 | 3 | **91.1%** | 344 ms |
| **Jev v3 step45（no-guard）** | **1/1** | **96.3 s** | 283 | 0.121 m | 0 | 2 | **84.8%** | 347 ms |
| 专家无地图先验 `--no-map-prior`（120 s 上限） | 0/1 超时 | 120.3 s | 101 | 0.191 m | 42 / 126 | 5 | — | — |

  - 主路线所有到达（含 no-guard）均 **0 碰撞 / 0 出界、0 倒车、0 卡死**，`reached_goal` 时距目标 0.21–0.22 m（终点视觉伺服归位锁定）；带护栏最小净空均为 0.171 m，
    no-guard 靠策略自身保持 Jev 0.121 m / MLP 0.100 m（均无接触）。
  - **Jev no-guard 用 96.3 s / 283 决策完成 16.81 m（7 个关键转向、13 个未见街道小障碍）**，说明 4B VLM 在「360° 深度记忆 + 记忆路径引导 + 7 候选方向评估」文本下具备长路线零样本选向与避障能力；
    带护栏 131.1 s（护栏修正 76 决策/196 步、最小净空 0.171 m）略慢，差异来自护栏的保守减速/纠偏。
  - MLP 与专家逐决策一致率仅 46–48% 却同样到达（no-guard 100.6 s），说明 7 个选项存在多条等价通路（slight_left/slight_right/left 混用），短场地的“逐决策一致率”不是到达的必要指标；
    Jev 一致率 85–91% 更贴近专家轨迹。
  - **无地图先验消融**：专家 120 s 只走 101 决策、倒车 124 步，最终离目标 11.58 m（比起点 10.04 m 更远），占据记忆仅 424 格（仅 2 m 量程内局部观测）；
    封闭街道里仅靠 360° 深度探索无法判断“该往哪条街走”。静态建筑先验一次写入 184 栋建筑，实时只需感知 13 个小障碍。
- **留出障碍布局 B（`anting_2700_b`, seed 9002；同路线/同真实建筑，重采临街补建/小障碍/光照）**：
  - 186 栋建筑（106 真实 + 80 补建，其中 10 补缝塔楼）+ 13 个小障碍；同样通过 0.08 / 0.12 / 0.15 m 泄漏检查（可达 5323 / 4741 / 4326 格，far>1m=0）。
  - 结果（v14.1 刷新）：专家带护栏 151.1 s 超时（0/1，245 决策，护栏 53 决策/133 步，倒车 100 步，卡在 (5.01, 7.95)）；Jev 带护栏 302 s 超时（0/1，429 决策，护栏 104 决策/240 步，倒车 245 步，卡在 (9.81, 8.83)）；
    **no-guard 纯策略 MLP 1/1（109.4 s，278 决策，最小净空 0.100 m）、Jev 1/1（103.6 s，280 决策，最小净空 0.100 m，一致率 88.2%）均到达**。
  - 原因：B 的随机障碍在约 s=9.13 / 9.68 m 处形成异侧双障碍（约 0.13 m 级箱体 + 0.08 m 级箱体，纵向仅约 0.55 m）；在 0.18 m 护栏安全半径膨胀后禁区几乎封住走廊，
    低层护栏“改向 ↔ 倒车”陷入循环（与 v13 seed19 同类）；物理上仍有约 0.4 m 缝隙，故 no-guard 策略可挤过。这是护栏对紧凑双障碍偏保守 + 生成器未约束异侧障碍间距的共同问题；
    后续建议生成器约束“异侧障碍纵向间距 ≥0.8 m 或最大半径 ≤0.10 m”，或给护栏加窄口前进模式，无需重训高层。
- **演示与产物**：
  - `results/toycar_space/space_city_anting_2700_jev_guard.mp4`（393 帧 @8 fps）/ `.png` 海报、`space_city_anting_2700_jev_noguard.mp4`（283 帧）/ `.png`（均为 v14.1 云台修复后重渲染）；
    俯视预览 `space_city_anting_2700_map.png` 与 B 图 `space_city_anting_2700_b_map.png`。
  - 结果 JSON（均内嵌 arena + trace）：`space_city_anting_2700_{expert, expert_noprior, mlp_guard, mlp_noguard, jev_guard, jev_noguard}.json`、
    `space_city_anting_2700_b_{expert, jev_guard, jev_noguard, mlp_noguard}.json`；帧目录 `_frames_*` 被 `.gitignore` 忽略、不入库。
  - 本地数据：`data/osm/anting_buildings.json`、`anting_buildings_sw.json`、`anting_city_anting_2700.json`、`anting_city_anting_2700_b.json`（`data/` 不上传）。
- **诚实局限**：① 只做了一条主路线（安亭环线前 2700 m）和一个留出障碍布局，尚未多路线/多 seed 统计；② 1:160 下真实建筑稀疏，多数“街道感”来自程序化临街立面/转角塔楼/补缝塔楼，
  不是逐栋真实建筑的精确三维复刻；③ 静态建筑先验相当于“理想地图”，实车需预置地图/SLAM 或低速先建图，随机小障碍仍需 360° 深度实时观测（受 0.4 m 盲区 + 2 m 量程限制）；
  ④ 护栏对紧凑异侧双障碍会保守卡死（布局 B 已复现）；⑤ 低层城市急弯前视回退是工程补丁，高层模型仍是短场地训练零样本迁移，未用长路线数据专门训练。

## 模型链接（不随仓库上传，本地保存）

- 基座模型：`Qwen/Qwen3.5-4B`（ModelScope: <https://modelscope.cn/models/Qwen/Qwen3.5-4B>）
- JevAny 代码：<https://github.com/SimpleJev/JevAny>（本地 `JevAny/`，含 ROCm/PIL 适配补丁）
- JevAny 预训练 LoRA：本地 `models/JevAny-Qwen3.5-4B-LoRA`
- 本仓库训练的决策 LoRA（`runs/drive_*`，每个约 62 MB）：
  - MetaDrive：`drive_sft_v1`、`v2`、`v3`、`v3_fix1`、`v4`
  - toycar：`drive_toy_v1`、`drive_toy_v2`、`drive_toy_v3`（`runs/` 本地保存；`adapter_model.safetensors` 用 LFS 上传）
  - 每个目录包含 `adapter_model.safetensors`、`adapter_config.json`、`head.pt`、`training_config.json`、`training_metrics.json`、`trainer_state.json`
- 第三阶段空间高层模型：
  - 独特空间决策 MLP：`results/toycar_space/space_policy_mlp_v2b.npz`（约 1.7 万参数，含归一化均值/方差，随仓库保存）+ `_metrics.json`；Astra 对齐版 `space_policy_mlp_v3.npz`（特征版）与 `space_policy_mlp_v3b.npz`（+DAgger，闭环 no-guard 20/20）+ `_metrics.json`
  - Jev 空间 LoRA v1 基线：`runs/space_jev_v1/checkpoints/step-000120`（本地，训练到 120/223 步）
  - Jev 空间 LoRA v2：`runs/space_jev_v2/checkpoints/step-000456`（完整 2 轮 456 步，闭环 20/20；`adapter_model.safetensors` 用 LFS 上传，`adapter_config.json`、`head.pt`、`trainer_state.json`、`training_config.json`、`training_metrics.json` 随仓库保存；同目录 60/120/180/240/300/360/420 步检查点仅本地保留）
  - Jev 空间 LoRA v3（Astra 对齐，暖启动 v2 step-000456 微调 45/90 步）：`runs/space_jev_v3_astra/checkpoints/step-000045`（最终闭环用）、`step-000090`（仅本地）
- 训练/评测数据：MetaDrive `data/drive_sft_v4/`；toycar `data/toy_sft_v1/`、`data/toy_sft_v2/`；空间高层 `data/space_sft_v1/`、`data/space_sft_v2_enriched/`、`data/space_sft_v3_astra/`（JevAny SFT）、`data/space_policy_v1_v2/`、`data/space_policy_v3_astra/`（72 维特征 + DAgger，均本地）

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
# 视觉/IMU 去特权（sensor-only）
.venv\Scripts\python.exe toycar_jev.py --policy expert --percept --scenes all --variants --tag per_exp_v3 --traces
.venv\Scripts\python.exe toycar_jev.py --policy jev --checkpoint runs/drive_toy_v3 --percept --scenes all --variants --tag jev_v3_perc5 --frames --traces
.venv\Scripts\python.exe toycar_video.py --pattern "_frames_jev_v3_perc5_*" --fps 4
# 域随机化压力测试（mild/hard，种子 1；严格单进程顺序运行，Jev 必须带 --frames）
.venv\Scripts\python.exe toycar_jev.py --policy expert --percept --domain mild --dr-seed 1 --scenes all --variants --tag dr_exp_mild_s1_fix --traces
.venv\Scripts\python.exe toycar_jev.py --policy expert --percept --domain hard --dr-seed 1 --scenes all --variants --tag dr_exp_hard_s1_fix --traces
.venv\Scripts\python.exe toycar_jev.py --policy jev --checkpoint runs/drive_toy_v3 --percept --domain mild --dr-seed 1 --scenes straight,straight_offset,obstacle_stop,obstacle_pass,turn90_left,turn90_right,pan_scan --tag dr_jev_mild_s1 --frames --traces
.venv\Scripts\python.exe toycar_jev.py --policy jev --checkpoint runs/drive_toy_v3 --percept --domain hard --dr-seed 1 --scenes straight,straight_offset,obstacle_stop,obstacle_pass,turn90_left,turn90_right,pan_scan --tag dr_jev_hard_s1 --frames --traces
.venv\Scripts\python.exe toycar_video.py --pattern "_frames_dr_jev_hard_s1_*" --fps 4
.venv\Scripts\python.exe toycar_video.py --pattern "_frames_dr_jev_mild_s1_*" --fps 4
# 无车道可通行空间第一阶段（数据生成/训练用 .venv；环境/评测用系统 Python）
C:\Python314\python.exe toycar_space_data.py --out data/space_v1
.venv\Scripts\python.exe toycar_space_train.py --data data/space_v1 --out results/toycar_space/space_cnn.npz
C:\Python314\python.exe toycar_space_eval.py --modes oracle,depth --seeds 0-19 --tag space_eval_v1 --max-time 65
C:\Python314\python.exe toycar_space_eval.py --modes rgb --rgb-net results/toycar_space/space_cnn.npz --seeds 0-9 --tag space_eval_rgb_v1 --max-time 55
# 第二阶段：出发前环视一圈 360° 深度记忆 + 全局导航势场/纯追踪 + 倒车后视/右转左右观察
C:\Python314\python.exe toycar_space_eval.py --modes oracle,depth --seeds 0-19 --tag space_eval_v2 --max-time 75
C:\Python314\python.exe toycar_space_eval.py --modes depth_nomem --seeds 12 --tag space_eval_v1_seed12 --max-time 65
# 第三阶段：空间记忆接回高层（7 方向选项；Jev LoRA 实验 + 独特空间决策 MLP + DAgger + 演示）
C:\Python314\python.exe toycar_space_collect.py --collect --train-seeds 100-127 --val-seeds 200-207 --out data/space_sft_v1 --cap 300
$env:USE_HUB_KERNELS='NO'; .venv\Scripts\jevany.exe train --config train_space_v1.toml
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v1/checkpoints/step-000120 --seeds 0,12 --tag space_jev_v1_probe
# 第三阶段（续）：Jev LoRA v2 增强空间摘要重训（2 轮 456 步，闭环 20/20）
C:\Python314\python.exe toycar_space_collect.py --collect --train-seeds 100-127 --val-seeds 200-207 --out data/space_sft_v2_enriched --cap 300
$env:USE_HUB_KERNELS='NO'; .venv\Scripts\jevany.exe train --config train_space_v2.toml
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v2/checkpoints/step-000456 --seeds 0-19 --tag space_jev_v2_eval
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v2/checkpoints/step-000456 --seeds 0-19 --no-guard --tag space_jev_v2_noguard20
# Jev v2 单场地演示视频（seed12，与 MLP 演示同场地）
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v2/checkpoints/step-000456 --seeds 12 --tag space_jev_v2_demo --frames
.venv\Scripts\python.exe toycar_space_video.py --json results/toycar_space/space_jev_v2_demo.json --frames-dir results/toycar_space/_frames_space_jev_v2_demo_seed12 --out results/toycar_space/space_jev_v2_demo_seed12.mp4 --fps 6 --poster results/toycar_space/space_jev_v2_demo_seed12.png
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v2/checkpoints/step-000456 --seeds 12 --no-guard --tag space_jev_v2_noguard_demo --frames
.venv\Scripts\python.exe toycar_space_video.py --json results/toycar_space/space_jev_v2_noguard_demo.json --frames-dir results/toycar_space/_frames_space_jev_v2_noguard_demo_seed12 --out results/toycar_space/space_jev_v2_noguard_demo_seed12.mp4 --fps 6 --poster results/toycar_space/space_jev_v2_noguard_demo_seed12.png
C:\Python314\python.exe toycar_space_collect.py --collect-features --feat-train-seeds 100-119 --feat-val-seeds 200-205 --feat-out data/space_policy_v1_v2
.venv\Scripts\python.exe toycar_space_policy_train.py --data data/space_policy_v1_v2 --out results/toycar_space/space_policy_mlp_v2.npz --epochs 300 --hidden 96 --lr 0.002 --weight-decay 0.0005 --class-weight sqrt
C:\Python314\python.exe toycar_space_policy_dagger.py --weights results/toycar_space/space_policy_mlp_v2.npz --seeds 100-127 --out data/space_policy_v1_v2/dagger_r1.jsonl --max-time 80
.venv\Scripts\python.exe toycar_space_policy_train.py --data data/space_policy_v1_v2 --extra dagger_r1.jsonl --out results/toycar_space/space_policy_mlp_v2b.npz --epochs 300 --hidden 96 --lr 0.002 --weight-decay 0.0005 --class-weight sqrt
.venv\Scripts\python.exe toycar_space_jev.py --policy mlp --mlp-weights results/toycar_space/space_policy_mlp_v2b.npz --seeds 0-19 --tag space_policy_mlp_v2b_eval
C:\Python314\python.exe toycar_space_collect.py --eval-expert --eval-seeds 0-19 --eval-json results/toycar_space/space_hier_expert_eval.json --max-time 80
.venv\Scripts\python.exe toycar_space_jev.py --policy mlp --mlp-weights results/toycar_space/space_policy_mlp_v2b.npz --seeds 12 --frames --tag space_policy_demo
.venv\Scripts\python.exe toycar_space_video.py --json results/toycar_space/space_policy_mlp_v2b_demo_seed12.json --frames-dir results/toycar_space/_frames_space_policy_demo_seed12 --out results/toycar_space/space_policy_mlp_v2b_demo_seed12.mp4 --fps 6 --poster results/toycar_space/space_policy_mlp_v2b_demo_seed12.png
# 第三阶段（v3）：仿真深度对齐实车 Orbbec Astra Mini S 后重采/重训/闭环（专家 19/20，seed19 为盲区+窄通道超时）
C:\Python314\python.exe toycar_space_collect.py --eval-expert --eval-seeds 0-19 --eval-json results/toycar_space/space_hier_expert_eval_astra.json --max-time 80
C:\Python314\python.exe toycar_space_collect.py --collect --train-seeds 100-127 --val-seeds 200-207 --out data/space_sft_v3_astra --cap 300
$env:USE_HUB_KERNELS='NO'; .venv\Scripts\jevany.exe train --config train_space_v3_astra.toml
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v3_astra/checkpoints/step-000045 --seeds 0-19 --tag space_jev_v3_astra_eval
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v3_astra/checkpoints/step-000045 --seeds 0-19 --no-guard --tag space_jev_v3_astra_noguard20
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v3_astra/checkpoints/step-000045 --seeds 12 --tag space_jev_v3_astra_demo --frames
.venv\Scripts\python.exe toycar_space_video.py --json results/toycar_space/space_jev_v3_astra_demo.json --frames-dir results/toycar_space/_frames_space_jev_v3_astra_demo_seed12 --out results/toycar_space/space_jev_v3_astra_demo_seed12.mp4 --fps 6 --poster results/toycar_space/space_jev_v3_astra_demo_seed12.png
C:\Python314\python.exe toycar_space_collect.py --collect-features --feat-train-seeds 100-119 --feat-val-seeds 200-205 --feat-out data/space_policy_v3_astra
.venv\Scripts\python.exe toycar_space_policy_train.py --data data/space_policy_v3_astra --out results/toycar_space/space_policy_mlp_v3.npz --epochs 300 --hidden 96 --lr 0.002 --weight-decay 0.0005 --class-weight sqrt
C:\Python314\python.exe toycar_space_policy_dagger.py --weights results/toycar_space/space_policy_mlp_v3.npz --seeds 100-127 --out data/space_policy_v3_astra/dagger_r1.jsonl --max-time 80
.venv\Scripts\python.exe toycar_space_policy_train.py --data data/space_policy_v3_astra --extra dagger_r1.jsonl --out results/toycar_space/space_policy_mlp_v3b.npz --epochs 300 --hidden 96 --lr 0.002 --weight-decay 0.0005 --class-weight sqrt
.venv\Scripts\python.exe toycar_space_jev.py --policy mlp --mlp-weights results/toycar_space/space_policy_mlp_v3b.npz --seeds 0-19 --tag space_policy_mlp_v3b_eval
.venv\Scripts\python.exe toycar_space_jev.py --policy mlp --mlp-weights results/toycar_space/space_policy_mlp_v3b.npz --seeds 0-19 --no-guard --tag space_policy_mlp_v3b_noguard20
# 实车结构件：FreeCAD 重做支架 + PrusaSlicer 切片（toycar 目录）
D:\FreeCAD\bin\freecadcmd.exe d:\models\toycar\freecad\build_parts.py
D:\PrusaSlicer\prusa-slicer-console.exe --export-gcode --printer-profile "Original Prusa i3 MK3S & MK3S+" --print-profile "0.20mm QUALITY @MK3" --material-profile "Generic PETG" --temperature 240 --bed-temperature 80 --fill-density 40% --perimeters 3 --support-material --output gcode\camera_bracket.gcode stl\camera_bracket.stl

# 无车道可通行空间第四阶段：微缩安亭城市长路线（真实路线 2700 m + 真实建筑 + 街道障碍）
C:\Python314\python.exe toycar_space_city.py --build --name anting_2700 --prefix-m 2700 --scale 160 --band-m 1.8 --n-obstacles 14 --seed 9001 --obstacle-seed 7 --out data/osm/anting_city_anting_2700.json --preview results/toycar_space/space_city_anting_2700_map.png
C:\Python314\python.exe toycar_space_city.py --build --name anting_2700_b --prefix-m 2700 --scale 160 --band-m 1.8 --n-obstacles 14 --seed 9002 --obstacle-seed 41 --out data/osm/anting_city_anting_2700_b.json --preview results/toycar_space/space_city_anting_2700_b_map.png
.venv\Scripts\python.exe toycar_space_jev.py --policy expert --seeds 9001 --tag space_city_anting_2700_expert --arena-file data/osm/anting_city_anting_2700.json --max-time 300 --frames
.venv\Scripts\python.exe toycar_space_jev.py --policy expert --seeds 9001 --no-map-prior --tag space_city_anting_2700_expert_noprior --arena-file data/osm/anting_city_anting_2700.json --max-time 120
.venv\Scripts\python.exe toycar_space_jev.py --policy mlp --mlp-weights results/toycar_space/space_policy_mlp_v3b.npz --seeds 9001 --tag space_city_anting_2700_mlp_guard --arena-file data/osm/anting_city_anting_2700.json --max-time 300
.venv\Scripts\python.exe toycar_space_jev.py --policy mlp --mlp-weights results/toycar_space/space_policy_mlp_v3b.npz --seeds 9001 --no-guard --tag space_city_anting_2700_mlp_noguard --arena-file data/osm/anting_city_anting_2700.json --max-time 300
$env:USE_HUB_KERNELS='NO'; .venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v3_astra/checkpoints/step-000045 --seeds 9001 --tag space_city_anting_2700_jev_guard --arena-file data/osm/anting_city_anting_2700.json --max-time 300 --frames
.venv\Scripts\python.exe toycar_space_video.py --json results/toycar_space/space_city_anting_2700_jev_guard.json --frames-dir results/toycar_space/_frames_space_city_anting_2700_jev_guard_seed9001 --out results/toycar_space/space_city_anting_2700_jev_guard.mp4 --fps 8 --poster results/toycar_space/space_city_anting_2700_jev_guard.png
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v3_astra/checkpoints/step-000045 --seeds 9001 --no-guard --tag space_city_anting_2700_jev_noguard --arena-file data/osm/anting_city_anting_2700.json --max-time 300 --frames
.venv\Scripts\python.exe toycar_space_video.py --json results/toycar_space/space_city_anting_2700_jev_noguard.json --frames-dir results/toycar_space/_frames_space_city_anting_2700_jev_noguard_seed9001 --out results/toycar_space/space_city_anting_2700_jev_noguard.mp4 --fps 8 --poster results/toycar_space/space_city_anting_2700_jev_noguard.png
# 留出障碍布局 B（seed 9002）
.venv\Scripts\python.exe toycar_space_jev.py --policy expert --seeds 9002 --tag space_city_anting_2700_b_expert --arena-file data/osm/anting_city_anting_2700_b.json --max-time 150
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v3_astra/checkpoints/step-000045 --seeds 9002 --tag space_city_anting_2700_b_jev_guard --arena-file data/osm/anting_city_anting_2700_b.json --max-time 300 --frames
.venv\Scripts\python.exe toycar_space_jev.py --policy jev --checkpoint runs/space_jev_v3_astra/checkpoints/step-000045 --seeds 9002 --no-guard --tag space_city_anting_2700_b_jev_noguard --arena-file data/osm/anting_city_anting_2700_b.json --max-time 150 --frames
.venv\Scripts\python.exe toycar_space_jev.py --policy mlp --mlp-weights results/toycar_space/space_policy_mlp_v3b.npz --seeds 9002 --no-guard --tag space_city_anting_2700_b_mlp_noguard --arena-file data/osm/anting_city_anting_2700_b.json --max-time 150
```

## 版本记录

- `v1`：专家 dev 双档 0 碰撞 + Jev v3/v3_fix1
- `v2`：路口交通规则化专家（谨慎接近、左侧来车靠右避让）+ 路口状态特征
- `v3`：v4 模型 + 训练配置（含路口内禁止变道的驱动限制）
- `v4`：回退路口内禁止变道（会修复 0.3 出界但导致 dense 210 碰撞）；保留 v4 模型结果
- `v5`：真实转弯改道跟随当前弯道 + 弯道禁/停变道修复；OSM 真实路线（`anting_osm_smoke` / `anting_osm_1h`）
- `v6`：实物尺度 MuJoCo 小车闭环 + `drive_toy_v3` 13/13 安全；云台/纯追踪修复 `toy_v3_fix`
- `v7`：视觉/IMU 去特权（`toycar_percept.py`，BEV 车道线/同心圆拟合 + 障碍 IoU 模板 + IMU/黄虚线速度 + 云台死推）；
  专家教师 + 传感器执行器 13/13，Jev v3 纯传感器 13/13（0 碰撞 0 出界）；OSM 1h 复测 4284.9 m / 3510 s 0 碰撞 0 出界 arrive_dest
- `v6`：实物尺度 MuJoCo 小车闭环（环境/选项接口/采集/评测/视频）+ `drive_toy_v1`（0 碰撞 11/13 安全）→ `drive_toy_v2`（障碍横向偏差文本 + 更多绕行/停障数据）→ `drive_toy_v3`（DAgger 修正 + accelerate 0.75）：**13/13 全安全，0 碰撞 0 出界**；修正云台速度环刷新频率与弯道纯追踪后复测 `toy_v3_fix` 仍 13/13
- `v8`：感知/控制域随机化压力测试（`toycar_domain.py`，视觉/相机/后处理/IMU/延迟/云台增益）：修复相对颜色分割、圆弧符号消歧、速度融合恢复、停车死区、IMU 启动标定、盲区虚拟车道 hold 与 panning 锁定；专家 sensor-only baseline/mild/hard 13/13，Jev v3 baseline 13/13、hard 7/7、mild 6/7（残留 `turn90_left` out_of_road，下一步 DAgger/安全护栏）
- `v9`：无车道可通行空间第一阶段（`toycar_space_env.py`/`planner.py`/`data.py`/`train.py`/`eval.py`）：随机障碍自由空间 + 目标点局部规划；20 场地 oracle 20/20、模拟深度相机 19/20（1 次侧后方擦碰）、纯 RGB 小 CNN 1/10；导出 `space_summary` 空间扇区摘要，待接 Jev 高层/全局导航与实车深度传感器
- `v10`：无车道可通行空间第二阶段（`toycar_space_memory.py` + env 云台物理/`scan_panorama` + eval 主动视觉）：出发前「环视一圈」12 视角 360° 深度写入 0.05 m 持久世界地图，全局 Dijkstra 导航势场 + 纯追踪 + 记忆安全校验，倒车先转后视并保持后视，右转前停稳先看左 60° 再看右 60° 再回正；20 场地 **oracle 20/20（38.7 s）、深度记忆 20/20（36.7 s，含 2.0 s 环视，0 碰撞/出界，最小间隙 0.17 m）**，修复 seed12 侧后方擦碰；18/20 场地共 28 次右转左右观察；产物 `results/toycar_space/space_eval_v2.json`、`space_memory_demo.png`
- `v11`：无车道可通行空间第三阶段（`toycar_space_choices.py`/`agent.py`/`collect.py`/`server.py`/`jev.py`/`policy_train.py`/`policy_dagger.py`/`video.py` + `train_space_v1.toml`）：7 方向选项目标点与专家转向分箱对齐（专家护栏修正 151→19）；72 维空间特征（含候选方向净空/导航势能/目标进展/记忆连通方向）训练轻量决策 MLP（约 1.7 万参数，<1 ms）+ 28 场地 DAgger 2722 帧；20 未见场地 **MLP 20/20 安全（37.12 s，最小间隙 0.191 m，与专家一致率 77.6%，右转观察 25 次）**，分层专家 20/20（36.88 s）；演示 `space_policy_mlp_v2b_demo_seed12.mp4`；Jev LoRA 4B 实验训练至 120 步（验证 0.412/0.369）与闭环探针记录，作为后续更丰富摘要重训基线
- `v12`：无车道可通行空间第三阶段（续）Jev 4B LoRA v2：状态文本新增「记忆路径引导 + 7 候选方向净空/导航势能/势能改善/目标缩短评估」（与 MLP 72 维特征共用 `spatial_summary`，逐值回归一致）；重采 `data/space_sft_v2_enriched` 2723/705 帧配平 1818，`train_space_v2.toml` 从 v1 step-120 暖启动训练 2 轮 456 步（77.8 min），验证 160 帧 exact 0.381→**0.950**，全量 705 帧 **0.894 / 相邻 0.963**（排除专家自身超时的 seed207 后 628 帧 0.922 / 0.997）；20 未见场地 **Jev v2 带护栏 20/20（36.73 s，与专家一致率 93.5%，护栏修正 21 决策/50 步）**，**no-guard 纯策略 20/20（33.17 s，一致率 95.0%，0 护栏修正，最小间隙 0.141 m）**，推理中位 368 ms；产物 `space_jev_v2_eval.json`、`space_jev_v2_noguard20.json`、`space_jev_v2_val_step456.json`、`space_jev_v2_train_metrics.json`，演示 `space_jev_v2_demo_seed12.mp4`（带护栏）与 `space_jev_v2_noguard_demo_seed12.mp4`（纯策略），本地检查点 `runs/space_jev_v2/checkpoints/step-000456`
- `v13`：实车 RGB-D 对齐（Orbbec Astra Mini S）+ 仿真/Jev/MLP v3：`../toycar` 更新 `autonomy/design.md`、`kicad/BOM.csv`（外购 `EXT_CAM_RGBD`/`EXT_CAM_USB`）、`kicad/design_notes.md`（5V_PI 经 Pi5 USB-A 0.35/0.5 A，载板不改线）、`freecad/build_parts.py` 重做 `camera_bracket`（相机舱 84.9×20×19.6、中心 (110,0,174.2)、下俯 0.10 rad、外廓 66.7×91×57.8、体积 34.1 cm³、包络与 360° 扫掠干涉 0）并导出 `stl/camera_bracket.stl` + `gcode/camera_bracket.gcode`（PETG 40%/3 圈/含支撑/4h32m）；`toycar_space_env.py`/`toycar_space_memory.py` 对齐 Astra（160×120 4:3、fovy 45.5°、有效深度 0.40–2.00 m、1.5% 丢点、相机前移 22.5 mm，未改 `toycar_mujoco.xml`）；重采 `data/space_sft_v3_astra` 2747/766（配平 1793，最长 777 token）、特征 1933/560 + DAgger 2770；新基准 20 场地：分层专家 19/20（40.24 s，seed19 超时）、**MLP v3b 带护栏 19/20（40.10 s，一致率 75.6%）/no-guard 20/20（33.48 s，77.2%）**；Jev v3（暖启动 v2 step456，微调 90/450 步后早停，全量验证 0.940/0.999，v2 zero-shot 0.944/0.999）**带护栏 19/20（39.90 s，一致率 93.0%）/no-guard 20/20（34.02 s，一致率 92.2%，0 护栏修正，最小间隙 0.141 m，推理中位 372 ms）**，唯一失败同为 seed19（护栏改向↔倒车脱困循环，no-guard 可安全通过）；演示 `space_jev_v3_astra_demo_seed12.mp4`；产物 `space_hier_expert_eval_astra.json`、`space_policy_mlp_v3b_*`、`space_jev_v3_astra_{val_step045,val_step090,train_metrics,eval,noguard20}.json`、`space_jev_v2_val_astra.json`
- `v14`：无车道可通行空间第四阶段——微缩安亭城市长路线：`toycar_space_city.py` 取安亭真实路线前 2700 m（1:160 → 16.81 m）+ 106 栋真实 OSM 建筑（OBB 缩放到临街后方）+ 临街立面/转角塔楼/封口/补缝塔楼 78 栋（合计 184 栋）+ 4 段封口墙 + 临街小障碍 13 个，生成 14.08×11.71 m 封闭街道（泄漏检查 0.08/0.12/0.15 m 下 far>1m=0、起点→终点可达）；空间记忆新增 `set_map_bounds` 动态扩图到 288×241（69,408 格）、城市场景静态建筑先验 `map_prior=True`、city 专用急弯沿记忆路径 0.45 m 前视回退（短场地行为与 20 场地历史结果保持）；主路线 seed 9001 **专家带护栏 1/1（134.4 s / 392 决策 / 最小净空 0.171 m）、MLP v3b 带护栏 1/1（146.2 s）/ no-guard 1/1（100.5 s，最小净空 0.100 m）、Jev v3 step45 带护栏 1/1（132.0 s / 390 决策 / 护栏 79 决策 209 步 / 一致率 90.0% / 净空 0.171 m）/ no-guard 1/1（99.9 s / 281 决策 / 0 护栏 / 一致率 90.4% / 最小净空 0.121 m，0 碰撞 0 出界 0 倒车），专家关闭地图先验 120 s 超时（倒车 100 步、离目标 10.84 m）**；留出障碍布局 B（seed 9002，186 栋建筑）：专家/Jev 带护栏卡在紧凑异侧双障碍护栏窄口（0/1），**no-guard MLP 107.7 s、Jev 101.8 s 均 1/1 到达**；演示 `space_city_anting_2700_jev_guard.mp4/.png` 与 `..._jev_noguard.mp4/.png`，俯视 `space_city_anting_2700_map.png`，结果 `space_city_anting_2700_{expert,expert_noprior,mlp_guard,mlp_noguard,jev_guard,jev_noguard}.json`、`space_city_anting_2700_b_{expert,jev_guard,jev_noguard,mlp_noguard}.json`
- `v14.1`：云台控制修复 + 窄口护栏降级档修复：`toycar_space_env.pan_cmd_toward` 改纯比例速度指令（`min_cmd=0`、`deadband=0.006 rad`）消除 ±2–3° 回中极限环，相邻视频帧水平抖动 `mean|dx| 11.2→4.0 px`、方向翻转率 `97%→8%`；`toycar_space_agent._guard_steer` 0.15 m 降级档改取安全转向区间中部，解决相机变稳后主路线窄口倒车死锁；刷新主路线/布局 B 全部结果与视频（主路线：专家 135.5 s / 394 决策，MLP v3b 带护栏 142.9 s / no-guard 100.6 s，Jev 带护栏 131.1 s / 393 决策 / 护栏 76 决策 196 步 / 一致率 91.1% / 净空 0.171 m、no-guard 96.3 s / 283 决策 / 一致率 84.8% / 净空 0.121 m，专家无先验 120 s 超时 101 决策 / 倒车 124 步 / 离目标 11.58 m；布局 B：no-guard MLP 109.4 s、Jev 103.6 s 到达，带护栏仍卡紧凑异侧双障碍；短场地专家复测 19/20，仅 seed19 80 s 超时，与 v13 基准一致）
