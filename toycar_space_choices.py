"""无车道空间第三阶段：Jev 高层导航选项定义（系统 Python 与 .venv 共用，无重依赖）。"""

INSTRUCTION = (
    "你正在驾驶一辆没有车道线的小车，需要在障碍物之间的自由空间中行驶到绿色目标点。"
    "请根据前视图像、目标方位和 360° 深度记忆扇区信息，选择此刻最合适的行驶方向。"
)

# 高层离散方向选项：(key, 中文描述, 车体前方目标点 (fwd, left) m)
# 低层把选定目标点固定在世界坐标系，用纯追踪连续打舵 0.3 s；因此选项既表达方向，
# 又能在 0.3 s 内平滑收敛，不会像固定舵角那样持续打满。
OPTION_SPECS = [
    ("hard_left", "向左大幅转向，从左侧绕过障碍/急弯", (0.80, 0.392)),
    ("left", "向左转向，沿左侧通道前进", (0.80, 0.274)),
    ("slight_left", "向左小幅修正方向", (0.80, 0.129)),
    ("straight", "直行通过当前通道", (0.80, 0.000)),
    ("slight_right", "向右小幅修正方向", (0.80, -0.129)),
    ("right", "向右转向，沿右侧通道前进", (0.80, -0.274)),
    ("hard_right", "向右大幅转向，从右侧绕过障碍/急弯", (0.80, -0.392)),
]
OPTION_PAIRS = [(k, d) for k, d, _ in OPTION_SPECS]
OPTION_KEYS = [k for k, _, _ in OPTION_SPECS]
OPTION_TARGETS = {k: v for k, _, v in OPTION_SPECS}

# 目标点换算成低层纯追踪初始舵角 s_ref=clip(2*atan2(left,fwd),-1,1)：
#   hard_left 0.91 / left 0.66 / slight_left 0.32 / straight 0 / 右侧对称；
# 专家连续转向按以下分箱阈值映射到最近选项（与选项实际执行舵角一致）：
STEER_BIN_EDGES = (0.82, 0.50, 0.145, -0.145, -0.50, -0.82)
STEER_BIN_KEYS = ["hard_left", "left", "slight_left", "straight",
                  "slight_right", "right", "hard_right"]


def bin_steer(steer):
    """连续转向 [-1,1]（左正右负）映射到最近的高层方向选项。"""
    s = float(steer)
    if s >= STEER_BIN_EDGES[0]:
        return "hard_left"
    if s >= STEER_BIN_EDGES[1]:
        return "left"
    if s >= STEER_BIN_EDGES[2]:
        return "slight_left"
    if s > STEER_BIN_EDGES[3]:
        return "straight"
    if s > STEER_BIN_EDGES[4]:
        return "slight_right"
    if s > STEER_BIN_EDGES[5]:
        return "right"
    return "hard_right"
