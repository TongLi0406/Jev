"""无车道空间动态场景：室内房间 + 横穿行人（动态分层地图/TTC 对照实验）。

本模块只生成并保存场地描述（arena JSON）；行人的物理运动、碰撞检测在 toycar_space_env 中，
动态分层地图在 toycar_space_memory 中，二者只通过场地里的 pedestrians 规格与深度观测耦合，
控制器看不到行人的真值坐标（真值仅用于评测统计与可视化）。

房间规格：
- 5.8×3.4 m 封闭房间（与随机短场地同一套四壁），左侧起点 → 右侧终点；
- 两侧已知静态家具（prior=True：相当于已知房间布局），中间留 1.5 m 宽通道；
- 行人从上方入口进入，在 x=ped_x 处上下往返横穿（pingpong），也可改为单次横穿；
- arena["dynamic_map"]=True 时启用动态分层地图；基线对照用 --no-dynamic-map 强制关闭。
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PLAY_X = (-0.40, 5.40)
PLAY_Y = (-1.70, 1.70)

WALL_RGBA = (0.55, 0.52, 0.48, 1)
FURNITURE_RGBA = [
    (0.45, 0.32, 0.22, 1),
    (0.36, 0.42, 0.50, 1),
    (0.52, 0.48, 0.40, 1),
    (0.30, 0.46, 0.34, 1),
]
PED_RGBA = [
    (1.00, 0.42, 0.08, 1),
    (0.10, 0.55, 0.95, 1),
    (0.85, 0.15, 0.55, 1),
]


def build_room_arena(name="room_ped_cross", seed=9101, ped_x=2.55, ped_speed=0.55,
                     ped_start=2.8, ped_y=1.30, ped_mode="pingpong", fields=None,
                     n_peds=1, furniture=True, ped_pause_s=0.0, ped_pause_y=0.0,
                     exit_after=True):
    """生成房间行人横穿场地；fields 可覆盖默认字段（用于做多相位对照）。"""
    walls = [
        dict(kind="box", x=PLAY_X[0] - 0.04, y=0.0, half=(0.04, 1.78, 0.17),
             yaw=0.0, rgba=WALL_RGBA, wall=True),
        dict(kind="box", x=PLAY_X[1] + 0.04, y=0.0, half=(0.04, 1.78, 0.17),
             yaw=0.0, rgba=WALL_RGBA, wall=True),
        dict(kind="box", x=2.5, y=PLAY_Y[1] + 0.05, half=(2.98, 0.05, 0.17),
             yaw=0.0, rgba=WALL_RGBA, wall=True),
        dict(kind="box", x=2.5, y=PLAY_Y[0] - 0.05, half=(2.98, 0.05, 0.17),
             yaw=0.0, rgba=WALL_RGBA, wall=True),
    ]
    obstacles = list(walls)
    if furniture:
        # 已知静态家具（prior=True）：initial 360° 扫描/地图先验中直接作为静态层，不参与动态清除
        obstacles.extend([
            dict(kind="box", x=1.35, y=1.08, half=(0.28, 0.20, 0.16), yaw=0.0,
                 rgba=FURNITURE_RGBA[0], prior=True, furniture=True),
            dict(kind="box", x=3.55, y=-1.04, half=(0.25, 0.20, 0.22), yaw=0.15,
                 rgba=FURNITURE_RGBA[1], prior=True, furniture=True),
            dict(kind="cylinder", x=4.15, y=1.12, r=0.14, hz=0.18,
                 rgba=FURNITURE_RGBA[2], prior=True, furniture=True),
        ])

    peds = []
    for k in range(int(n_peds)):
        px = float(ped_x) + (0.0 if k == 0 else -0.9 * k)
        peds.append(dict(
            id=f"ped{k}", x=px, y_start=float(ped_y), y_end=-float(ped_y),
            speed=float(ped_speed), start_time=float(ped_start) + (0.0 if k == 0 else 3.2),
            mode=str(ped_mode), radius=0.085, torso_z=(0.10, 0.55),
            head_z=0.63, head_r=0.060, hidden_y=2.55,
            pause_s=float(ped_pause_s), pause_y=float(ped_pause_y),
            exit_after=bool(exit_after),
            rgba=PED_RGBA[k % len(PED_RGBA)],
        ))

    patches = [
        dict(x=1.2, y=-0.8, r=0.60, rgba=(0.48, 0.46, 0.42, 1)),
        dict(x=3.0, y=0.9, r=0.55, rgba=(0.44, 0.47, 0.50, 1)),
        dict(x=4.3, y=-0.8, r=0.50, rgba=(0.50, 0.47, 0.42, 1)),
    ]
    lighting = dict(
        sun_diffuse=(0.55, 0.55, 0.55), sun_ambient=(0.30, 0.30, 0.30),
        sun_dir=(0.25, -0.30, -1.0), fill_diffuse=(0.16, 0.16, 0.16),
        sky_rgb1=(0.50, 0.58, 0.68), sky_rgb2=(0.08, 0.09, 0.11),
        ground_rgb1=(0.58, 0.58, 0.56), ground_rgb2=(0.48, 0.48, 0.47),
        shadows=True,
    )
    arena = dict(
        name=str(name), kind="room", seed=int(seed),
        start=(0.35, 0.0), start_yaw=0.0, goal=(4.85, 0.0),
        bounds=(PLAY_X, PLAY_Y), obstacles=obstacles, patches=patches, lighting=lighting,
        map_prior=True, dynamic_map=True, pedestrians=peds,
        source="toycar_space_dynamic.build_room_arena",
    )
    if fields:
        arena.update(fields)
    return arena


def save_arena(arena, path):
    p = path if os.path.isabs(path) else os.path.join(HERE, path)
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(arena, f, ensure_ascii=False)
    return p


def load_arena(path):
    p = path if os.path.isabs(path) else os.path.join(HERE, path)
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--name", default="room_ped_cross")
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--ped-x", type=float, default=2.55)
    ap.add_argument("--ped-speed", type=float, default=0.55)
    ap.add_argument("--ped-start", type=float, default=2.8)
    ap.add_argument("--ped-y", type=float, default=1.30)
    ap.add_argument("--ped-mode", choices=["pingpong", "once"], default="pingpong")
    ap.add_argument("--n-peds", type=int, default=1)
    ap.add_argument("--pause-s", type=float, default=0.0, help="once 模式在 pause-y 停留秒数")
    ap.add_argument("--pause-y", type=float, default=0.0)
    ap.add_argument("--no-exit-after", action="store_true", help="once 模式走完后停在终点不消失")
    ap.add_argument("--no-furniture", action="store_true")
    ap.add_argument("--out", default="data/space/room_ped_cross.json")
    args = ap.parse_args()
    if args.build:
        arena = build_room_arena(
            name=args.name, seed=args.seed, ped_x=args.ped_x, ped_speed=args.ped_speed,
            ped_start=args.ped_start, ped_y=args.ped_y, ped_mode=args.ped_mode,
            n_peds=args.n_peds, furniture=not args.no_furniture,
            ped_pause_s=args.pause_s, ped_pause_y=args.pause_y,
            exit_after=not args.no_exit_after,
        )
        p = save_arena(arena, args.out)
        print("saved", p, "peds", len(arena["pedestrians"]), "obstacles", len(arena["obstacles"]))


if __name__ == "__main__":
    main()
