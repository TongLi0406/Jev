"""把第三阶段 Jev 空间闭环的帧 + 轨迹绘制成演示视频（用 .venv 的 cv2/PIL）。

    .venv\\Scripts\\python.exe toycar_space_video.py ^
        --json results/toycar_space/space_jev_v1_demo_seed00.json ^
        --frames-dir results/toycar_space/_frames_space_jev_v1_demo_seed00 ^
        --out results/toycar_space/space_jev_v1_demo_seed00.mp4 --fps 5

左侧：前视相机 160×120（4:3，Astra Mini S 对齐）放大 + Jev 高层选择/专家标签/护栏事件/目标距离；
右侧：真实场地俯视图 + Jev 闭环轨迹（绿点=与专家一致，橙点=不同）+ 车辆位姿；
画面顶部为任务标题与当前决策计数。
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(size):
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
              r"C:\Windows\Fonts\simsun.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:  # noqa: BLE001
                pass
    return ImageFont.load_default()


def draw_arena(draw, arena, to_px, ox, oy, w, h):
    bx0, bx1 = arena["bounds"][0]
    by0, by1 = arena["bounds"][1]
    x0, y0 = to_px(bx0, by1)
    x1, y1 = to_px(bx1, by0)
    draw.rectangle([x0, y0, x1, y1], fill=(238, 238, 232), outline=(80, 80, 80), width=2)
    for ob in arena["obstacles"]:
        col = (150, 145, 138) if ob.get("wall") else (96, 138, 178)
        if ob["kind"] == "box":
            # 以中心/半轴/偏航绘制旋转矩形
            hx, hy = ob["half"][0], ob["half"][1]
            ca, sa = math.cos(ob["yaw"]), math.sin(ob["yaw"])
            pts = []
            for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
                wx = ob["x"] + ca * dx - sa * dy
                wy = ob["y"] + ca * dy + sa * dx
                pts.append(to_px(wx, wy))
            draw.polygon(pts, fill=col, outline=(40, 40, 40))
        else:
            r = ob["r"]
            p0 = to_px(ob["x"] - r, ob["y"] + r)
            p1 = to_px(ob["x"] + r, ob["y"] - r)
            draw.ellipse([p0[0], p0[1], p1[0], p1[1]], fill=col, outline=(40, 40, 40))
    gx, gy = to_px(arena["goal"][0], arena["goal"][1])
    gr = 0.16 * min(w / (bx1 - bx0), h / (by1 - by0))
    draw.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(40, 190, 80),
                 outline=(20, 100, 40), width=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--poster", default=None)
    args = ap.parse_args()

    data = json.load(open(args.json, encoding="utf-8"))
    res = data["rows"][0] if "rows" in data else data
    seed = int(res["seed"])
    arena = res.get("arena")
    trace = res.get("trace") or []
    if not arena or not trace:
        raise SystemExit("json 缺少 arena 或 trace（请用新版客户端带 --frames 运行）")
    files = sorted(glob.glob(os.path.join(args.frames_dir, "*.png")))
    if not files:
        raise SystemExit(f"找不到帧: {args.frames_dir}")

    W, H = 1180, 560
    cam_w, cam_h = 512, 384   # 4:3，对应 Astra Mini S 对齐后的 160×120 前视帧
    cam_x, cam_y = 28, 70
    map_x, map_y, map_w, map_h = 700, 70, 450, 300
    bx0, bx1 = arena["bounds"][0]
    by0, by1 = arena["bounds"][1]

    def to_px(wx, wy):
        return (map_x + (wx - bx0) / (bx1 - bx0) * map_w,
                map_y + (by1 - wy) / (by1 - by0) * map_h)

    policy = str(data.get("policy", "mlp"))
    pol_name = {"jev": "Jev LoRA", "mlp": "空间决策模型 MLP", "expert": "连续专家"}.get(policy, policy)
    f_title = load_font(21)
    f_big = load_font(22)
    f_mid = load_font(18)
    f_small = load_font(15)

    def render(i):
        tr = trace[i]
        img = Image.new("RGB", (W, H), (24, 26, 30))
        dr = ImageDraw.Draw(img)
        dr.text((28, 16), f"无车道空间导航 · 360°深度记忆 + {pol_name}（seed {seed}）",
                font=f_title, fill=(240, 242, 245))
        # 相机帧（160x120 4:3 -> 放大，双线性）
        if i < len(files):
            cam = Image.open(files[i]).convert("RGB").resize((cam_w, cam_h), Image.BILINEAR)
            img.paste(cam, (cam_x, cam_y))
        dr.rectangle([cam_x, cam_y, cam_x + cam_w - 1, cam_y + cam_h - 1],
                     outline=(110, 116, 126), width=2)
        # 相机下方文字
        y = 468
        agreed = tr.get("agreed", tr["choice"] == tr["expert"])
        agree_txt = "一致" if agreed else "不同（低层护栏/专家纠偏）"
        agree_col = (120, 230, 140) if agreed else (255, 180, 90)
        dr.text((28, y), f"t={tr['t']:.2f}s   目标距离 {tr['goal_dist']:.2f} m   方位 {tr['goal_bearing']:+.0f}°",
                font=f_mid, fill=(225, 228, 232))
        y += 28
        dr.text((28, y), f"{pol_name} 选择: {tr['choice']}    专家: {tr['expert']}    {agree_txt}",
                font=f_big, fill=agree_col)
        y += 30
        ovr_ev = sum(t.get("guard_override_delta", 0) for t in trace[:i + 1])
        look_ev = sum(t.get("look_delta", 0) for t in trace[:i + 1])
        rev_ev = sum(t.get("reverse_delta", 0) for t in trace[:i + 1])
        dr.text((28, y), f"累计护栏修正 {ovr_ev} 次   右转左右观察 {look_ev} 次   倒车 {rev_ev} 步   "
                         f"决策 {i + 1}/{len(trace)}",
                font=f_small, fill=(190, 196, 204))
        # 右侧俯视图
        to_px_local = to_px
        draw_arena(dr, arena, to_px_local, map_x, map_y, map_w, map_h)
        # 轨迹：先画真实路径，再画决策点
        pts = [(t["x"], t["y"]) for t in trace[:i + 1]]
        if res.get("final") and i == len(trace) - 1:
            pts.append((res["final"]["x"], res["final"]["y"]))
        if len(pts) >= 2:
            dr.line([to_px_local(*p) for p in pts], fill=(70, 150, 230), width=3)
        for k in range(i + 1):
            t = trace[k]
            px, py = to_px_local(t["x"], t["y"])
            col = (70, 200, 110) if t.get("agreed", t["choice"] == t["expert"]) else (255, 160, 60)
            r = 3 if k < i else 5
            dr.ellipse([px - r, py - r, px + r, py + r], fill=col)
        # 当前车辆位姿（红色箭头）
        px, py = to_px_local(tr["x"], tr["y"])
        yaw = tr["yaw"]
        scale = min(map_w / (bx1 - bx0), map_h / (by1 - by0))
        ax, ay = math.cos(yaw) * scale * 0.24, -math.sin(yaw) * scale * 0.24
        dr.line([(px - ax * 0.35, py - ay * 0.35), (px + ax, py + ay)],
                fill=(230, 60, 60), width=5)
        dr.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(230, 60, 60))
        # 图例
        ly = 392
        dr.text((700, ly), "俯视图：蓝线=轨迹，绿点=与专家一致，橙点=不同", font=f_small, fill=(205, 210, 218))
        dr.text((700, ly + 24), "绿色圆=目标点；灰/蓝块=真实障碍（非感知输入，仅可视化）", font=f_small,
                fill=(160, 168, 178))
        dr.text((700, ly + 48), "低层：固定世界目标点纯追踪 + 360°记忆短弧安全校验 + 终点归位", font=f_small,
                fill=(160, 168, 178))
        # 右侧数据栏
        dr.text((930, 18), f"决策 {i + 1}/{len(trace)}   时间 {tr['t']:.2f}s", font=f_small, fill=(230, 232, 236))
        dr.text((930, 42), f"{res['end_reason']}  safe={res['safe']}", font=f_small,
                fill=(120, 230, 140) if res.get("safe") else (255, 130, 130))
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    first = render(0)
    hh, ww = first.shape[:2]
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (ww, hh))
    for i in range(len(trace)):
        vw.write(render(i))
    vw.release()
    if args.poster:
        cv2.imwrite(args.poster, render(max(0, len(trace) // 2)))
    print(f"wrote {args.out}: {len(trace)} frames @ {args.fps} fps ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
