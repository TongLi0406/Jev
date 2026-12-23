"""Build an offline HTML report of the closed-loop test process.

Re-runs a few representative seeds with the chosen policy, overlays the per-decision
state/action on the front camera frame, encodes mp4/gif, and assembles an offline HTML
report (tables from results/loop summaries + case videos + action timelines).
"""
import json
import os
import shutil
import subprocess
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Import torch-backed jev_local before Panda3D/MetaDrive on Windows.
from jev_local import build_request, load_model
from driver import LaneDriver
from expert_policy import expert_choose
from md_common import HOLD_STEPS, OPTIONS, extract_state, frame_from_obs, make_env, state_to_text

OPTION_PAIRS = [(k, d) for k, d, _, _ in OPTIONS]
ROOT = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.join(ROOT, "results", "report")
MEDIA_DIR = os.path.join(REPORT_DIR, "media")
OUT_DIR = os.path.join(ROOT, "results", "loop")

ACTION_COLORS = {
    "accelerate": "#2e7d32",
    "keep_lane": "#1565c0",
    "coast": "#00838f",
    "brake": "#c62828",
    "change_left": "#ef6c00",
    "change_right": "#ef6c00",
    "nudge_left": "#6a1b9a",
    "nudge_right": "#6a1b9a",
}
ACTION_ZH = {
    "accelerate": "加速",
    "keep_lane": "保持",
    "coast": "松油",
    "brake": "制动",
    "change_left": "左变道",
    "change_right": "右变道",
    "nudge_left": "左修正",
    "nudge_right": "右修正",
}

CASES = [
    {
        "name": "dev_210_03_jev",
        "title": "dev seed 210 · traffic 0.3 · Jev v4（修复出界）",
        "desc": "之前模型在路口内变道后被甩出路面（出界）；驱动改为路口内跟随当前弯曲车道后，本段完整通过，0 碰撞 0 出界。",
        "policy": "jev", "checkpoint": "runs/drive_sft_v4", "scenario": "dev", "seed": 210, "traffic": 0.3,
    },
    {
        "name": "dev_210_05_jev",
        "title": "dev seed 210 · traffic 0.5 · Jev v4（密集对向转弯车流）",
        "desc": "最难的密集路口场景：对向/转弯车切弯扫入最左车道，Jev 提前靠右/避让并通过。",
        "policy": "jev", "checkpoint": "runs/drive_sft_v4", "scenario": "dev_dense", "seed": 210, "traffic": 0.5,
    },
    {
        "name": "dev_210_05_expert",
        "title": "dev seed 210 · traffic 0.5 · 规则专家（teacher 对照）",
        "desc": "同一场景下规则专家的处理方式：路口前减速、靠右避让（nudge_right）后通过，作为上界参照。",
        "policy": "expert", "checkpoint": None, "scenario": "dev_dense", "seed": 210, "traffic": 0.5,
    },
    {
        "name": "test_303_05_jev",
        "title": "test seed 303 · traffic 0.5 · Jev v4（独立测试集）",
        "desc": "未参与训练/调参的独立测试种子，密集交通。",
        "policy": "jev", "checkpoint": "runs/drive_sft_v4", "scenario": "test_dense", "seed": 303, "traffic": 0.5,
    },
    {
        "name": "test_316_03_jev",
        "title": "test seed 316 · traffic 0.3 · Jev v4（独立测试集）",
        "desc": "独立测试种子，常规交通密度。",
        "policy": "jev", "checkpoint": "runs/drive_sft_v4", "scenario": "test", "seed": 316, "traffic": 0.3,
    },
]

SUMMARY_SPECS = [
    ("专家（规则 teacher）", "dev 0.3", "exp_v5_dev"),
    ("专家（规则 teacher）", "dev 0.5", "exp_v5_dev_dense"),
    ("专家（规则 teacher）", "test 0.3", "exp_v5_test"),
    ("专家（规则 teacher）", "test 0.5", "exp_v5_test_dense"),
    ("Jev v4（纯模型）", "dev 0.3", "v5_dev"),
    ("Jev v4（纯模型）", "dev 0.5", "v5_dev_dense"),
    ("Jev v4（纯模型）", "test 0.3", "v5_test"),
    ("Jev v4（纯模型）", "test 0.5", "v5_test_dense"),
]


def _font(size):
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:  # noqa: BLE001
                pass
    return ImageFont.load_default()


FONT_BIG = _font(20)
FONT_SMALL = _font(15)


def _annotate(frame, lines):
    img = Image.fromarray(frame).resize((640, 360), Image.BILINEAR)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([0, 360 - 70, 640, 360], fill=(0, 0, 0, 155))
    for i, txt in enumerate(lines):
        draw.text((10, 360 - 66 + i * 21), txt, fill=(255, 255, 255, 255), font=FONT_SMALL)
    return img


def record_case(case, model_cache):
    name = case["name"]
    frames_dir = os.path.join(MEDIA_DIR, "frames_" + name)
    os.makedirs(frames_dir, exist_ok=True)
    model = None
    if case["policy"] == "jev":
        ck = case["checkpoint"]
        if ck not in model_cache:
            model_cache[ck] = load_model(adapter=ck)
        model = model_cache[ck]

    env = make_env(seed=case["seed"], traffic=case["traffic"], with_idm=False)
    obs, _ = env.reset()
    drv = LaneDriver(env)
    p0 = np.asarray(env.vehicle.position, dtype=float).copy()
    timeline = []
    step = 0
    idx = 0
    info = {}
    try:
        while step < 300:
            st = extract_state(env, drv)
            text = state_to_text(st)
            if case["policy"] == "expert":
                choice, diag = expert_choose(env, st)
                conf, short_reason = None, diag.get("reason", "")
            else:
                frame = frame_from_obs(obs)
                tmp = os.path.join(frames_dir, "_tmp.jpg")
                Image.fromarray(frame).save(tmp, quality=92)
                req = build_request(text, tmp, OPTION_PAIRS)
                res = model(req)
                ans = res["answers"]["action"]
                choice, conf = ans["choice"], ans["confidence"]
                short_reason = ""
            dist = float(np.linalg.norm(np.asarray(env.vehicle.position) - p0))
            frame = frame_from_obs(obs)
            line1 = f"t={step / 15.0:5.1f}s  v={st.get('speed_kmh', 0):4.1f}km/h  dist={dist:5.1f}m  -> {ACTION_ZH.get(choice, choice)}"
            if conf is not None:
                line1 += f"  (conf {conf:.2f})"
            line2 = text if len(text) <= 95 else text[:95] + "..."
            img = _annotate(frame, [line1, line2])
            img.save(os.path.join(frames_dir, f"f_{idx:04d}.jpg"), quality=90)
            timeline.append({
                "step": step, "t": round(step / 15.0, 1), "choice": choice,
                "conf": None if conf is None else round(float(conf), 3),
                "speed_kmh": st.get("speed_kmh"), "dist_m": round(dist, 1),
                "reason": short_reason,
            })
            idx += 1
            obs, terminated, truncated, info = drv.step_option(choice)
            step += HOLD_STEPS
            if terminated or truncated:
                break
    finally:
        env.close()

    result = {
        "dist_m": round(float(np.linalg.norm(np.asarray(env.vehicle.position) - p0)), 1) if False else timeline[-1]["dist_m"],
        "safe": not (bool(info.get("crash")) or bool(info.get("out_of_road"))),
        "crash": bool(info.get("crash")),
        "out_of_road": bool(info.get("out_of_road")),
        "steps": step, "decisions": idx,
    }
    mp4 = os.path.join(MEDIA_DIR, name + ".mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "5", "-i", os.path.join(frames_dir, "f_%04d.jpg"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", mp4],
        check=False,
    )
    with open(os.path.join(MEDIA_DIR, name + "_timeline.json"), "w", encoding="utf-8") as f:
        json.dump({"case": case, "result": result, "timeline": timeline}, f, ensure_ascii=False)
    return result


def _timeline_svg(timeline, result):
    n = len(timeline)
    w, h = 860, 120
    bar_w = max(1.0, w / max(n, 1))
    rects = []
    for i, item in enumerate(timeline):
        c = ACTION_COLORS.get(item["choice"], "#777")
        rects.append(f'<rect x="{i * bar_w:.2f}" y="28" width="{bar_w:.2f}" height="26" fill="{c}"/>')
    speeds = [it["speed_kmh"] or 0 for it in timeline]
    mx = max([30.0] + speeds)
    pts = " ".join(
        f"{i * bar_w + bar_w / 2:.2f},{100 - 28 * (v / mx):.2f}" for i, v in enumerate(speeds)
    )
    status = "安全（0 碰撞 / 0 出界）" if result["safe"] else ("碰撞" if result["crash"] else "出界")
    color = "#2e7d32" if result["safe"] else "#c62828"
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
        f'<text x="0" y="14" font-size="12" fill="#333">动作时间线（每格一次决策 0.3s） | 折线=车速 | '
        f'<tspan fill="{color}">结果: {status}，路程 {result["dist_m"]}m</tspan></text>'
        + "".join(rects)
        + f'<polyline points="{pts}" fill="none" stroke="#111" stroke-width="1.4" opacity="0.75"/>'
        + f'<text x="0" y="114" font-size="11" fill="#666">0s</text>'
        + f'<text x="{w - 44}" y="114" font-size="11" fill="#666">{timeline[-1]["t"]:.0f}s</text>'
        + "</svg>"
    )


def build_html(case_results):
    rows = []
    for who, split, tag in SUMMARY_SPECS:
        p = os.path.join(OUT_DIR, tag + ".summary.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p, encoding="utf-8"))
        cls = "ok" if s["safe"] == s["n"] else "bad"
        rows.append(
            f"<tr><td>{who}</td><td>{split}</td><td>{s['n']}</td>"
            f"<td class='{cls}'>{s['safe']}/{s['n']}</td>"
            f"<td>{s['crashes'] or '—'}</td><td>{s['out_of_road'] or '—'}</td>"
            f"<td>{s['mean_dist_m']}</td></tr>"
        )

    cards = []
    for case in CASES:
        name = case["name"]
        tr_path = os.path.join(MEDIA_DIR, name + "_timeline.json")
        if not os.path.exists(tr_path):
            continue
        data = json.load(open(tr_path, encoding="utf-8"))
        tl, res = data["timeline"], data["result"]
        chips = []
        seen = []
        for it in tl:
            ch = it["choice"]
            if ch not in seen:
                seen.append(ch)
                chips.append(f'<span class="chip" style="background:{ACTION_COLORS.get(ch, "#777")}">{ACTION_ZH.get(ch, ch)}</span>')
        badge = '<span class="badge ok">安全</span>' if res["safe"] else '<span class="badge bad">失败</span>'
        cards.append(
            f"""<section class="case">
  <h3>{case['title']} {badge}</h3>
  <p class="desc">{case['desc']}</p>
  <div class="video-wrap">
    <video controls loop muted playsinline poster="media/frames_{name}/f_0000.jpg">
      <source src="media/{name}.mp4" type="video/mp4">
    </video>
    <div class="meta">
      <div>决策次数：{len(tl)}，总步数：{res['steps']}（每决策 3 个仿真步 = 0.3s），最终路程：{res['dist_m']}m</div>
      <div>结果：{'安全（0 碰撞 / 0 出界）' if res['safe'] else ('碰撞' if res['crash'] else '出界')}</div>
      <div>动作分布：{''.join(chips)}</div>
    </div>
  </div>
  {_timeline_svg(tl, res)}
</section>"""
        )

    legend = "".join(
        f'<span class="chip" style="background:{c}">{ACTION_ZH.get(a, a)}</span>'
        for a, c in ACTION_COLORS.items()
    )
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>JevDrive 闭环测试可视化</title>
<style>
body {{ font-family: "Microsoft YaHei", sans-serif; background:#f5f6f8; color:#222; margin:0; padding:26px 5vw; }}
h1 {{ margin:0 0 6px; font-size:26px; }} h2 {{ margin:34px 0 10px; font-size:20px; }}
.sub {{ color:#666; font-size:13px; margin-bottom:18px; }}
table {{ border-collapse:collapse; width:100%; background:#fff; font-size:13px; box-shadow:0 1px 3px rgba(0,0,0,.08); }}
th, td {{ padding:8px 10px; border-bottom:1px solid #eee; text-align:left; }}
th {{ background:#eef1f5; }}
td.ok {{ color:#2e7d32; font-weight:600; }} td.bad {{ color:#c62828; font-weight:600; }}
.case {{ background:#fff; border-radius:8px; padding:16px 18px; margin:16px 0; box-shadow:0 1px 4px rgba(0,0,0,.08); }}
.case h3 {{ margin:0 0 6px; font-size:16px; }} .desc {{ color:#555; font-size:13px; margin:0 0 10px; }}
.video-wrap {{ display:flex; gap:18px; flex-wrap:wrap; align-items:flex-start; }}
video {{ width:640px; max-width:100%; border-radius:6px; background:#000; }}
.meta {{ font-size:13px; line-height:1.9; color:#333; max-width:360px; }}
.chip {{ display:inline-block; color:#fff; border-radius:4px; padding:1px 6px; margin:2px 4px 2px 0; font-size:12px; }}
.badge {{ font-size:12px; border-radius:10px; padding:1px 8px; margin-left:6px; }}
.badge.ok {{ background:#e6f4ea; color:#2e7d32; }} .badge.bad {{ background:#fdecea; color:#c62828; }}
.note {{ font-size:13px; color:#555; line-height:1.8; }}
code {{ background:#eef1f5; padding:1px 4px; border-radius:3px; }}
</style></head><body>
<h1>JevDrive 闭环测试可视化</h1>
<div class="sub">图像 + 结构化状态输入 Jev → 从离散动作候选中决策；MetaDrive 闭环每决策 3 个仿真步（0.3s）。离线报告，视频为前置相机画面叠加每步状态与所选动作。</div>

<h2>1. 最终验收结果</h2>
<table><tr><th>策略</th><th>场景</th><th>种子数</th><th>安全</th><th>碰撞种子</th><th>出界种子</th><th>平均路程(m)</th></tr>
{''.join(rows)}
</table>
<div class="note">安全 = 无碰撞且无出界。纯 Jev v4（无任何安全罩）：dev 24/24、独立 test 40/40 安全。规则专家 test_dense 在 seed 306 撞车，teacher 在未见密集场景并非完美。</div>

<h2>2. 代表性的闭环过程（相机画面 + 决策叠加 + 动作时间线）</h2>
<div class="note">图例：{legend}（条带颜色=每 0.3s 所选动作；黑线=车速）</div>
{''.join(cards)}

<h2>3. 复现方式</h2>
<div class="note">
<code>.venv\\Scripts\\python.exe loop_eval.py --policy jev --checkpoint runs/drive_sft_v4 --scenario dev --tag v5_dev</code><br>
<code>.venv\\Scripts\\python.exe loop_eval.py --policy jev --checkpoint runs/drive_sft_v4 --scenario test_dense --tag v5_test_dense</code><br>
<code>.venv\\Scripts\\python.exe make_report.py</code> 重新生成本报告与动图。
</div>
</body></html>"""
    path = os.path.join(REPORT_DIR, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


def main():
    os.makedirs(MEDIA_DIR, exist_ok=True)
    model_cache = {}
    results = {}
    for case in CASES:
        t0 = time.time()
        print("record", case["name"], flush=True)
        results[case["name"]] = record_case(case, model_cache)
        print("  done", results[case["name"]], round(time.time() - t0, 1), "s", flush=True)
        frames_dir = os.path.join(MEDIA_DIR, "frames_" + case["name"])
        shutil.rmtree(frames_dir, ignore_errors=True) if False else None
    path = build_html(results)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
