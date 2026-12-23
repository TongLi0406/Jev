import json
import os
import time

os.environ.setdefault("JEVANY_BASE_LOAD_PATH", r"d:\models\jev-drive\models\Qwen3.5-4B")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from jevany import JevModel

# ROCm torchvision build has no libPNG, so pass PIL images instead of file paths to the HF processor.
from PIL import Image as _PILImage
from jevany.backbones import QwenVisionAdapter


def _process_media(self, processor, media, text):
    prefix, images = [], []
    for item in media:
        if item["type"] != "image":
            raise ValueError("only image media is patched here")
        prefix.append(processor.vision_start_token + processor.image_token + processor.vision_end_token)
        with _PILImage.open(item["uri"]) as im:
            images.append(im.convert("RGB"))
    kwargs = {"return_tensors": "pt"}
    budgets = {"shortest_edge": 32 * 32, "longest_edge": max(128 * 128, (512 * 512) // len(images))}
    return processor(text=["".join(prefix) + text], images=images, size=budgets, **kwargs)


QwenVisionAdapter.process_media = _process_media

ADAPTER = r"d:\models\jev-drive\models\JevAny-Qwen3.5-4B-LoRA"
IMG = r"d:\models\jev-drive\out\smoke_frame.png"

model = JevModel.from_pretrained(ADAPTER, device="cuda", dtype="bf16")
print("describe:", json.dumps(model.describe().get("capabilities", {}), ensure_ascii=False), flush=True)

req = {
    "state": (
        "你正在驾驶一辆汽车。当前车速 25 km/h；所在车道 2/3；距本车道中心横向偏差 +0.12 m；"
        "导航路径点在前方 42.0 m、横向 +0.3 m（偏转 +0.4°）。"
        "请根据前视路况图像和车辆状态，选择此刻最安全、最合适的操作。"
    ),
    "media": [{"type": "image", "uri": IMG}],
    "questions": {
        "action": {
            "type": "choice",
            "instructions": "此刻最合适的操作是？",
            "criteria": {
                "keep_lane": "保持当前车道，维持车速",
                "accelerate": "保持当前车道，踩油门加速",
                "coast": "保持当前车道，松开油门滑行减速",
                "brake": "保持当前车道，踩刹车减速",
                "nudge_left": "向左小幅转动方向盘，保持车速（轻微左偏）",
                "nudge_right": "向右小幅转动方向盘，保持车速（轻微右偏）",
                "change_left": "向左打方向变道到左侧车道",
                "change_right": "向右打方向变道到右侧车道",
            },
        }
    },
}

for i in range(3):
    t = time.time()
    res = model(req)
    dt = time.time() - t
    ans = res["answers"]["action"]
    print(f"call {i}: {dt:.2f}s latency_ms={res.get('latency_ms')} choice={ans['choice']} conf={ans['confidence']:.3f}", flush=True)
    print("  probs:", {k: round(v, 3) for k, v in ans["probabilities"].items()}, flush=True)
    print("  usage:", res.get("usage"), flush=True)
