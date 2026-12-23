"""Local JevAny 4B loader with a PIL image patch for ROCm torchvision (no libPNG)."""
import os

BASE_DIR = r"d:\models\jev-drive\models"
BASE_MODEL = os.path.join(BASE_DIR, "Qwen3.5-4B")
ADAPTER = os.path.join(BASE_DIR, "JevAny-Qwen3.5-4B-LoRA")

os.environ.setdefault("JEVANY_BASE_LOAD_PATH", BASE_MODEL)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from PIL import Image  # noqa: E402
from jevany import Choice, JevModel  # noqa: E402
from jevany.backbones import QwenVisionAdapter  # noqa: E402


def _process_media(self, processor, media, text):
    prefix, images = [], []
    for item in media:
        if item["type"] != "image":
            raise ValueError("only image media is supported by this local patch")
        prefix.append(processor.vision_start_token + processor.image_token + processor.vision_end_token)
        with Image.open(item["uri"]) as im:
            images.append(im.convert("RGB"))
    budgets = {"shortest_edge": 32 * 32, "longest_edge": max(128 * 128, (512 * 512) // len(images))}
    return processor(text=["".join(prefix) + text], images=images, size=budgets, return_tensors="pt")


QwenVisionAdapter.process_media = _process_media

INSTRUCTION = "你正在驾驶一辆汽车。请根据前视路况图像和车辆状态，选择此刻最安全、最合适的操作。"


def load_model(adapter=ADAPTER, dtype="bf16", device="cuda"):
    return JevModel.from_pretrained(adapter, device=device, dtype=dtype)


def build_request(state_text, image_path, options, instruction=INSTRUCTION):
    """options: list of (key, description)."""
    return {
        "state": instruction + "\n车辆状态：" + state_text,
        "media": [{"type": "image", "uri": image_path}],
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "此刻最合适的操作是？",
                "criteria": {k: v for k, v in options},
            }
        },
    }
