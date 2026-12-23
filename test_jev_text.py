import json
import os
import time

os.environ.setdefault("JEVANY_BASE_LOAD_PATH", r"d:\models\jev-drive\models\Qwen3.5-4B")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from jevany import Choice, JevModel

ADAPTER = r"d:\models\jev-drive\models\JevAny-Qwen3.5-4B-LoRA"

t0 = time.time()
model = JevModel.from_pretrained(ADAPTER, device="cuda", dtype="bf16")
print("loaded in", round(time.time() - t0, 1), "s", flush=True)
print(json.dumps(model.describe(), ensure_ascii=False, indent=1)[:1500], flush=True)

t1 = time.time()
res = model.system_one(
    state="前车距离 30 米，本车车速 60 km/h，限速 60 km/h，车道前方 80 米有红灯。",
    questions={
        "action": Choice(
            instructions="此刻最合适的操作是？",
            criteria={
                "accelerate": "踩油门加速",
                "keep": "保持车速继续行驶",
                "brake": "踩刹车减速停车",
            },
        )
    },
)
print("first call", round(time.time() - t1, 2), "s", flush=True)
print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)

t2 = time.time()
res2 = model.system_one(
    state="前方 200 米无车，限速 80 km/h，本车 60 km/h，绿灯。",
    questions={
        "action": Choice(
            instructions="此刻最合适的操作是？",
            criteria={
                "accelerate": "踩油门加速",
                "keep": "保持车速继续行驶",
                "brake": "踩刹车减速停车",
            },
        )
    },
)
print("second call", round(time.time() - t2, 2), "s", flush=True)
print(json.dumps(res2, ensure_ascii=False), flush=True)
