"""Fetch JevAny source from GitHub raw (skipping heavy docs/site folders)."""
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(ROOT, "JevAny")
SKIP_TOP = {"docs", "site", "results", "promo", ".github"}
SKIP_PREFIX = ("jevany/demos/", "jevany/static/")


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "fetch-script"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch(blob):
    path = blob["path"]
    dst = os.path.join(DST, path.replace("/", os.sep))
    if os.path.exists(dst) and os.path.getsize(dst) == blob.get("size", -1):
        return path, "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = "https://fastly.jsdelivr.net/gh/SimpleJev/JevAny@main/" + urllib.request.quote(path)
    last = None
    for _ in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fetch-script"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            with open(dst, "wb") as f:
                f.write(data)
            return path, f"ok {len(data)}"
        except Exception as e:  # noqa: BLE001
            last = e
    return path, f"FAIL {last}"


def main():
    tree = get_json("https://api.github.com/repos/SimpleJev/JevAny/git/trees/main?recursive=1")["tree"]
    blobs = [
        b for b in tree
        if b["type"] == "blob"
        and (b["path"].split("/")[0] not in SKIP_TOP)
        and not b["path"].startswith(SKIP_PREFIX)
    ]
    print(f"files to fetch: {len(blobs)}")
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(fetch, b) for b in blobs]
        for i, fut in enumerate(as_completed(futs), 1):
            p, st = fut.result()
            if st.startswith("FAIL"):
                fail += 1
                print("FAIL", p, st, flush=True)
            else:
                ok += 1
            if i % 100 == 0:
                print(f"progress {i}/{len(blobs)}", flush=True)
    print("done ok=", ok, "fail=", fail)


if __name__ == "__main__":
    main()
