# -*- coding: utf-8 -*-
"""观感修复执行器（2026-11-28 用户委托）：镜18 哑光悬崖修复。

用法（内置 aki python 运行）：
  probe   : 抽卡表=18, range 18-18, 锚=开（用户默认）→ 提交+等待+报告输出 mp4
  down    : 抽卡表=19-24, range 19-24 → 下游从新好尾收敛重采
前提：ComfyUI 在 127.0.0.1:8188 且队列空闲；工作流基线=MiniMaxH3_00173_workflow.png
（用户最后一次运行的序列化状态，仅改 range/抽卡表/锚三处）。
"""
import json
import sys
import time
import urllib.request

PNG = r"F:/ComfyUI-aki-v3.2/ComfyUI/output/LK_H3/MiniMaxH3_00173_workflow.png"
REFINED_PNG = (r"F:/ComfyUI-aki-v3.2/ComfyUI/output/LK_H3/"
               r"MiniMaxH3_审片_1_2_3_4_5_等22镜_00001_workflow.png")
BASE = "http://127.0.0.1:8188"
CID = "lk-look-fix"


def load_prompt(path=PNG):
    from PIL import Image
    img = Image.open(path)
    return json.loads(img.info["prompt"])


def submit_and_wait(prompt, tag, timeout_s=900):
    req = urllib.request.Request(
        BASE + "/prompt",
        data=json.dumps({"prompt": prompt, "client_id": CID}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        pid = json.loads(r.read())["prompt_id"]
    print(f"[{tag}] submitted prompt_id={pid}", flush=True)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time.sleep(15)
        with urllib.request.urlopen(f"{BASE}/history/{pid}", timeout=30) as r:
            hist = json.loads(r.read())
        if pid not in hist:
            print(f"[{tag}] queued/running… {int(time.time()-t0)}s", flush=True)
            continue
        entry = hist[pid]
        status = (entry.get("status") or {})
        print(f"[{tag}] finished in {int(time.time()-t0)}s "
              f"status={status.get('status_str')} "
              f"completed={status.get('completed')}", flush=True)
        if status.get("status_str") == "error":
            for m in (status.get("messages") or []):
                print("  msg:", json.dumps(m, ensure_ascii=False)[:300])
        # 输出产物
        for nid, out in (entry.get("outputs") or {}).items():
            for key in ("gifs", "images", "videos"):
                for it in out.get(key) or []:
                    print(f"  output node {nid}: {key} {it.get('filename')} "
                          f"sub={it.get('subfolder')}", flush=True)
        return pid, entry
    raise TimeoutError(f"[{tag}] {timeout_s}s 未完成")


SHOT18_MATERIAL = ("A chest-up close-up. Warm stage key light on him; his tan leather bomber "
                   "jacket reads glossy with strong specular sheen on the shoulders and sleeves. ")

def patch_shot18_material(p):
    """镜18 舞台段材质锚定（最小侵入：只加一句光比+材质句，其余原文保留）。
    只改本轮提交的 matrix_json——用户 UI/文档状态不动，定稿文本另行交付。"""
    mj = json.loads(p["16"]["inputs"]["matrix_json"])
    shots = mj["shots"]
    old = shots[17]["prompt"]
    assert old.startswith("[Shot 1] A chest-up close-up."), "镜18 原文形状变了，拒绝盲改"
    new = SHOT18_MATERIAL + old[len("[Shot 1] A chest-up close-up. "):]
    shots[17]["prompt"] = new
    p["16"]["inputs"]["matrix_json"] = json.dumps(mj, ensure_ascii=False)
    print("[probe2] shot18 prompt 编辑后：", new[:200], flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "probe"
    p = load_prompt(REFINED_PNG if mode in ("refine18", "matte24", "full") else PNG)
    if mode == "probe":
        p["12"]["inputs"]["range_start"] = 18
        p["12"]["inputs"]["range_end"] = 18
        p["12"]["inputs"]["sharpness_anchor"] = True  # 恢复用户默认（tooltip 建议开）
        p["18"]["inputs"]["shot_selection"] = "18"
    elif mode == "probe2":
        patch_shot18_material(p)
        p["12"]["inputs"]["range_start"] = 18
        p["12"]["inputs"]["range_end"] = 18
        p["12"]["inputs"]["sharpness_anchor"] = True
        p["18"]["inputs"]["shot_selection"] = "18"
    elif mode == "down":
        p["12"]["inputs"]["range_start"] = 19
        p["12"]["inputs"]["range_end"] = 24
        p["12"]["inputs"]["sharpness_anchor"] = True
        p["18"]["inputs"]["shot_selection"] = "19-24"
    elif mode in ("matte24", "full"):
        # 精修链整段/全片出片：移植当前状态 + 材质词补丁（镜18 台账一致性）。
        draft = load_prompt(PNG)
        p["16"]["inputs"]["matrix_json"] = draft["16"]["inputs"]["matrix_json"]
        p["17"]["inputs"]["import_state"] = draft["17"]["inputs"]["import_state"]
        patch_shot18_material(p)
        p["12"]["inputs"]["megapixels"] = 0.55
        p["12"]["inputs"]["sharpness_anchor"] = True
        p["12"]["inputs"]["range_start"], p["12"]["inputs"]["range_end"] = (
            (18, 24) if mode == "matte24" else (1, 24))
        p["23"]["inputs"]["scale_by"] = 1.3
        # 成片交付走全片解码（继承的审片工作流是审片档——只出重跑镜片段）
        p["11"]["inputs"]["decode_scope"] = "全片解码（默认）"
        assert p["9"]["class_type"] == "LKH3RefineSegments"
        assert p["23"]["class_type"] == "LKH3AVLearnedUpscale"
    else:
        raise SystemExit(f"unknown mode {mode}")
    timeout = {"matte24": 2700, "full": 5400}.get(mode, 900)
    submit_and_wait(p, mode, timeout_s=timeout)


if __name__ == "__main__":
    main()
