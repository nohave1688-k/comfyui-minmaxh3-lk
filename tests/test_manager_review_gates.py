"""Manager PR #3478 重审安全门钉（2026-12-05）。

ltdrdata 重审三条：①bundle_dir 路径门下沉（Segment Plan/layout 的
bundle_dir 可被 /prompt 注入任意路径，此前仅 resolve_bundle 有包含检查，
下游 manifest 读写/段缓存/锚点/放大块/帧缓存/条件化缓存/GC 照单全收）；
②Shot 视频名路径门（仅有存在性检查→任意文件读，Composer 逐字节落盘 temp
后 core /view 可服务）；③UI 英文默认化（另案处理）。本文件钉①②。

行为级：guarded_bundle_dir 对束根外/UNC/上跳/空一律 None，16 个触盘
helper 注入路径=miss/跳过；媒体文件名门对绝对路径/上跳/盘符拒绝、
[temp]/[output] 注记按各自托管根放行。源码级：守卫接线计数。
"""
import os, sys, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, _REPO)
sys.path.insert(0, COMFY)
os.environ.pop("LK_BUNDLE_ROOT", None)

import torch
from gh import bundle as bd
from gh import nodes as gh_nodes

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

root = bd._default_bundle_root()

# ── ① guarded_bundle_dir 行为 ─────────────────────────────────
check("合法：束根子目录通过并返回 realpath",
      (bd.guarded_bundle_dir(os.path.join(root, "abc")) or "").lower()
      == os.path.realpath(os.path.join(root, "abc")).lower())
check("拒绝：束根外绝对路径", bd.guarded_bundle_dir(r"C:\Windows\temp") is None)
check("拒绝：.. 上跳", bd.guarded_bundle_dir(os.path.join(root, "..", "escape")) is None)
check("拒绝：UNC 网络路径", bd.guarded_bundle_dir(r"\\host\share\x") is None)
check("拒绝：空路径", bd.guarded_bundle_dir("") is None and bd.guarded_bundle_dir(None) is None)
check("拒绝：用户主目录", bd.guarded_bundle_dir(os.path.join(os.path.expanduser("~"), "x")) is None)

# ── ② helper 接线：注入路径 = miss / 跳过 ────────────────────
BAD = r"C:\Windows\temp"
check("load_manifest → None", bd.load_manifest(BAD) is None)
check("save_manifest → 跳过", bd.save_manifest(BAD, {"v": 1}) is None)
check("is_bundle → False", bd.is_bundle(BAD) is False)
check("load_segment → None", bd.load_segment(BAD, "second", 0, key="k") is None)
check("save_segment → False", bd.save_segment(BAD, "second", 0, None, None, key="k") is False)
check("has_segment → False", bd.has_segment(BAD, "second", 0, key="k") is False)
check("load_anchor_tail → None", bd.load_anchor_tail(BAD, 0, film_key="k") is None)
check("save_anchor_tail → False", bd.save_anchor_tail(BAD, 0, None, None, film_key="k") is False)
check("load_upscale_chunk → None", bd.load_upscale_chunk(BAD, 0, "k") is None)
check("save_upscale_chunk → False", bd.save_upscale_chunk(BAD, 0, "k", None) is False)
check("load_frame_cache → None", bd.load_frame_cache(BAD, 0, "k") is None)
check("save_frame_cache → False", bd.save_frame_cache(BAD, 0, "k", None) is False)
check("gc_frame_cache → 0", bd.gc_frame_cache(BAD) == 0)
check("load_cond_cache → None", bd.load_cond_cache(BAD, 0, "k") is None)
check("save_cond_cache → False", bd.save_cond_cache(BAD, 0, "k", {}) is False)
check("gc_cond_cache → 0", bd.gc_cond_cache(BAD) == 0)
check("sweep 豁免路径门在场", "guarded_bundle_dir(active_dir)" in
      open(os.path.join(_REPO, "gh", "bundle.py"), encoding="utf-8").read())

# ── ③ 媒体文件名门行为 ───────────────────────────────────────
check("媒体门：绝对路径拒绝", gh_nodes._guard_media_file_path(r"C:\Windows\win.ini") is None)
check("媒体门：.. 上跳拒绝", gh_nodes._guard_media_file_path("a/../../win.ini") is None)
check("媒体门：UNC 拒绝", gh_nodes._guard_media_file_path(r"\\host\share\v.mp4") is None)
check("媒体门：盘符相对形式拒绝", gh_nodes._guard_media_file_path("C:x.mp4") is None)
check("媒体门：不存在的 input 名拒绝",
      gh_nodes._guard_media_file_path("definitely_missing_lk_test.mp4") is None)

# ── ④ 源码钉：接线计数与守卫在场 ─────────────────────────────
bsrc = open(os.path.join(_REPO, "gh", "bundle.py"), encoding="utf-8").read()
nsrc = open(os.path.join(_REPO, "gh", "nodes.py"), encoding="utf-8").read()
check("守卫函数定义在场", "def guarded_bundle_dir(bundle_dir)" in bsrc)
check("bundle.py 接线 16 处（15 bundle_dir + 1 path）",
      bsrc.count("= guarded_bundle_dir(bundle_dir)") == 15
      and bsrc.count("= guarded_bundle_dir(path)") == 1)
check("nodes.py 三个消费点全走媒体门",
      nsrc.count("_guard_media_file_path(") >= 4)  # 1 定义 + 3 调用

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
