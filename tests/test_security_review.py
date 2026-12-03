"""Manager PR #3478 安全审查修复守卫（2026-12-04）。

ltdrdata 2026-11-13 审查意见 #1-#4 的回归钉：
① api_url SSRF 门——请求体 URL 只允许内置服务商主机，否则回落 provider 预设；
② _resolve_input_file 路径门——UNC/盘符/绝对路径/.. 全拒，解析后 realpath+
   commonpath 钉死 input 目录；
③ resolve_bundle 路径门——UNC/盘符/绝对路径/上跳拒绝，束根外拒绝（makedirs
   与缓存清扫绝不指向任意目录）。
"""
import os, sys, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, _REPO)
sys.path.insert(0, COMFY)

import folder_paths  # noqa: E402
from gh.prompt_optimizer import (  # noqa: E402
    _normalize_config, _ALLOWED_API_HOSTS, _resolve_input_file)
from gh.bundle import resolve_bundle, _default_bundle_root  # noqa: E402

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


# ── ① api_url SSRF 门 ────────────────────────────────────────────────
check("白名单非空（内置服务商主机全部在列）", len(_ALLOWED_API_HOSTS) >= 6)
c = _normalize_config({"provider": "runninghub",
                       "api_url": "http://169.254.169.254/latest/meta-data"})
check("云元数据内网地址被回落到 provider 预设",
      "169.254" not in c["api_url"] and c["api_url"].startswith("https://"))
c = _normalize_config({"provider": "runninghub",
                       "api_url": "http://localhost:8188/lk/x"})
check("本机端口被回落", "localhost" not in c["api_url"] and "127.0.0.1" not in c["api_url"])
c = _normalize_config({"provider": "runninghub",
                       "api_url": "https://www.runninghub.ai/openapi/v2"})
check("白名单内服务商主机放行", c["api_url"] == "https://www.runninghub.ai/openapi/v2")
c = _normalize_config({"provider": "openai"})
check("不传 api_url → provider 内置端点", c["api_url"].startswith("https://api.openai.com"))

# ── ② _resolve_input_file 路径门 ─────────────────────────────────────
tmp_in = tempfile.mkdtemp(prefix="lk_sec_input_")
orig_input = folder_paths.get_input_directory
folder_paths.get_input_directory = lambda: tmp_in
try:
    for bad in ("\\\\evil\\share\\video.mp4", "//evil/share/video.mp4", "C:\\secret.mp4",
                "..\\..\\secret.mp4", "../../etc/passwd", os.path.abspath("x.mp4")):
        try:
            _resolve_input_file(bad)
            check(f"拒绝 {bad!r}", False)
        except (ValueError, FileNotFoundError):
            check(f"拒绝 {bad!r}", True)
    probe = os.path.join(tmp_in, "ok.mp4")
    open(probe, "wb").close()
    got = _resolve_input_file("ok.mp4")
    check("input 目录内相对名正常解析", str(got) == str(os.path.realpath(probe)))
    try:
        _resolve_input_file("不存在.mp4")
        check("不存在的文件报 FileNotFoundError", False)
    except FileNotFoundError:
        check("不存在的文件报 FileNotFoundError", True)
finally:
    folder_paths.get_input_directory = orig_input

# ── ③ resolve_bundle 路径门 ──────────────────────────────────────────
tmp_out = tempfile.mkdtemp(prefix="lk_sec_out_")
orig_out = folder_paths.get_output_directory
folder_paths.get_output_directory = lambda: tmp_out
try:
    for bad in ("\\\\evil\\share\\x", "//evil/share/x", "C:\\Users\\x",
                "..\\..\\escape", "../../escape"):
        try:
            made = resolve_bundle(bad, {"a": 1})
            check(f"拒绝 project_dir {bad!r}", made is None and not os.path.exists(bad))
        except (OSError, ValueError):
            check(f"拒绝 project_dir {bad!r}", True)
    root = _default_bundle_root()
    made = resolve_bundle(os.path.join(tmp_out, "LK_H3_projects", "filmab12"), {"a": 1})
    check("束根下绝对子目录正常建束", made is not None and str(made["dir"]).startswith(str(root)))
finally:
    folder_paths.get_output_directory = orig_out

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
