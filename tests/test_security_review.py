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

# 深审加固样例（2026-12-04）：scheme 钉 https + 经典混淆向量逐个钉守
c = _normalize_config({"provider": "openai", "api_url": "http://api.openai.com/v1"})
check("白名单主机走明文 http → 回落（Bearer key 不裸奔）",
      c["api_url"].startswith("https://api.openai.com") and c["api_url"] != "http://api.openai.com/v1")
c = _normalize_config({"provider": "openai", "api_url": "https://api.openai.com@evil.com/v1"})
check("userinfo 混淆（@evil.com）→ 回落", "evil" not in c["api_url"])
c = _normalize_config({"provider": "openai", "api_url": "https://api.openai.com.evil.com/v1"})
check("后缀伪装子域 → 回落", "evil" not in c["api_url"])
c = _normalize_config({"provider": "openai", "api_url": "https://api.openai.com.:8443/v1"})
check("尾点+任意端口 → 回落（fail-closed）", "8443" not in c["api_url"])
c = _normalize_config({"provider": "openai", "api_url": "ftp://api.openai.com/x"})
check("非 https scheme → 回落", c["api_url"].startswith("https://"))
c = _normalize_config({"provider": "openai", "api_url": "https://api.openai.com:8443/v1"})
check("白名单主机 https 非默认端口 → 回落（端口钉 443）",
      "8443" not in c["api_url"] and c["api_url"].startswith("https://api.openai.com"))

# ── ①b LK_PROMPT_API_HOSTS 知情逃生口（2026-12-04 用户拍板）──────────
_orig_env = os.environ.get("LK_PROMPT_API_HOSTS")
os.environ["LK_PROMPT_API_HOSTS"] = "localhost, 192.168.1.10;my-gateway.home.lan"
try:
    c = _normalize_config({"provider": "openai", "api_url": "http://localhost:8188/v1"})
    check("逃生口：自建明文 http 端点放行（scheme/端口钉解除）",
          c["api_url"] == "http://localhost:8188/v1")
    c = _normalize_config({"provider": "openai", "api_url": "https://192.168.1.10:8443/v1"})
    check("逃生口：https 任意端口自建端点放行",
          c["api_url"] == "https://192.168.1.10:8443/v1")
    c = _normalize_config({"provider": "openai", "api_url": "http://my-gateway.home.lan/api"})
    check("逃生口：分隔符解析（空白/分号）正常放行",
          c["api_url"] == "http://my-gateway.home.lan/api")
    c = _normalize_config({"provider": "openai", "api_url": "http://evil.com/x"})
    check("逃生口：未加白主机仍回落", "evil" not in c["api_url"])
    c = _normalize_config({"provider": "openai", "api_url": "http://localhost.evil.com/x"})
    check("逃生口：后缀伪装不命中（精确主机名匹配）", "evil" not in c["api_url"])
    os.environ["LK_PROMPT_API_HOSTS"] = "localhost, http://evil.com, bad@token, x:8188"
    c = _normalize_config({"provider": "openai", "api_url": "http://evil.com/x"})
    check("逃生口：带 scheme/userinfo/端口的 token 不认（防书写歧义）",
          "evil" not in c["api_url"])
    c = _normalize_config({"provider": "openai", "api_url": "ftp://localhost/f"})
    check("逃生口：非 http/https scheme 仍拒", c["api_url"].startswith("https://api.openai.com"))
finally:
    if _orig_env is None:
        os.environ.pop("LK_PROMPT_API_HOSTS", None)
    else:
        os.environ["LK_PROMPT_API_HOSTS"] = _orig_env
check("逃生口：env 还原后 localhost 回到回落态",
      "localhost" not in _normalize_config(
          {"provider": "openai", "api_url": "http://localhost:8188/v1"})["api_url"])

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
        except ValueError:
            # 只认 ValueError（字符串门在碰文件系统之前抛）——若门被删，
            # 这些坏值会以 FileNotFoundError 形态漏过，守卫必须红。
            check(f"拒绝 {bad!r}", True)
        except FileNotFoundError:
            check(f"拒绝 {bad!r}（字符串门未拦，落到 FS 层）", False)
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

# ── ④ LK_BUNDLE_ROOT 逃生舱（2026-12-04 深审修复钉守）：重定位根必须被
# 包含检查认账（composer 与 resolve_bundle 同一事实源）——曾各写一份导致
# 跨盘重定位后 ValueError → 缓存静默全关。
tmp_reloc = tempfile.mkdtemp(prefix="lk_sec_reloc_")
orig_env = os.environ.get("LK_BUNDLE_ROOT")
orig_out2 = folder_paths.get_output_directory
folder_paths.get_output_directory = lambda: tmp_out
os.environ["LK_BUNDLE_ROOT"] = tmp_reloc
try:
    check("env 根生效（单一事实源）",
          _default_bundle_root() == os.path.abspath(tmp_reloc))
    made = resolve_bundle(os.path.join(tmp_reloc, "filmcd34"), {"a": 1})
    check("env 根下建束不再被默认根包含检查拒绝", made is not None)
    made2 = resolve_bundle(os.path.join(tmp_out, "LK_H3_projects", "filmcd34"), {"a": 1})
    check("默认根下路径在 env 根重定位后被拒（env 是唯一根）", made2 is None)
finally:
    if orig_env is None:
        os.environ.pop("LK_BUNDLE_ROOT", None)
    else:
        os.environ["LK_BUNDLE_ROOT"] = orig_env
    folder_paths.get_output_directory = orig_out2

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
