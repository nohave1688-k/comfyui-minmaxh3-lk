"""匹配机制：plan_content_hash（计划侧内容身份）+ 逐镜失配判定。

B 剧本的分段计划不得搭配 A 剧本的一跑 latent——接力/精修逐镜比对跨度自带
plan_hash vs 当前计划，失配即受控中止。plan_hash 刻意不含采样配方（换步数/
采样器=「怎么采」变化，不触发剧本身份失配）。"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)
import torch
from gh import bundle as bundle_mod
from gh.long_video import _plan_mismatch_shots, _assemble_whole_av_latent

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


def make_plan(prompt="剧本A台词"):
    return {
        "segments": [{"duration": 5, "prompt": prompt, "length": 0, "loras": [],
                      "audio_mode": "", "first_frame": "", "last_frame": "",
                      "images": [], "videos": [], "audios": []}],
        "media_hashes": {"1": "abc"},
        "film_prompt": "全片提示词",
        "width": 480, "height": 832,
        "latent_continue": True, "audio_mode": "native",
        "ref_image_size": "match",
    }

# ── plan_content_hash：稳定性与敏感性 ──────────────────────────────────────
p = make_plan()
h1 = bundle_mod.plan_content_hash(p, 0, 1000, 0)
check("同输入 → 哈希稳定", bundle_mod.plan_content_hash(p, 0, 1000, 0) == h1)
p2 = make_plan("剧本B台词")
check("prompt 变（换剧本）→ 哈希变",
      bundle_mod.plan_content_hash(p2, 0, 1000, 0) != h1)
p3 = make_plan()
p3["segments"][0]["duration"] = 8
check("时长变 → 哈希变", bundle_mod.plan_content_hash(p3, 0, 1000, 0) != h1)
p4 = make_plan()
p4["film_prompt"] = "外壳改了"
check("外壳（film_prompt）变 → 哈希变", bundle_mod.plan_content_hash(p4, 0, 1000, 0) != h1)
p5 = make_plan()
p5["media_hashes"] = {"1": "换了参考图"}
check("媒体内容 hash 变 → 哈希变", bundle_mod.plan_content_hash(p5, 0, 1000, 0) != h1)
check("基种子变 → 哈希变", bundle_mod.plan_content_hash(p, 0, 2000, 0) != h1)
check("take 变（抽卡）→ 哈希变", bundle_mod.plan_content_hash(p, 0, 1000, 2) != h1)
check("哈希为 16 hex 短格式", len(h1) == 16)
# 载荷字段逐键变异（R1-C F10：重构误删载荷键必须被抓住）
for _k, _v in (("loras", [{"name": "x"}]), ("audio_mode", "lock_source"),
               ("first_frame", "a.png"), ("length", 999),
               ("images", ["x.png"]), ("videos", ["v.mp4"]), ("audios", ["a.wav"])):
    _pv = make_plan()
    _pv["segments"][0][_k] = _v
    check(f"载荷字段 {_k} 变 → 哈希变", bundle_mod.plan_content_hash(_pv, 0, 1000, 0) != h1)
for _k, _v in (("width", 512), ("height", 864), ("latent_continue", False),
               ("audio_mode", "reference_only"), ("ref_image_size", "1024")):
    _pv = make_plan()
    _pv[_k] = _v
    check(f"film 字段 {_k} 变 → 哈希变", bundle_mod.plan_content_hash(_pv, 0, 1000, 0) != h1)
# 采样配方不在函数签名里 = 结构性不含（换步数/采样器不触发失配——剧本身份跨配方稳定）
_pv = make_plan()
_pv["steps"] = 99
_pv["sampler_name"] = "euler"
check("加采样配方字段 → 哈希不变（剧本身份跨配方稳定）",
      bundle_mod.plan_content_hash(_pv, 0, 1000, 0) == h1)

# ── note_segment 记账字段 ───────────────────────────────────────────────────
m = {}
bundle_mod.note_segment(m, "first", 0, key="k", spec_hash="s", carry_hash="c",
                        seed=1000, rehash=0, plan_hash=h1)
check("note_segment 写入 plan_hash", m["first"]["0"].get("plan_hash") == h1)
m2 = {}
bundle_mod.note_segment(m2, "first", 0, key="k", spec_hash="s", carry_hash="c", seed=1)
check("未传 plan_hash → 字段缺席（legacy 形状）", "plan_hash" not in m2["first"]["0"])

# ── _plan_mismatch_shots：判定矩阵 ─────────────────────────────────────────
ledger = {"0": {"seed": 1000, "rehash": 0}}
spans_ok = [{"segment": 1, "plan_hash": h1}]
spans_stale = [{"segment": 1, "plan_hash": "deadbeef" * 2}]
spans_legacy = [{"segment": 1}]  # 无 plan_hash = legacy

mm, legacy = _plan_mismatch_shots(p, spans_ok, ledger)
check("计划一致 → 不失配", mm == [] and legacy == [])
mm, legacy = _plan_mismatch_shots(p2, spans_ok, ledger)
check("计划改（剧本B）+ 旧内容 → 失配并列出镜号", mm == [1] and legacy == [])
mm, legacy = _plan_mismatch_shots(p, spans_legacy, ledger)
check("legacy 条目 → 列镜号跳过（不误报）", mm == [] and legacy == [1])
mm, legacy = _plan_mismatch_shots(p, [], ledger)
check("空跨度 → 空结果", mm == [] and legacy == [])

# ledger 缺 seed → 无法重建剧本身份，按 legacy 跳过（宁漏判不误报）
mm, legacy = _plan_mismatch_shots(p, spans_ok, {})
check("台账缺 seed → legacy 跳过（不按 0 误报）", mm == [] and legacy == [1])

# 镜号越界当前计划 → legacy（R1-A P3-7：跨束/手工陈旧布局不裸崩）
mm, legacy = _plan_mismatch_shots(p, [{"segment": 2, "plan_hash": h1}], ledger)
check("镜号越界 → legacy 跳过（不裸崩）", mm == [] and legacy == [2])

# 换配方不触发失配（剧本身份跨配方，闸门级行为断言）
check("换配方不触发失配", _plan_mismatch_shots(_pv, spans_ok, ledger) == ([], []))

# ── 装配盖章：collected 的 plan_hash 印进 layout entries ───────────────────
collected = [{
    "segment": 1, "video": torch.zeros(1, 4, 6, 4, 4), "audio": torch.zeros(1, 4, 20),
    "video_mask": None, "audio_mask": None, "cropped": False, "_head_kept": False,
    "plan_hash": h1,
}]
out = _assemble_whole_av_latent(collected, "native", True, 0, 0, plan=make_plan())
check("装配 layout entries 带 plan_hash",
      out["lk_layout"]["segments"][0].get("plan_hash") == h1)
collected[0].pop("plan_hash")
out2 = _assemble_whole_av_latent(collected, "native", True, 0, 0, plan=make_plan())
check("无 plan_hash 的条目不盖章（legacy 形状）",
      "plan_hash" not in out2["lk_layout"]["segments"][0])

# ── 精修闸门（源码级钉死 + 分派纯函数执行级矩阵，R1-C F1 2026-11-27：
# 本块曾被 print/exit 隔成死代码——P0 绑定序守卫形同虚设）──────────────────
_lv = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "gh", "long_video.py"), encoding="utf-8").read()
check("精修闸门存在（legacy 默认拒绝）",
      "cannot be proven to match the current segment plan" in _lv and "LK_PLAN_MATCH" in _lv)
check("逃生舱 LK_PLAN_MATCH=loose 在案",
      'in ("loose", "off", "skip")' in _lv)
check("接力源头闸门在案（同款失配中止）",
      "_plan_mismatch_error(_mm, \"first-pass relay\")" in _lv)


# ── 绑定顺序守卫（P0 事故存证）：_plan_hash 计算引用 seg_seed_base——曾插在
# 解绑之前 → UnboundLocalError 一跑即崩。py_compile 只验语法不验绑定序，用
# 源码行序守卫钉死（行级断言 crude 但恰好钉住这一类「插在绑定前」事故）。──
_lv = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "gh", "long_video.py"), encoding="utf-8").read()
_bind = _lv.find("seg_seed_base, seg_seed = _seg_seed_for(seed, index, seed_policy, _rehash_take)")
_use = _lv.find("_plan_hash = bundle_mod.plan_content_hash(plan, index, seg_seed_base")
check("runner：plan_hash 计算在 seg_seed_base 解绑之后（UnboundLocalError 守卫）",
      0 < _bind < _use)
check("闸门分派已抽纯函数（可测化，R1-A P3-10）", "def _plan_gate_decision(" in _lv)

# ── _plan_gate_decision：分派矩阵（执行级）─────────────────────────────────
from gh.long_video import _plan_gate_decision

regen, notes, fatal = _plan_gate_decision([1], [], "", arm="second-pass refine")
check("分派 auto：失配 → 并入再生（接管日志由 runner 打）",
      regen == {1} and fatal is None and not notes)
regen, notes, fatal = _plan_gate_decision([], [3], "", arm="second-pass refine")
check("分派 auto：legacy → 并入再生（P1-1：不再被失配存在短路）",
      regen == {3} and fatal is None and bool(notes))
regen, notes, fatal = _plan_gate_decision([1, 2], [3], "", arm="second-pass refine")
check("分派 auto：失配 ∪ legacy 全再生", regen == {1, 2, 3} and fatal is None)
regen, notes, fatal = _plan_gate_decision([1], [], "strict", arm="second-pass refine")
check("分派 strict：失配 → 受控中止", regen == set() and fatal is not None and "OLD PLAN" in fatal)
regen, notes, fatal = _plan_gate_decision([], [3], "strict", arm="second-pass refine")
check("分派 strict：legacy → 受控中止", fatal is not None and "OLD LEDGER" in fatal)
regen, notes, fatal = _plan_gate_decision([1], [3], "loose", arm="second-pass refine")
check("分派 loose：全放行 + 双告警", regen == set() and fatal is None and len(notes) == 2)
regen, notes, fatal = _plan_gate_decision([], [], "", arm="second-pass refine")
check("分派：干净台零动作", regen == set() and fatal is None and not notes)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
