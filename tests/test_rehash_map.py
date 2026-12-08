# -*- coding: utf-8 -*-
"""单镜抽卡（独立节点）：模式解析 + spec 载荷字节兼容 + 种子推导（CPU-only）。

契约：初稿=take 0（载荷与旧版逐字节同构 → 本特性升级对存量缓存零失效）；
定格当前=台账最近 take（缓存命中）；抽卡=台账+1（每轮自动新 take，跨轮记忆
走项目束台账，用户不管理任何数字）。
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import bundle as bundle_mod
from gh.audio_ops import _slice_review_latent
from gh.bundle import _spec_payload
import comfy.cli_args
import tempfile
from gh.long_video import (_carry_backtrack_start, _parse_shot_selection,
                           _resolve_rehash_takes, _seg_seed_for)

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

def mk_plan(rehash_map=None):
    return {
        "segments": [{"duration": 5, "prompt": "p", "length": 124,
                      "loras": [], "audio_mode": "reference_only"} for _ in range(2)],
        "rehash_map": dict(rehash_map or {}),
        "width": 608, "height": 1056,
        "latent_continue": True, "audio_mode": "reference_only",
        "ref_image_size": "match",
    }

# ── 1) 模式解析（抽卡/定格/初稿）──
# 台账 fixture = 生产形状：0 基键（note_segment 的 str(index)）；镜 7 = 键 "6"。
# （R1 深审 P1 回归：旧 fixture 用 1 基台账键，掩盖了键位错位 bug。）
plan = mk_plan({"7": 2})            # 抽卡（in_map 键=1 基镜号）
_resolve_rehash_takes(plan, {"6": {"rehash": 3}})
check("抽卡 = 台账最近 take + 1（0基台账×1基表）", plan["rehash_map"]["7"] == 4)
check("解析置幂等标记", plan.get("rehash_resolved") is True)
_resolve_rehash_takes(plan, {"6": {"rehash": 99}})
check("幂等：重复解析不推进 take", plan["rehash_map"]["7"] == 4)

plan2 = mk_plan({"7": 1})           # 定格当前
_resolve_rehash_takes(plan2, {"6": {"rehash": 3}})
check("定格当前 = 台账最近 take（缓存命中它）", plan2["rehash_map"]["7"] == 3)

plan3 = mk_plan({"7": 0})           # 初稿
_resolve_rehash_takes(plan3, {"6": {"rehash": 3}})
check("初稿 = take 0（回到原版）", plan3["rehash_map"]["7"] == 0)

plan4 = mk_plan({"7": 2})           # 无台账首次抽卡
_resolve_rehash_takes(plan4, {})
check("无台账抽卡 = take 1", plan4["rehash_map"]["7"] == 1)

# ── 2) spec 载荷：take 0 与旧版逐字节同构（升级零缓存失效）──
plan0 = mk_plan({})
p0 = _spec_payload(plan0, 0, 123, {"steps": 6}, "first")
old_style = {
    "pass": "first",
    "segment": {"duration": 5, "prompt": "p", "length": 124, "loras": [],
                "audio_mode": "reference_only",
                "first_frame": None, "last_frame": None,
                "images": None, "videos": None, "audios": None},
    "media": None,
    "seed": 123,
    "film": {"width": 608, "height": 1056, "latent_continue": True,
             "audio_mode": "reference_only", "ref_image_size": "match"},
    "sampling": {"steps": 6},
}
check("take 0 载荷与旧版逐字节同构（升级零失效）", p0 == old_style)

planT = mk_plan({"1": 2})           # 抽卡（镜 1）
_resolve_rehash_takes(planT, {"0": {"rehash": 0}})   # 台账 0 基：镜 1 = 键 "0"
check("解析后 take=1", planT["rehash_map"]["1"] == 1)
pT = _spec_payload(planT, 0, 123, {"steps": 6}, "first")
check("take≥1 载荷带 rehash 字段", pT.get("rehash") == 1)
h0 = bundle_mod.spec_hash(mk_plan({}), 0, 123, {"steps": 6}, bundle_mod.PASS_FIRST)
hT = bundle_mod.spec_hash(planT, 0, 123, {"steps": 6}, bundle_mod.PASS_FIRST)
check("take 1 与 take 0 键不同（换代该镜）", h0 != hT)
# 跨镜隔离性（R1 深审修正：旧断言 f(x)==f(x) 恒真）——planT 已解析（含镜 1
# take 1），镜 2 的载荷/键必须与无 rehash 的基线 plan 逐字节一致。
h2T = bundle_mod.spec_hash(planT, 1, 123, {"steps": 6}, bundle_mod.PASS_FIRST)
h2b = bundle_mod.spec_hash(mk_plan({}), 1, 123, {"steps": 6}, bundle_mod.PASS_FIRST)
check("镜 1 抽卡不影响镜 2 键（真隔离断言）", h2T == h2b)

# ── 3) 种子推导：基种子进台账、采样种子带 take 偏移 ──
b, s = _seg_seed_for(1000, 0, "fixed", 0)
check("take 0：采样种子=基种子", b == 1000 and s == 1000)
b, s = _seg_seed_for(1000, 0, "fixed", 1)
check("take 1：基种子不变、采样种子偏移", b == 1000 and s == 1000 + 7919)
b, s = _seg_seed_for(1000, 3, "index", 2)
check("index 策略：基种子含镜偏移、采样种子再加 take", b == 1003 and s == 1003 + 2 * 7919)
b, s = _seg_seed_for(1000, 0, "fixed", 3)
check("take 3 与 take 1 是不同骰子", s != 1000 + 7919)

# ── 4) 镜号表解析（单个与区间混合）──
check("基本：单个+区间", _parse_shot_selection("7,12,14-20") ==
      [7, 12, 14, 15, 16, 17, 18, 19, 20])
check("中英文逗号/连字符混用", _parse_shot_selection("7，12，14－20") ==
      [7, 12, 14, 15, 16, 17, 18, 19, 20])
check("空白容忍 + 交叠去重", _parse_shot_selection(" 7 , 7-9 ") == [7, 8, 9])
check("越界裁剪并告警", _parse_shot_selection("14-20", 18) == [14, 15, 16, 17, 18])
check("空表", _parse_shot_selection("") == [] and _parse_shot_selection("  ") == [])
for bad in ("abc", "20-14", "0", "7:1"):
    raised = None
    try:
        _parse_shot_selection(bad)
    except ValueError as exc:
        raised = exc
    check(f"非法项拒绝：{bad!r}", raised is not None)

# ── 5) 静默解析（重跑镜号表：留空/非法/越界统统静默）──
check("静默：留空", _parse_shot_selection("", 28, strict=False) == [])
check("静默：非法数字跳过", _parse_shot_selection("7, abc, 12", 28, strict=False) == [7, 12])
check("静默：越界裁剪", _parse_shot_selection("7, 99", 28, strict=False) == [7])
check("静默：全无效 = 空表", _parse_shot_selection("abc, 99", 28, strict=False) == [])
# 词法归一（R1 深审：与前端徽标 lkParseShotSelectionLoose 同一套词法——
# 分号/en-em 破折号/波浪线/全角数字归一；区间不换向；n<1 忽略）
check("静默：分号+破折号+波浪线", _parse_shot_selection("7;12，14–20，18～20", 28, strict=False) ==
      [7, 12, 14, 15, 16, 17, 18, 19, 20])
check("静默：全角数字归一", _parse_shot_selection("７，１４－２０", 28, strict=False) ==
      [7, 14, 15, 16, 17, 18, 19, 20])
check("静默：区间不换向（20-14 忽略，非 14-20）", _parse_shot_selection("20-14", 28, strict=False) == [])
check("静默：0 忽略（徽标同规不亮）", _parse_shot_selection("0", 28, strict=False) == [])
_raised = None
try:
    _parse_shot_selection("abc", 28)
except ValueError:
    _raised = True
check("严格模式抛 ValueError（其他调用方保底）", _raised is True)

# ── 6) 装配盖 rehashed 章（审片节点自动发现重跑镜）──
import torch as _t
from gh.long_video import _assemble_whole_av_latent
plan6 = {"rehash_map": {"1": 1, "2": 0, "3": 2}}
collected6 = [
    {"segment": i + 1, "video": _t.zeros(1, 4, 6, 4, 4), "audio": _t.zeros(1, 4, 20),
     "video_mask": None, "audio_mask": None, "cropped": True, "_head_kept": False}
    for i in range(2)
]
out6 = _assemble_whole_av_latent(collected6, "native", True, 0, 1, plan=plan6)
# level-3 兜底补 ∩ 装配镜滤（R1-审片 P2-3）：take>0 的镜 3 不在装配范围（只
# 装配了 1-2）→ 出局，不再进章（旧断言 [1,3] 会把越界镜拖进审片切片）。
check("装配盖章 rehashed = take>0 ∩ 装配镜", out6["lk_layout"]["rehashed"] == [1])

# ── 7) 审片切片：跨度/顺序/首镜裁头 ──
import comfy.nested_tensor as _nt
V = _t.arange(12).view(1, 1, 12, 1, 1).expand(1, 4, 12, 4, 4).contiguous()   # token 序号可辨
A = _t.arange(60).view(1, 1, 1, 60).expand(1, 32, 2, 60).contiguous()
av = {"samples": _nt.NestedTensor((V, A)),
      "lk_layout": {"range": {"start": 1},
                    "segments": [
                        {"segment": 1, "video_offset": 0, "video_tokens": 6,
                         "audio_offset": 0, "audio_steps": 30},
                        {"segment": 2, "video_offset": 6, "video_tokens": 6,
                         "audio_offset": 30, "audio_steps": 30},
                    ],
                    "head_trim": {"video_frames": 4, "audio_steps": 8}},
      "gh_h3_audio_mode": "native"}
rv, served = _slice_review_latent(av, [2, 1])   # 乱序输入 → 自然顺序输出
check("审片切片 served 自然顺序", served == [1, 2])
rvv, rva = rv["samples"].unbind()
# 头裁剪不在 latent 域做（head_trim 是像素帧单位）——跨度全长保留，head_trim
# 带进审片 layout，由委托的 AV 解码按像素域裁（与正式解码同路径）。
check("切片跨度 = 首全长+次全长（latent 域不裁）", tuple(rvv.shape) == (1, 4, 12, 4, 4) and tuple(rva.shape) == (1, 32, 2, 60))
check("首镜整窗保留（token 0-5）", bool((rvv[0, 0, :6, 0, 0] == _t.arange(0, 6)).all()))
check("次镜跨度正确（token 6-11）", bool((rvv[0, 0, 6:, 0, 0] == _t.arange(6, 12)).all()))
check("head_trim 带进审片 layout（首 segment 在列）", rv["lk_layout"].get("head_trim") == {"video_frames": 4, "audio_steps": 8})
check("审片模式字段透传", rv["gh_h3_audio_mode"] == "native")
# 首 segment 不在列 → 不带 head_trim（无需裁）
rv2, served2 = _slice_review_latent(av, [2])
check("首 segment 不在列 → 审片 layout 不带 head_trim", rv2["lk_layout"].get("head_trim") is None and served2 == [2])

# ── 8) 跨队列指纹：rehash 节点每队列必重执行（M1）──
from gh.nodes import MiniMaxH3ShotRehashGH as _rehash_cls
_fp1 = _rehash_cls.fingerprint_inputs()
_fp2 = _rehash_cls.fingerprint_inputs()
check("fingerprint 返回 NaN（NaN ≠ NaN → 每队列重执行）", _fp1 != _fp2 and _fp1 != _fp1)

# ── 9) 回溯/走查种子口径（M2）：take>0 上游镜不得恒失配 ──
plan9 = mk_plan({})
base9 = 12345
seed9 = 999
# 台账：镜 1（take 1）+ 镜 2（take 0），spec 按【各自含偏移的种子】计算
led9 = {}
for k, take in ((0, 1), (1, 0)):
    s = base9  # fixed 策略 base 不随镜变
    s_seed = s + take * 7919
    led9[str(k)] = {"spec_hash": bundle_mod.spec_hash(plan9, k, s_seed, {"steps": 6}, bundle_mod.PASS_FIRST),
                    "rehash": take, "key": "k" + str(k), "seed": s}
start9 = _carry_backtrack_start(led9, 1, plan9, base9, "fixed", {"steps": 6})
check("回溯种子口径：take>0 上游新鲜（不再过度回溯）", start9 == 1)

# ── 10) S2 巨区间：物化前钳制 ──
big = _parse_shot_selection("1-999999999", 28)
check("巨区间钳制（≤count 且瞬时完成）", len(big) == 28 and big[0] == 1 and big[-1] == 28)

# ── 11) S1 refine-only：抽卡模式不推进 take ──
plan11 = mk_plan({"7": 2})
led11 = {"6": {"rehash": 3}}        # 台账 0 基：镜 7 = 键 "6"
_resolve_rehash_takes(plan11, led11, allow_advance=False)
check("refine-only：抽卡模式维持台账 take（不与过审草稿分叉）", plan11["rehash_map"]["7"] == 3)
plan12 = mk_plan({"7": 2})
_resolve_rehash_takes(plan12, led11)  # 一跑臂：正常推进
check("一跑臂：抽卡推进 take+1", plan12["rehash_map"]["7"] == 4)

# ── 12) 出表镜兜底（复审 #2）：清空重跑表不回退初稿、回溯不过度扩大 ──
# 台账构建 = 生产顺序：note_segment 收到的 plan 是【已解析】的（1 基键、
# spec 含 rehash 字段）。旧 fixture 用未解析 plan 构台账 → 双重自洽假象。
_b9 = 4242
led_c = {}
for k, take in ((0, 2), (1, 0)):   # 镜 1 曾抽卡到 take 2，镜 2 初稿
    plan_led = mk_plan({})
    plan_led["rehash_map"] = {str(k + 1): take}   # 已解析形状（1 基）
    s_seed = _b9 + take * 7919
    led_c[str(k)] = {
        "spec_hash": bundle_mod.spec_hash(plan_led, k, s_seed,
                                          {"steps": 6}, bundle_mod.PASS_FIRST),
        "rehash": take, "key": "c" + str(k), "seed": _b9,
    }
plan_c = mk_plan({})   # 重跑镜号表已清空（用户以为"不再抽卡"）
_resolve_rehash_takes(plan_c, led_c)
check("出表镜沿用台账 take（清空表 ≠ 回退初稿；键=1基镜号）", plan_c["rehash_map"]["1"] == 2)
check("未抽卡镜保持 take 0", plan_c["rehash_map"]["2"] == 0)
# spec 一致性（真链）：清空表+解析后，镜 1（索引0）的 spec 与台账 spec
# （take 2 写出）逐字节一致——载荷读取（str(index+1)）与解析输出同域。
h_resolved = bundle_mod.spec_hash(plan_c, 0, _b9 + 2 * 7919, {"steps": 6}, bundle_mod.PASS_FIRST)
check("清空表后 spec 与台账 spec 一致（不再恒失配）", h_resolved == led_c["0"]["spec_hash"])
# 回溯：take>0 的上游镜按同口径比对 → 新鲜 → 不过度回溯
start_c = _carry_backtrack_start(led_c, 1, plan_c, _b9, "fixed", {"steps": 6})
check("回溯不过度扩大（take>0 上游判新鲜）", start_c == 1)

# ── 15) 生产键位回归（R1 深审 P1）：抽卡跨轮推进、两域不串门 ──
plan15 = mk_plan({"2": 2})                            # 镜 2 抽卡（1 基镜号）
_resolve_rehash_takes(plan15, {"1": {"rehash": 1}})   # 台账 0 基：镜 2 = 键 "1"
check("生产键位：抽卡=本镜台账+1（邻镜不串门）", plan15["rehash_map"]["2"] == 2)
plan15b = mk_plan({"2": 2})
_resolve_rehash_takes(plan15b, {"1": {"rehash": 2}})  # 上一轮已记 take 2
check("生产键位：第二轮抽卡推进 take 3（不卡死 take 1）", plan15b["rehash_map"]["2"] == 3)
plan15c = mk_plan({})
_resolve_rehash_takes(plan15c, {"0": {"rehash": 5}})
check("出表镜兜底键 1 基化（下游 str(index+1) 读回）", plan15c["rehash_map"]["1"] == 5)

# ── 13) 审片切片：所选镜全部无跨度 → (None, [])（节点回落全片，不崩）──
av13 = {"samples": _nt.NestedTensor((V, A)), "lk_layout": {"range": {"start": 1}, "segments": [
    {"segment": 1, "video_offset": 0, "video_tokens": 6, "audio_offset": 0, "audio_steps": 30}]}}
r13, s13 = _slice_review_latent(av13, [99])
check("全部无跨度 → (None, [])（节点告警回落全片）", r13 is None and s13 == [])

# ── 14) aimdo 恢复异常分型补全（import 期绝不炸）──
import comfy.cli_args  # noqa: F401  (NameError 修复:下方用 comfy.cli_args.args)
orig_flag = None
import gh.long_video as _lv
orig_flag = _lv._AIMDO_DEGRADED
orig_compiler = comfy.cli_args.args.disable_comfy_compiler
try:
    with tempfile.TemporaryDirectory() as d:
        mp = os.path.join(d, "marker.json")
        _lv._aimdo_degrade_marker_path = lambda: mp
        _lv._AIMDO_DEGRADED = False
        comfy.cli_args.args.disable_comfy_compiler = False
        # 非 dict JSON（如 123）
        with open(mp, "w", encoding="utf-8") as fh:
            fh.write("123")
        _lv._restore_aimdo_degradation()
        check("非 dict JSON：不炸、不沿用降级", _lv._AIMDO_DEGRADED is False)
        # UnicodeDecodeError（二进制垃圾）
        with open(mp, "wb") as fh:
            fh.write(b"\xff\xfe\x00binary")
        _lv._AIMDO_DEGRADED = False
        _lv._restore_aimdo_degradation()
        check("二进制垃圾：不炸、不沿用降级", _lv._AIMDO_DEGRADED is False)
        # 版本变化分支的 remove 失败：不炸（内部分型兜底）
        import gh.bundle as _bmod
        _real_remove = os.remove
        def _raising_remove(path):
            raise OSError("mocked lock")
        os.remove = _raising_remove
        try:
            data = {"aimdo_version": "old", "comfyui_version": "old", "degraded_at": "x"}
            json.dump(data, open(mp, "w", encoding="utf-8"))
            _lv._AIMDO_DEGRADED = False
            comfy.cli_args.args.disable_comfy_compiler = False
            _lv._restore_aimdo_degradation()
            check("版本变化分支 remove 失败：不炸 import", _lv._AIMDO_DEGRADED is False)
        finally:
            os.remove = _real_remove
finally:
    _lv._AIMDO_DEGRADED = orig_flag
    comfy.cli_args.args.disable_comfy_compiler = orig_compiler
    if getattr(_lv._aimdo_degrade_marker_path, "__module__", None) == __name__:
        del _lv._aimdo_degrade_marker_path

# ---------------------------------------------------------------- 默认档防呆（2026-11-22 用户拍板）
# 默认模式翻转 抽卡→定格：残留镜号表在新默认下零成本零惊变（残留表全命中），
# 抽卡成为显式选择。mode 不进 spec（rehash 数字才进）——翻默认零缓存换代。
# 源码级断言（沿 test_conditioning_gates 惯例）：default 必须是 _REHASH_MODES
# 的定格键，且 value 字符串三键原样（locales 显示层依赖这些串）。
import gh.nodes as _nodes

_modes = _nodes._REHASH_MODES
check('三模式英文键原样（2026-12-04 i18n）',
      list(_modes.keys()) == ['Reroll (new take every run)', 'Freeze current take', 'Original take (revert)'])
check('旧中文三键进 LEGACY 兼容表（存量画布零失效）',
      getattr(_nodes, '_REHASH_MODES_LEGACY', {})
      == {'抽卡（每轮自动新 take）': 2, '定格当前 take': 1, '初稿（回到原版）': 0})
check('新表不含中文键（下拉列表全英文）',
      not any(any('\u4e00' <= ch <= '\u9fff' for ch in k) for k in _modes))
_src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'gh', 'nodes.py'),
            encoding='utf-8').read()
check('schema 默认 = Freeze current take', 'default="Freeze current take"' in _src)
check('旧默认串（中英）都不再出现在 schema default',
      'default="抽卡（每轮自动新 take）"' not in _src
      and 'default="Reroll (new take every run)"' not in _src)
check('消费者识别旧中文模式值（LEGACY 回退在位）',
      '_REHASH_MODES_LEGACY.get(mode)' in _src)
check('docstring 已记默认档定案', 'Default = freeze' in _src)


# ── 抽卡轮治愈顺延（2026-11-23 用户拍板候选1）───────────────────────────────
# 抽卡轮（表非空+抽卡模式）盖 heal_defer：下游零成本（承接路由服务旧内容+
# 单边界硬切），治愈压制；锁版轮（表清/定格/初稿）不盖章 → 治愈恢复，承接+
# 治愈一轮收敛全片无缝。承接路由与治愈开关解耦（defer 轮路由照常服务旧内容）。
def _run_rehash(selection, mode, plan=None):
    _p = plan or {"segments": [{} for _ in range(4)], "range": {"start": 1, "end": 4}}
    out = _nodes.MiniMaxH3ShotRehashGH.execute(segments=_p, shot_selection=selection, mode=mode)
    r = getattr(out, "result", _p)
    if isinstance(r, tuple):
        r = r[0] if r else _p
    return r if isinstance(r, dict) else _p

_g = _run_rehash("2", "抽卡（每轮自动新 take）")
check("抽卡轮盖章 heal_defer", bool(_g.get("heal_defer")) is True)
_d = _run_rehash("2", "定格当前 take")
check("定格轮不盖章", bool(_d.get("heal_defer")) is False)
_c = _run_rehash("", "抽卡（每轮自动新 take）")
check("空表抽卡轮不盖章（收敛语义）", bool(_c.get("heal_defer")) is False)
_d0 = _run_rehash("2", "初稿（回到原版）")
check("初稿轮不盖章", bool(_d0.get("heal_defer")) is False)

_lv_src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "gh", "long_video.py"), encoding="utf-8").read()
check("runner 压制门存在（heal_defer 压制 audio_seam_heal）",
      "if heal_defer and audio_seam_heal:" in _lv_src)
check("承接路由已与治愈开关解耦（路由条件无 audio_seam_heal）",
      "if (cache_on and not hit and latent_continue" in _lv_src)
check("承接路由带 cache_on 门（R1-承接降级 P0：entry/_spec_stable 仅 cache 域定义）",
      "if (cache_on and not hit and latent_continue" in _lv_src)
check("治愈恢复指引日志在案", "run one round to converge the whole film seamlessly" in _lv_src)


print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
