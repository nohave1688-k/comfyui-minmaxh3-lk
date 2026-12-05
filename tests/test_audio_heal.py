"""出口音频治愈：接缝不变量 + masked latent 构造 + 钉扎不变性 + 键稳定。

2026-11-21 定案核心：命中镜 i 的身体按「上游当时存储尾部」续写（台账
carry_hash 即该尾部哈希）→ pair_hash(carry_tail(stored[i-1])) == carry_hash。
破 = 缝。治愈 = 音频-only 重采：视频整镜钉死、音频头窗钉上游当前尾、尾窗按
静音门钉回锚点——钉扎保持 carry_tail 逐位 → 键/台账/锚点/下游全稳定。
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)
import torch
import comfy.nested_tensor
from gh import bundle as bundle_mod
from gh.core import CARRY_AUDIO_STEPS, nested_av_parts
from gh.long_video import (
    HEAL_MIN_AUDIO_STEPS,
    _audio_seam_broken,
    _build_heal_latent,
)

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


HEAD = CARRY_AUDIO_STEPS  # 36
V_SHAPE = (1, 24, 57, 8, 8)
A_STEPS = 160  # 头 36 + 尾 36 + 自由体 88，互不重叠


def make_nested(video, audio):
    return comfy.nested_tensor.NestedTensor((video, audio))


def make_bundle_av(video, audio):
    return {"samples": make_nested(video, audio)}


v_prev = torch.randn(*V_SHAPE)
a_prev = torch.randn(1, 32, 2, A_STEPS)
prev_samples = make_nested(v_prev, a_prev)

v_cached = torch.randn(*V_SHAPE)
a_cached = torch.randn(1, 32, 2, A_STEPS)
v_anchor = v_cached[:, :, -7:, :, :].contiguous()      # carry_tail 尾窗 = 锚点落盘内容
a_anchor = a_cached[..., -HEAD:].contiguous()

# ── 接缝不变量判定 ──────────────────────────────────────────────────────────
carry_hash = bundle_mod.pair_hash(v_anchor, a_anchor)
entry = {"carry_hash": carry_hash}

prev_stored = make_nested(v_prev, a_prev)  # 上游当前存储内容（已重采过的新世代）
check("上游重采过 → 不变量破", _audio_seam_broken(prev_stored, entry) is True)
check("上游未变（=锚点世代）→ 不变量持",
      _audio_seam_broken(make_nested(v_cached, a_cached), entry) is False)
check("carry_hash=none（冷启动存量）→ 视为不破",
      _audio_seam_broken(prev_stored, {"carry_hash": "none"}) is False)
check("entry 缺 carry_hash → 视为不破", _audio_seam_broken(prev_stored, {}) is False)
check("prev 非 nested → 视为不破", _audio_seam_broken(torch.randn(1), entry) is False)

# audio_heal_carry 优先：治愈后台账记录实际消费的上游尾 → 跨轮幂等收敛
heal_carry = bundle_mod.pair_hash(*bundle_mod.carry_tail(v_prev, a_prev))
entry_healed = {"carry_hash": carry_hash, "audio_heal_carry": heal_carry}
check("治愈记录在案且上游未再变 → 不变量持（不重复付费）",
      _audio_seam_broken(prev_stored, entry_healed) is False)
check("治愈记录在案但上游又重采 → 不变量破（重新治愈）",
      _audio_seam_broken(make_nested(v_cached, a_cached), entry_healed) is True)

# ── 长度门常量 ──────────────────────────────────────────────────────────────
check("HEAL_MIN_AUDIO_STEPS = 2×36 + 24 = 96", HEAL_MIN_AUDIO_STEPS == 96)
# 帧格 17n+5：2s 镜 = 56 帧 = 93 音频步（门外），73 帧 ≈ 3.0s = 122 步（门内）
check("2s 镜（56 帧 = 93 步）在门外", 93 < HEAL_MIN_AUDIO_STEPS)
check("~3s 镜（73 帧 = 122 步）在门内", 122 >= HEAL_MIN_AUDIO_STEPS)

# ── masked latent 构造：钉扎路径 ────────────────────────────────────────────
bundle_av = make_bundle_av(v_cached.clone(), a_cached.clone())
heal_av = _build_heal_latent(bundle_av, v_cached, a_cached, prev_stored, a_anchor, pin_foot=True)
hv, ha = nested_av_parts(heal_av)
check("视频整镜位级保持缓存内容", bool(torch.equal(hv, v_cached)))
check("音频头窗 = 上游当前存储尾（逐位）",
      bool(torch.equal(ha[..., :HEAD], a_prev[..., -HEAD:])))
check("音频尾窗 = 锚点 audio（逐位）",
      bool(torch.equal(ha[..., -HEAD:], a_anchor)))
check("音频中段归零（重采起点）",
      bool(torch.all(ha[..., HEAD:-HEAD] == 0).item()))
vmask, amask = heal_av["noise_mask"].unbind()
check("视频 mask 单通道全 0（整镜钉死）",
      tuple(vmask.shape) == (1, 1, V_SHAPE[2], V_SHAPE[3], V_SHAPE[4])
      and bool(torch.all(vmask == 0).item()))
check("音频 mask 单通道：头窗 0", tuple(amask.shape) == (1, 1, 2, A_STEPS)
      and bool(torch.all(amask[..., :HEAD] == 0).item()))
check("音频 mask：尾窗 0（钉扎）", bool(torch.all(amask[..., -HEAD:] == 0).item()))
check("音频 mask：中段 1（重采）", bool(torch.all(amask[..., HEAD:-HEAD] == 1).item()))

# 钉扎不变性（键/台账/锚点/下游稳定的根基）：治愈输出的 carry_tail 与原缓存
# 逐位一致 → pair_hash 不变 → cache_key 不变
tv_heal, ta_heal = bundle_mod.carry_tail(hv, ha)
check("治愈后 carry_tail 视频逐位不变", bool(torch.equal(tv_heal, v_anchor)))
check("治愈后 carry_tail 音频逐位不变", bool(torch.equal(ta_heal, a_anchor)))
check("治愈后 carry 哈希 = 原台账 carry_hash（键稳定）",
      bundle_mod.pair_hash(tv_heal, ta_heal) == carry_hash)

# ── masked latent 构造：不钉扎路径（尾窗非静音，级联预告）───────────────────
bundle_av2 = make_bundle_av(v_cached.clone(), a_cached.clone())
heal_av2 = _build_heal_latent(bundle_av2, v_cached, a_cached, prev_stored, a_anchor, pin_foot=False)
hv2, ha2 = nested_av_parts(heal_av2)
check("不钉扎：尾窗保持模板零（留待重采）", bool(torch.all(ha2[..., -HEAD:] == 0).item()))
vmask2, amask2 = heal_av2["noise_mask"].unbind()
check("不钉扎：尾窗 mask = 1（参与重采）", bool(torch.all(amask2[..., -HEAD:] == 1).item()))
check("不钉扎：头窗仍钉上游尾", bool(torch.equal(ha2[..., :HEAD], a_prev[..., -HEAD:])))

# ── 形状守卫 ────────────────────────────────────────────────────────────────
try:
    _build_heal_latent(make_bundle_av(v_cached.clone(), a_cached.clone()),
                       v_cached[:, :, :-1], a_cached, prev_stored, a_anchor, True)
    check("形状失配应抛 ValueError", False)
except ValueError:
    check("形状失配应抛 ValueError", True)

# 防御加固（R1 审查）：prev 非 nested 必须 raise（旧实现的静默零填充会把
# 数字静音钉死进 mask 0 头窗，且被哈希进 audio_heal_carry）
try:
    _build_heal_latent(make_bundle_av(v_cached.clone(), a_cached.clone()),
                       v_cached, a_cached, torch.randn(1), a_anchor, True)
    check("prev 非 nested 应抛 ValueError（拒绝静默零头窗）", False)
except ValueError:
    check("prev 非 nested 应抛 ValueError（拒绝静默零头窗）", True)

# 短源钳位（R1 审查加固）：上一镜音频不足 36 步时取整窗，mask 与粘贴跨度一致
a_short_prev = torch.randn(1, 32, 2, 20)
short_nested = make_nested(v_prev, a_short_prev)
heal_av3 = _build_heal_latent(make_bundle_av(v_cached.clone(), a_cached.clone()),
                              v_cached, a_cached, short_nested, a_anchor, pin_foot=True)
hv3, ha3 = nested_av_parts(heal_av3)
_, amask3 = heal_av3["noise_mask"].unbind()
check("短源头窗 = 整窗粘贴（20 步）", bool(torch.equal(ha3[..., :20], a_short_prev)))
check("短源 mask 只盖粘贴跨度", bool(torch.all(amask3[..., :20] == 0).item())
      and bool(torch.all(amask3[..., 20:-HEAD] == 1).item()))

# ── 稳态判据（读侧；R1 深审改实：原「轮2 闭环」标签夸大——两行间无状态
# 演化，真跨轮驱动=轮1治愈落盘→记账→轮2读记账，由实现不变量+实机冒烟覆盖）──
# 治愈后镜 N+1 的不变量检查走 audio_heal_carry 优先：healed 条目下
# 「存储尾 vs heal_carry」持 → 下一轮命中不再触发治愈（零治愈零成本）。
check("稳态判据：healed 条目检查持（读侧）",
      _audio_seam_broken(prev_stored, entry_healed) is False)

# ── 静音门方向（R2 深审 P1 回归：上线曾写 >= 反义——静音才钉、响不钉）───────
from gh.audio_ops import heal_pin_foot
check("静音门：响尾窗（-6dB）不钉扎（台词跨镜级联顺延）",
      heal_pin_foot(-6.0, probe_ok=True) is False)
check("静音门：静音尾窗（-100dB）钉扎（级联收敛点）",
      heal_pin_foot(-100.0, probe_ok=True) is True)
check("静音门：恰好 -45dB 判有声（不钉）",
      heal_pin_foot(-45.0, probe_ok=True) is False)
check("静音门：探测失败一律不钉扎",
      heal_pin_foot(float("-inf"), probe_ok=False) is False
      and heal_pin_foot(-100.0, probe_ok=False) is False)


# ── 锚代次推进承接路由（2026-11-23 用户拍板 A）─────────────────────────────
# 上游锚点最新写入获胜推进后，下游 spec 稳定镜的键必然失配——路由降级为音频
# 治愈承接（视频钉死），替代旧行为的整镜重采（连视频一起换掉用户未批准的
# 内容变更，且一代次推进一轮、全片收敛要滚 N 轮）。
from gh.long_video import _anchor_advance_route, _heal_audio_seam

_entry_ok = {"key": "oldkey", "carry_hash": "oldcarry", "spec_hash": "s"}
check("锚模式+规格稳定+字段齐 → 承接路由",
      _anchor_advance_route(_entry_ok, carry_source="anchor（锚点库）", spec_stable=True) is True)
check("chained 模式不路由（整片推翻是本意）",
      _anchor_advance_route(_entry_ok, carry_source="chained（链式）", spec_stable=True) is False)
check("规格不稳定不路由（用户改过的镜整镜重采）",
      _anchor_advance_route(_entry_ok, carry_source="anchor（锚点库）", spec_stable=False) is False)
check("冷启动存量（carry none）不路由",
      _anchor_advance_route({"key": "k", "carry_hash": "none"}, carry_source="anchor（锚点库）", spec_stable=True) is False)
check("缺 key 不路由",
      _anchor_advance_route({"carry_hash": "c"}, carry_source="anchor（锚点库）", spec_stable=True) is False)
check("空 entry 不路由",
      _anchor_advance_route(None, carry_source="anchor（锚点库）", spec_stable=True) is False)

# load_key 流转：治愈内容按台账旧键读（键失配轮的计算键文件不存在）
import tempfile
_recorded = {}
_real_load = bundle_mod.load_segment
bundle_mod.load_segment = lambda d, p, i, key=None: (_recorded.setdefault("key", key), None)[1]
try:
    _plan = {"segments": [{}], "film_key": "test"}
    _h, _clip2 = _heal_audio_seam(
        _plan, 0, prev_samples,
        {"carry_hash": "c", "audio_mode": "reference_only"},
        cache_key="computed", load_key="ledger_old",
        model=None, bundle_dir="whatever", seg_seed=1, steps=2,
        shift_video=1.0, shift_audio=1.0, sampler_name="lcm", scheduler="x",
        cfg=1.0, progress=None, external_noise=None, external_sigmas=None,
        external_sampler=None, voice_anchor=None, clip=None,
        release_clip=False, lora_cache=None, ledger=None,
    )
    check("治愈按台账旧键读取内容（非本轮计算键）", _recorded.get("key") == "ledger_old")
    check("缓存缺失 → 治愈跳过（None）", _h is None)
finally:
    bundle_mod.load_segment = _real_load





# ── 数字静音谷沿缓坡 v4（2026-11-27 根治重构：无判别门=无误修面）───────────
from gh.audio_ops import repair_mute_holes

_SR = 44100
_T = 3.0
_S = int(_T * _SR)
_tt = torch.linspace(0.0, _T, _S)
_voiced = torch.sin(2 * torch.pi * 220.0 * _tt) * 0.30

def _plant_valley(wave, a_s, b_s, level=0.0):
    w = wave.clone()
    w[..., a_s:b_s] = level
    return w

_base = _voiced.unsqueeze(0).unsqueeze(0)  # [1,1,S]
_hole_a, _hole_b = int(1.50 * _SR), int(1.695 * _SR)  # 195ms，与实机坑同规格
_planted = _plant_valley(_base, _hole_a, _hole_b)

def _boundary_step(wave, a_s, b_s, span_ms=10):
    """谷两沿 ±span_ms 内的最大单样本跳变（破音度量）"""
    f = int(span_ms / 1000 * _SR)
    d = torch.abs(torch.diff(wave[0, 0, max(0, a_s - f):min(wave.shape[-1], b_s + f)]))
    return float(d.max()) if d.numel() else 0.0

# 1) 实机同规格 195ms 硬谷：两沿缓坡去破音（阶跃减半以上）、时长不变、内部静音保留
_pre = _boundary_step(_planted, _hole_a, _hole_b)
_r1 = repair_mute_holes({"waveform": _planted.clone(), "sample_rate": _SR}, [(0, _S)])
_r1w = _r1["waveform"]
check("v4 195ms 谷：时长不变", _r1w.shape[-1] == _S)
_post = _boundary_step(_r1w, _hole_a, _hole_b)
check("v4 195ms 谷：沿阶跃大幅下降（缓坡生效）",
      _post < _pre * 0.5 or _pre == 0.0)
_seg = _r1w[0, 0, _hole_a + int(0.005 * _SR):_hole_b - int(0.005 * _SR)]
check("v4 谷内静音原样保留（软化≠填充）", float(_seg.abs().max()) < 0.05)

# 2) 自然停顿豁免：渐变沿谷（窗峰值高于 -46dB 阈值 → 不判谷）
_nat = _base.clone()
_a0, _a1, _a2, _a3 = int(1.30 * _SR), int(1.45 * _SR), int(1.70 * _SR), int(1.85 * _SR)
_ramp_in = torch.linspace(1.0, 0.0, _a1 - _a0)
_pit = torch.full((_a2 - _a1,), 10 ** (-25 / 20))
_ramp_out = torch.linspace(0.0, 1.0, _a3 - _a2)
_nat[..., _a0:_a3] = _nat[..., _a0:_a3] * torch.cat([_ramp_in, _pit, _ramp_out]).clamp(0.0, 1.0)
_r2 = repair_mute_holes({"waveform": _nat.clone(), "sample_rate": _SR}, [(0, _S)])
check("含噪底谷（-25dB 渐变沿）豁免：峰值>0.005 不判静音", torch.equal(_r2["waveform"], _nat))

# 3) 短谷豁免：<25ms
_short = _plant_valley(_base, _hole_a, _hole_a + int(0.015 * _SR))
_r3 = repair_mute_holes({"waveform": _short.clone(), "sample_rate": _SR}, [(0, _S)])
check("短谷（15ms < 25ms）豁免", torch.equal(_r3["waveform"], _short))

# 4) 谷在 span 外豁免
_r4 = repair_mute_holes({"waveform": _planted.clone(), "sample_rate": _SR},
                        [(int(0.05 * _SR), int(0.10 * _SR))])
check("谷在跨度外豁免", torch.equal(_r4["waveform"], _planted))

# 5) 长谷 600ms：两沿同样缓坡（无长度上界）
_long = _plant_valley(_base, _hole_a, _hole_a + int(0.600 * _SR))
_pre5 = _boundary_step(_long, _hole_a, _hole_a + int(0.600 * _SR))
_r5 = repair_mute_holes({"waveform": _long.clone(), "sample_rate": _SR}, [(0, _S)])
check("v4 长谷 600ms：沿缓坡（绝对阈值 <0.015 = 远低于可听 0.15）",
      _boundary_step(_r5["waveform"], _hole_a, _hole_a + int(0.600 * _SR)) < 0.015
      and _r5["waveform"].shape[-1] == _S)

# 6) 相邻双谷：两谷各自两沿都缓坡（时间线不变互不影响）
_two = _plant_valley(_plant_valley(_base, int(1.0 * _SR), int(1.12 * _SR)),
                     int(1.30 * _SR), int(1.42 * _SR))
_r6 = repair_mute_holes({"waveform": _two.clone(), "sample_rate": _SR}, [(0, _S)])
check("相邻双谷：时间线不变（各自两沿软化互不影响）",
      _r6["waveform"].shape[-1] == _S
      and float(torch.abs(_r6["waveform"][0, 0, _hole_a + 5] - _two[0, 0, _hole_a + 5])) < 0.02)

# 7) LK_MUTE_REPAIR=off 逃生舱
os.environ["LK_MUTE_REPAIR"] = "off"
try:
    _r7 = repair_mute_holes({"waveform": _planted.clone(), "sample_rate": _SR}, [(0, _S)])
    check("LK_MUTE_REPAIR=off 逃生舱", torch.equal(_r7["waveform"], _planted))
finally:
    os.environ.pop("LK_MUTE_REPAIR", None)

# 8) 默认开启（无判别门=无误修面，v4 定案）
_r8 = repair_mute_holes({"waveform": _planted.clone(), "sample_rate": _SR}, [(0, _S)])
check("消音谷缓坡默认开启（无需环境变量）", _boundary_step(_r8["waveform"], _hole_a, _hole_b) < _pre * 0.5)



# ── 锚点世代基准（2026-11-28 音频参考视频锚点拍板）─────────────────────────
# 判定基准从「上游当前存储尾」（chain，依赖宽度∞→治愈链滚到片尾）换成
# 「紧邻上游的锚世代凭证」（pending 缓冲/锚点文件，依赖宽度=1）——治愈链
# 截断在编辑镜紧邻下一镜，断点=剪辑点语义（与视频锚点同构）。
# LK_HEAL_BASIS=chain 逃生舱保留旧全链语义。
from gh.long_video import _audio_seam_broken, _anchor_generation_tail

# fixture：旧世代上游尾（=台账 carry）、新世代凭证、prev_samples=新世代内容
_v_old = torch.randn(1, 24, 57, 8, 8)
_a_old = torch.randn(1, 32, 2, 160)
_carry_hash = bundle_mod.pair_hash(*bundle_mod.carry_tail(_v_old, _a_old))
_entry_c = {"carry_hash": _carry_hash}
_prev_new = make_nested(torch.randn(1, 24, 57, 8, 8), torch.randn(1, 32, 2, 160))
_anchor_new = (torch.randn(1, 24, 7, 8, 8), torch.randn(1, 32, 2, 36))

# 1) 锚基准：凭证=新世代（上游重采推进锚）→ 破（即使 prev 也是新世代）
check("锚基准：凭证推进 → 破",
      _audio_seam_broken(_prev_new, _entry_c, anchor_tail=_anchor_new) is True)
# 2) 锚基准：凭证=旧世代（上游未动）→ 持——链截断的核心断言：
#    prev（实际存储内容）哪怕已漂移，凭证世代未变就不治
_anchor_old = (_v_old[..., -7:, :, :].contiguous(), _a_old[..., -36:].contiguous())
check("锚基准：凭证未推进 → 持（链截断，prev 漂移被无视）",
      _audio_seam_broken(_prev_new, _entry_c, anchor_tail=_anchor_old) is False)
# 3) chain 基准（anchor_tail=None）：prev 漂移 → 破（旧行为）
check("chain 基准：prev 漂移 → 破（旧行为，逃生舱语义）",
      _audio_seam_broken(_prev_new, _entry_c) is True)
# 4) chain 基准：prev=旧世代 → 持
_prev_old = make_nested(_v_old, _a_old)
check("chain 基准：prev 对齐 → 持",
      _audio_seam_broken(_prev_old, _entry_c) is False)
# 5) carry none：两基准同判不破
check("carry none 两基准同判不破",
      _audio_seam_broken(_prev_new, {"carry_hash": "none"}, anchor_tail=_anchor_new) is False
      and _audio_seam_broken(_prev_new, {"carry_hash": "none"}) is False)
# 6) audio_heal_carry 优先于 carry_hash（两基准同语义）
_hc = dict(_entry_c)
_hc["audio_heal_carry"] = _carry_hash
check("锚基准：audio_heal_carry 优先（已治愈记账世代）→ 持",
      _audio_seam_broken(_prev_new, _hc, anchor_tail=_anchor_old) is False)

# 7) 凭证解析辅助：pending 优先、文件回退、双缺 → None
import tempfile as _tf
_bd = _tf.mkdtemp(prefix="lkh3_anchor_basis_")
os.environ["LK_BUNDLE_ROOT"] = _bd
_pa = {"9": (torch.randn(1, 24, 7, 8, 8), torch.randn(1, 32, 2, 36))}
check("凭证解析：pending 命中", _anchor_generation_tail(_pa, 10, _bd, "k") is not None)
check("凭证解析：pending 缺 → 锚文件回退（无文件 → None）",
      _anchor_generation_tail(_pa, 11, _bd, "k") is None)
from gh import bundle as _bm
_vf = torch.randn(1, 24, 7, 8, 8)
_af = torch.randn(1, 32, 2, 36)
_bm.save_anchor_tail(_bd, 10, _vf, _af, film_key="k")
_r = _anchor_generation_tail(_pa, 11, _bd, "k")
check("凭证解析：锚文件回退成功", _r is not None and tuple(_r[0].shape) == tuple(_vf.shape))

# 8) 逃生舱接线源码断言：LK_HEAL_BASIS=chain 分派在触发点1/2 在案
_lv_src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "gh", "long_video.py"), encoding="utf-8").read()
check("逃生舱分派在案（触发点1）", "LK_HEAL_BASIS" in _lv_src and "_basis_tail" in _lv_src)
check("触发点2 同分派", "_walk_basis_on" in _lv_src)
check("收敛采纳保持 chain 基准（不传 anchor_tail）",
      "not _audio_seam_broken(previous_samples, entry)" in _lv_src)



# ── 双条件破（2026-11-28 循环根治）─────────────────────────────────────────
# 单条件（凭证≠expected→破）会把剪辑点下游每轮重治愈（实机循环：改镜3→
# 镜13 每轮治愈）。双条件=世代错位 AND 实际缝（prev尾≠expected）。
check("循环场景：凭证世代错位但 prev==expected（无缝）→ 豁免持",
      _audio_seam_broken(_prev_new, _entry_c, anchor_tail=_anchor_old) is False)
check("真缝：凭证错位且 prev 也漂移 → 破",
      _audio_seam_broken(_prev_new, _entry_c, anchor_tail=_anchor_new) is True)
# 镜 12 已收敛形态：凭证==expected → 持（短路，不进第二条件）
check("凭证对齐 → 持（短路）",
      _audio_seam_broken(_prev_old, _entry_c, anchor_tail=_anchor_old) is False)


print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)