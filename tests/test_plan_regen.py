"""计划自适应再生：三档分派、再生窗标记、回放音频源、provenance 更新。

二采本质是生成（denoise 0.40 = 六成保留四成重画）——失配窗不再一票拒绝，
默认 auto 档就地满噪再生（全网格 + 音频再生，与普通精修同算力只换起点），
使二采成为「任何代次 latent + 当前计划 → 当前计划成片」的自适应生成器。
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)
import torch
from gh import bundle as bundle_mod

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


LV = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "gh", "long_video.py"), encoding="utf-8").read()

# ── 匹配闸门/再生调度（源码级钉 + R1-B P0 回归守卫，2026-11-27 重写）──────
# 旧版把分派缺陷的形状钉成契约（源码子串断言全绿而特性死透）——重写为
# 「分派矩阵执行级测试（在 test_plan_match.py 的 _plan_gate_decision 矩阵）」
# +「P0 回归源序守卫」+「关键行为存在钉」。
check("闸门分派抽纯函数（R1-A P3-10 可测化）",
      "def _plan_gate_decision(" in LV and "_plan_gate_decision(" in LV)
check("精修闸门接线纯函数 + range 收窄（R1-A P2-4）",
      "entries[start:end + 1], _first_ledger)" in LV)
check("cache-off 跳闸（R1-A P1-2：无台账不硬死）",
      "no ledger to verify content identity" in LV)
check("auto：失配/legacy → 并入再生（分派纯函数内，R1-A P1-1）",
      "regen |= set(mismatch_shots)" in LV and "regen |= set(legacy_shots)" in LV)
check("strict：受控中止文本在案", "cannot be proven to match the current segment plan" in LV)
check("逃生舱令牌表精确钉（R1-C F11：不再依赖日志文案子串）",
      'in ("loose", "off", "skip")' in LV)
# （原「identity 捷径在 regen 时跳过」钉已随恒等捷径删除而移除，2026-12-04
# ——捷径不可达后该保护空转；regen 窗与普通窗统一走 native_tail 调度。）
check("外接调度 → regen 降级告警", "cannot be regenerated from full noise" in LV and "_regen_shots = set()" in LV)
check("全网格再生调度在案（simple/base_steps 满噪入场）",
      "_regen_sigmas = comfy.samplers.calculate_sigmas(" in LV)
check("再生窗调度覆写（sample 调用处 + Δ统计口径）",
      "_regen_sigmas if is_regen else external_sigmas" in LV)
check("再生窗 keep 合成跳过（采样音频=当前剧本，不合成旧输入）",
      'if audio_policy == "keep" and not is_regen:' in LV)
# P0 回归守卫（R1-B 2026-11-27）：接线态捕获必须先于内接调度块，且再生降级
# 判接线态——旧守卫测覆写后的 external_sigmas（恒真）→ 再生整簇死代码。
_wired = LV.find("_sigmas_user_wired = external_sigmas is not None")
_sched = LV.find("if external_sigmas is None:")
_disp = LV.find("if _sigmas_user_wired:")
check("P0 回归：接线态捕获先于内接调度块", 0 < _wired < _sched)
check("P0 回归：再生降级判接线态（非覆写后变量）", 0 < _wired < _disp)
check("再生窗 carry 头（诊断档 none 优先，R1-B P3）",
      'if is_regen and carry_source != "none" and previous_samples is not None:' in LV)
check("lock_source 再生窗音频 latent 修正（R1-B P2 修复：当前 mux 源替换非 carry 区）",
      "def _regen_lock_source_window_audio(" in LV
      and "_regen_lock_source_window_audio(" in LV
      and "audio_mask[..., :carry_a] = 0.0" in LV)
check("修正不可用回落告警（mux 缺席/编码失败）",
      "regen-window audio fix unavailable" in LV)
check("缓存条目 regen 标记回放取缓存音频（不合成旧输入）",
      'cached_a["audio"] if was_regen' in LV and 'cached["audio"] if was_regen' in LV)
check("provenance 与闸门权威同口径（台账种子基+闸门画布，R1-B P2）",
      "_gate_canvas" in LV and '_ph_plan["width"], _ph_plan["height"] = _gate_canvas' in LV)
# （原「identity 透传 plan_hash」钉已随恒等捷径删除而移除，2026-12-04：该
# 捷径触发条件含 absolute_linear，控件删除后不可达=死代码；普通窗的
# plan_hash provenance 由出口 _out_ph_by_shot 回落链继续承担，语义无损。）
check("普通窗 plan_hash provenance 回落链在场（原 identity 钉的语义继承）",
      'elif _e.get("plan_hash"):' in LV)

# ── note_segment regen 字段 ────────────────────────────────────────────────
m = {}
bundle_mod.note_segment(m, "second", 3, key="k", spec_hash="s", carry_hash="c",
                        seed=1, rehash=0, regen=1)
check("regen=1 记入台账条目", m["second"]["3"].get("regen") == 1)
m2 = {}
bundle_mod.note_segment(m2, "second", 3, key="k", spec_hash="s", carry_hash="c", seed=1)
check("普通窗 regen 字段缺席（零负担）", "regen" not in m2["second"]["3"])

# ── lock_source 再生窗音频修正 helper（R1-B P2 修复，执行级）───────────────
from gh.long_video import _regen_lock_source_window_audio

class _FakeAudioVAE:
    audio_sample_rate = 32000
    def encode(self, wf):
        # wf [1, S, C]（movedim 后）；步数∝时长（确定性 fake）
        return torch.ones(1, 8, 2, max(2, int(wf.shape[1] / 80))) * 0.5

class _BoomAudioVAE(_FakeAudioVAE):
    def encode(self, wf):
        raise RuntimeError("编码炸了")

_W = torch.zeros(1, 8, 2, 200)   # 窗音频 [B,C,stereo,T]：carry 头 4 步零 + 身体零
_out = _regen_lock_source_window_audio(_FakeAudioVAE(),
                                       {"waveform": torch.ones(1, 2, 32000 * 10), "sample_rate": 32000},
                                       _W, carry_a=4)
check("lock 修正：时长不变", _out.shape[-1] == 200)
check("lock 修正：carry 头原样保留", torch.equal(_out[..., :4], _W[..., :4]))
check("lock 修正：非 carry 区替换为当前源编码", float(_out[..., 4:].mean()) > 0.4)
check("lock 修正：编码失败 → None（回落 mask-0）",
      _regen_lock_source_window_audio(_BoomAudioVAE(),
                                      {"waveform": torch.ones(1, 2, 32000 * 10), "sample_rate": 32000},
                                      _W, carry_a=4) is None)
_out0 = _regen_lock_source_window_audio(_FakeAudioVAE(),
                                        {"waveform": torch.ones(1, 2, 32000 * 10), "sample_rate": 32000},
                                        _W, carry_a=0)
check("lock 修正：carry_a=0 → 整窗替换", float(_out0.mean()) > 0.4)

# （回放音频选择语义已由 runner 冒烟与 keep 指纹执行级测试承载；原「纯逻辑
# 镜像」块是测试本地的常量三元式——语言语义自证，零生产代码参与，R1-C F4 删。）
print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
