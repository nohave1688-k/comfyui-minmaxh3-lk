"""pi-H3（pi_flow 档）接入钉：调度数值钉 + piFlow 对等 + 适配器应用 + 源码钉。

pi-H3 1.5 = pi-Flow v2 少步蒸馏适配器（LoRA 形态）+ 固定调度（raw t 均匀格、
末步减半 0.5）。接入原则（2026-12-08 用户定案）：LK 是作者包，做包内原生兼容，
零 piFlow 依赖（本机装了 piFlow 只用于对等测试，skipif 兜底）。

钉五层：
①piflow_sigmas 数值钉（4 步 shift-12 = [1.0, 60/62, 0.9, 2/3, 0]，尾 0）；
②与 piFlow get_piflow_schedule 逐位对等（纯函数，零 comfy 依赖，skipif 兜底）；
③适配器：判别不误路由风格 LoRA、set/LoRA 半拆分、键映射与 piFlow 逐键对等、
dwd_*/量化键明确报错；
④精修内接 pi_flow 网格截尾 + 载荷实值 + 冻结常量原样（与
test_refine_schedule_pinning 共存）；
⑤schema 尾插 scheduler combo（旧画布缺位=默认值）。
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
PIFLOW = r"F:/ComfyUI-aki-v3.2/ComfyUI/custom_nodes/ComfyUI-piFlow"
sys.path.insert(0, REPO)
sys.path.insert(0, COMFY)

import torch
import comfy.utils

from gh.sampling import (
    DEFAULT_SCHEDULER_NAME,
    PI_FLOW_FINAL_STEP_SIZE_SCALE,
    PI_FLOW_SCHEDULER_NAME,
    SCHEDULER_OPTIONS,
    _scheduler_sigmas,
    native_flow_sigmas,
    piflow_sigmas,
    shift_sigma,
)
from gh import adapter as adapter_mod

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


# ── ① 调度数值钉 ─────────────────────────────────────────────
sig4 = piflow_sigmas(4, 12.0)
check("4 步档长度 = steps+1（尾 0 在场）", sig4.shape == (5,))
check("4 步 shift-12 数值 [1.0, 60/62, 0.9, 2/3, 0]",
      torch.allclose(sig4, torch.tensor([1.0, 60 / 62, 0.9, 2.0 / 3.0, 0.0]), atol=1e-6))
check("首锚恒满噪 σ=1.0（满噪入场语义）", float(sig4[0]) == 1.0)
check("尾锚恒 σ=0", float(sig4[-1]) == 0.0)
sig2 = piflow_sigmas(2, 12.0)
check("2 步 shift-12 数值 [1.0, 12/14, 0]", torch.allclose(
    sig2, torch.tensor([1.0, 12.0 / 14.0, 0.0]), atol=1e-6))
check("raw 终点收缩 = s/(n-1+s) = 1/7（shift=1 直通看格点）",
      abs(float(piflow_sigmas(4, 1.0)[-2]) - 1.0 / 7.0) < 1e-6)
check("4/2 截尾 = 适配器训练子轨迹 [0.9, 2/3, 0]",
      torch.allclose(sig4[2:], torch.tensor([0.9, 2.0 / 3.0, 0.0]), atol=1e-6))
check("shift=1 无扭曲（raw t 直通）", torch.allclose(
    piflow_sigmas(4, 1.0), torch.tensor([1.0, 5 / 7, 3 / 7, 1 / 7, 0.0]), atol=1e-6))
check("steps 下限钳 2", piflow_sigmas(1, 12.0).shape == (3,))
check("与 native_flow 网格族不同（换键语义）",
      not torch.allclose(piflow_sigmas(4, 12.0), native_flow_sigmas(4, 12.0)))
check("_scheduler_sigmas pi_flow 分支（免 model_sampling）",
      torch.allclose(_scheduler_sigmas(None, PI_FLOW_SCHEDULER_NAME, 4, 12.0), sig4, atol=1e-6))
check("SCHEDULER_OPTIONS 含 pi_flow（schema 可选）",
      PI_FLOW_SCHEDULER_NAME in SCHEDULER_OPTIONS)
check("末步减半常量 = 0.5（v1.5 两档共用）", PI_FLOW_FINAL_STEP_SIZE_SCALE == 0.5)

# ── ② piFlow 对等（skipif 兜底：纯函数，零 comfy 依赖）────────
def _piflow_ref():
    path = os.path.join(PIFLOW, "piflow_scheduler.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("piflow_scheduler_parity", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:
        return None
    return mod


class _StubSampling:
    """percent_to_sigma(p) = warp(1-p)，warp 与 shift_sigma 代数恒等。"""

    @staticmethod
    def percent_to_sigma(percent):
        if percent <= 0:
            return 1.0
        if percent >= 1:
            return 0.0
        t = 1.0 - percent
        return 12.0 * t / (1.0 + 11.0 * t)


_ref = _piflow_ref()
if _ref is None:
    print("  skip  piFlow 对等（包未安装/加载失败）")
else:
    ref4 = _ref.get_piflow_schedule(_StubSampling(), 4, 0.0, 1.0, 0.5)
    ref2 = _ref.get_piflow_schedule(_StubSampling(), 2, 0.0, 1.0, 0.5)
    check("对等：4 步档与 piFlow get_piflow_schedule 逐位一致",
          torch.allclose(sig4, ref4, atol=1e-6))
    check("对等：2 步档逐位一致", torch.allclose(sig2, ref2, atol=1e-6))

# ── ③ 适配器判别 / 拆分 / 键映射 / 报错 ───────────────────────
_t = torch.zeros(4, 4)
check("判别：diffusers 双前缀 → True", adapter_mod.is_h3_adapter_sd({
    "transformer_blocks.0.adaln_proj.linear.weight": _t,
    "proj_out.weight": _t}))
check("判别：单键不足两簇 → False（防巧合）",
      not adapter_mod.is_h3_adapter_sd({"proj_out.weight": _t}))
check("判别：常规风格 LoRA 不误路由", not adapter_mod.is_h3_adapter_sd({
    "diffusion_model.blocks.0.attn.to_out.0.lora_down.weight": _t,
    "diffusion_model.blocks.0.attn.to_out.0.lora_up.weight": _t,
    "lora_unet_blocks_0_ff_net_2.lora_down.weight": _t}))
check("判别：空表 → False", not adapter_mod.is_h3_adapter_sd({}))

full, lora = adapter_mod.split_adapter_state_dict({
    "transformer_blocks.0.adaln_proj.linear.weight": _t,
    "proj_out.bias": _t,
    "transformer_blocks.0.attn.to_out.0.lora_A.weight": _t,
    "transformer_blocks.0.attn.to_out.0.lora_B.weight": _t,
    "transformer_blocks.0.attn.to_out.0.alpha": _t,
})
check("拆分：整张量替换半 = 2 键", set(full) == {"transformer_blocks.0.adaln_proj.linear.weight", "proj_out.bias"})
check("拆分：LoRA 半 = 对 + companion（alpha 随行）", set(lora) == {
    "transformer_blocks.0.attn.to_out.0.lora_A.weight",
    "transformer_blocks.0.attn.to_out.0.lora_B.weight",
    "transformer_blocks.0.attn.to_out.0.alpha"})
try:
    adapter_mod.split_adapter_state_dict({
        "transformer_blocks.0.attn.to_out.0.lora_A.weight": _t})
    check("拆分：残缺对 → ValueError", False)
except ValueError:
    check("拆分：残缺对 → ValueError", True)

_cfg = {"num_layers": 2, "num_attention_heads": 8, "attention_head_dim": 64,
        "token_refiner_num_layers": 1}
km = adapter_mod.minimax_h3_diffusers_key_map(_cfg)
check("键映射：to_q/to_k/to_v 打包进 qkv_proj 行偏移",
      km["transformer_blocks.1.attn.to_q.weight"] == ("blocks.1.attn.qkv_proj.weight", (0, 0, 512))
      and km["transformer_blocks.1.attn.to_k.weight"] == ("blocks.1.attn.qkv_proj.weight", (0, 512, 512))
      and km["transformer_blocks.1.attn.to_v.weight"] == ("blocks.1.attn.qkv_proj.weight", (0, 1024, 512)))
check("键映射：to_out.0 → out_proj（直键）",
      km["transformer_blocks.1.attn.to_out.0.weight"] == "blocks.1.attn.out_proj.weight")
check("键映射：ff.net.0.proj → mlp.fc1 + swap_scale_shift",
      km["transformer_blocks.1.ff.net.0.proj.weight"] == ("blocks.1.mlp.fc1.weight", None, comfy.utils.swap_scale_shift))
check("键映射：folded_bias → adaln_proj.linear.bias（剪枝基模别名）",
      km["transformer_blocks.1.adaln_proj.folded_bias"] == "blocks.1.adaln_proj.linear.bias")
check("键映射：norm_out 系（适配器实有顶层键）→ comfy final_layer 系",
      km.get("norm_out.linear.weight") == "final_layer.adaln_proj.linear.weight"
      and km.get("norm_out.linear.bias") == "final_layer.adaln_proj.linear.bias"
      and km.get("norm_out.norm.weight") == "final_layer.norm.weight"
      and km.get("proj_out.weight") == "final_layer.video_out.weight"
      and km.get("audio_proj_out.weight") == "final_layer.audio_out.weight"
      and km.get("time_embedder.table") == "adaln_t_table")
check("键映射：token refiner 块在场",
      km["token_refiner.refiner_blocks.0.attn.to_out.0.weight"] == "token_refiner.blocks.0.attn.out_proj.weight")

try:
    adapter_mod._reject_unsupported({"dwd_norm_out.linear.weight": _t}, "X")
    check("报错：DWD 适配器明确拒绝", False)
except ValueError as e:
    check("报错：DWD 适配器明确拒绝", "DWD" in str(e))
try:
    adapter_mod._reject_unsupported({"proj_out.weight_scale": _t}, "X")
    check("报错：量化适配器明确拒绝", False)
except ValueError as e:
    check("报错：量化适配器明确拒绝", "quantized" in str(e))
try:
    adapter_mod._reject_unsupported({"proj_out.weight": _t}, "X")
    check("报错：干净 fp16 适配器放行", True)
except ValueError:
    check("报错：干净 fp16 适配器放行", False)

sd = {}
adapter_mod.convert_diffusers_to_comfyui(sd, torch.tensor([1.0, 2.0]), "plain.weight")
check("set 半转换：直键", torch.equal(sd["plain.weight"], torch.tensor([1.0, 2.0])))
sd = {}
adapter_mod.convert_diffusers_to_comfyui(sd, torch.tensor([3.0, 4.0]),
                                         ("packed.weight", (0, 2, 2)))
adapter_mod.convert_diffusers_to_comfyui(sd, torch.tensor([1.0, 2.0]),
                                         ("packed.weight", (0, 0, 2)))
check("set 半转换：qkv 行打包两片归位",
      torch.equal(sd["packed.weight"], torch.tensor([1.0, 2.0, 3.0, 4.0])))

# 真实适配器文件顶层键全部命中键映射（实文件钉，非合成）
try:
    from safetensors import safe_open
    _ad = r"F:/ComfyUI-aki-v3.2/ComfyUI/models/loras/pi_h3_1_5_4step_adapter.safetensors"
    with safe_open(_ad, framework="pt") as _f:
        _top = {k for k in _f.keys() if not k.startswith("transformer_blocks.")}
    check("实文件：4 步适配器顶层键 %d 枚全部命中键映射（%s）" % (
        len(_top), ",".join(sorted(_top))[:80]), _top and all(k in km for k in _top))
    check("实文件：零 dwd_* 键（非 DWD 变体）",
          not any(k.startswith("dwd_") for k in _top))
except ImportError:
    print("  skip  实文件顶层键钉（safetensors 不可用）")

# piFlow 键映射逐键对等（skipif：lakonlab_loaders 需包上下文）
try:
    _pspec = importlib.util.spec_from_file_location(
        "piflow_lakonlab_parity", os.path.join(PIFLOW, "lakonlab_loaders.py"),
        submodule_search_locations=[PIFLOW])
    _pmod = importlib.util.module_from_spec(_pspec)
    sys.modules["piflow_lakonlab_parity"] = _pmod
    _pspec.loader.exec_module(_pmod)
    _km_ref = _pmod.minimax_h3_to_diffusers(_cfg)
    check("对等：键映射与 piFlow 逐键一致（%d 键）" % len(_km_ref),
          {k: v for k, v in km.items()} == dict(_km_ref))
except Exception as _e:
    print("  skip  piFlow 键映射对等（%s）" % type(_e).__name__)

# ── ④ 源码钉：runner 接线与冻结共存 ───────────────────────────
LV = open(os.path.join(REPO, "gh", "long_video.py"), encoding="utf-8").read()
SP = open(os.path.join(REPO, "gh", "sampling.py"), encoding="utf-8").read()

check("精修内接块：pi_flow 网格族分支在场",
      "piflow_sigmas(max(int(base_steps), 2), float(shift_video))" in LV)
check("再生块：pi_flow 全网格分支在场",
      "piflow_sigmas(max(2, int(base_steps)), float(shift_video))" in LV)
check("payload：scheduler 实值进键（native_flow 默认值=字节零失效）",
      '"scheduler": scheduler,' in LV)
check("冻结常量原样（refine_entry_sigma 0.30）", '"refine_entry_sigma": 0.30,' in LV)
check("冻结常量原样（refine_schedule native_tail）", '"refine_schedule": "native_tail",' in LV)
check("精修 combo 守卫在场（非法值回退）", "refine schedule got an illegal value" in LV)
check("pi_flow 步数软提示在场", "outside the pi-H3 distillation training steps" in LV)
check("refine schema 尾插 scheduler combo",
      '"scheduler", options=[DEFAULT_SCHEDULER_NAME, PI_FLOW_SCHEDULER_NAME]' in LV)
# 真尾位钉：object_info 按 required/optional 分桶序列化——scheduler 若落
# required 桶会顶到 carry_source 之后、context_noise/carry_blend 之前，前端
# 按桶序映射 widgets_values → 旧画布两浮点各错一位（carry_blend→context_
# noise 静默错位，v3.1.0 同款）。optional=True + carry_blend 之后是唯一安全位。
_lv_schema = LV.split('node_id="LKH3RefineSegments"')[1].split('node_id=')[0]
_seg = _lv_schema.split('"carry_blend"')[1].split("io.Custom(RUNTIME_TYPE)")[0]
check("scheduler = optional=True（真尾位，防桶序错位）",
      '"scheduler"' in _seg and "optional=True" in _seg)
check("_apply_model_loras 适配器路由在场", "is_h3_adapter_sd" in LV)
_loras_fn = LV.split("def _apply_model_loras")[1].split("def ")[0]
check("路由先于标准 LoRA 应用（行序语义）",
      _loras_fn.find("is_h3_adapter_sd") < _loras_fn.find("load_lora_for_models"))
check("sampling：pi_flow 常量与公式函数在场",
      'PI_FLOW_SCHEDULER_NAME = "pi_flow"' in SP and "def piflow_sigmas" in SP)
check("sampling：双时钟不配对自动翻转告警在场", "自动改用 euler" in SP)

JS = open(os.path.join(REPO, "web", "js", "minimax_h3_unified_v3.js"), encoding="utf-8").read()
check("JS 迁移：残留调度字符串摘除（防按位落进尾插 scheduler）",
      'wv.length === 12 && (wv[11] === "native_tail" || wv[11] === "absolute_linear")' in JS
      and "wv.pop();" in JS)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
