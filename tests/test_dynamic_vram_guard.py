"""aimdo×torch2.13 流式装载包内降级守卫（2026-12-04 定案）。

_model_estimate_loading 三态（全部经由探针替换 aimdo/torch 检测，不依赖真环境）：
1. dynamic 模型 + 高危组合 → clone(disable_dynamic=True) 被调、返回降级对象
   （ModelPatcher 直达与 CLIP wrapper——sd.py:316 同款签名——两条形态都验）；
2. 非 dynamic / aimdo 关 / torch 界下 / 逃逸门 LK_DYNAMIC_VRAM=1 → 原样返回零克隆；
3. clone 接口缺失（TypeError，VAE 旧签名同款，sd.py:1201）→ 原样返回 + 指路日志
   （升级零失效回退）；clone 通用异常 → 原样返回（降级失败绝不挡队列）。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import long_video as lv

ok = True


def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


class StubPatcher:
    def __init__(self, dynamic=True, raises=None):
        self._dynamic = dynamic
        self._raises = raises
        self.clone_kwargs = None

    def is_dynamic(self):
        return self._dynamic

    def clone(self, **kw):
        if self._raises is not None:
            raise self._raises
        self.clone_kwargs = kw
        return StubPatcher(dynamic=False)


class StubCLIP:
    """wrapper 形态：无 is_dynamic、有 .patcher、clone 带 disable_dynamic
    （comfy sd.py CLIP.clone 同款签名）。"""

    def __init__(self, patcher):
        self.patcher = patcher

    def clone(self, disable_dynamic=False):
        return StubCLIP(self.patcher.clone(disable_dynamic=disable_dynamic))


class StubVAE:
    """旧签名形态：clone() 无参数（comfy sd.py VAE.clone 同款）。"""

    def __init__(self):
        self.patcher = StubPatcher(dynamic=True)

    def clone(self):
        raise TypeError("clone() takes no arguments")


# 高危组合探针替换（默认态：aimdo on + torch 2.13）
lv._aimdo_streaming_enabled = lambda: True
lv._torch_version_tuple = lambda: (2, 13, 0)

# ── 1) 降级态 ────────────────────────────────────────────────────────────────
m = StubPatcher(dynamic=True)
out = lv._model_estimate_loading(m, "测试DiT")
check("patcher: clone(disable_dynamic=True) 被调", m.clone_kwargs == {"disable_dynamic": True})
check("patcher: 返回降级对象（非原对象、非 dynamic）", out is not m and out._dynamic is False)

clip = StubCLIP(StubPatcher(dynamic=True))
out_c = lv._model_estimate_loading(clip, "测试TE")
check("CLIP wrapper: 降级后内部 patcher 非 dynamic",
      out_c is not clip and out_c.patcher._dynamic is False)

# ── 2) 放行态 ────────────────────────────────────────────────────────────────
m2 = StubPatcher(dynamic=False)
out2 = lv._model_estimate_loading(m2, "非流式")
check("非 dynamic: 原样返回零克隆", out2 is m2 and m2.clone_kwargs is None)

lv._aimdo_streaming_enabled = lambda: False
m3 = StubPatcher(dynamic=True)
out3 = lv._model_estimate_loading(m3, "aimdo关")
check("aimdo 关: 原样返回", out3 is m3 and m3.clone_kwargs is None)
lv._aimdo_streaming_enabled = lambda: True

lv._torch_version_tuple = lambda: (2, 12, 4)
m4 = StubPatcher(dynamic=True)
out4 = lv._model_estimate_loading(m4, "torch界下")
check("torch<2.13: 原样返回", out4 is m4 and m4.clone_kwargs is None)
lv._torch_version_tuple = lambda: (2, 13, 0)

os.environ["LK_DYNAMIC_VRAM"] = "1"
try:
    m5 = StubPatcher(dynamic=True)
    out5 = lv._model_estimate_loading(m5, "逃逸门")
    check("LK_DYNAMIC_VRAM=1 逃逸门: 原样返回", out5 is m5 and m5.clone_kwargs is None)
finally:
    del os.environ["LK_DYNAMIC_VRAM"]

check("None 安全", lv._model_estimate_loading(None, "x") is None)

# ── 3) 回退态 ────────────────────────────────────────────────────────────────
vae = StubVAE()
out6 = lv._model_estimate_loading(vae, "旧签名VAE")
check("clone 无参签名(TypeError): 原样返回不挡队列", out6 is vae and vae.patcher.clone_kwargs is None)

m7 = StubPatcher(dynamic=True, raises=RuntimeError("boom"))
out7 = lv._model_estimate_loading(m7, "通用异常")
check("clone 通用异常: 原样返回", out7 is m7)

# 探针异常也不外泄（真环境 comfy 缺失/异常时按 False 放行）
lv._aimdo_streaming_enabled = lambda: (_ for _ in ()).throw(RuntimeError("no comfy"))
m8 = StubPatcher(dynamic=True)
out8 = lv._model_estimate_loading(m8, "探针异常")
check("aimdo 探针异常: 原样返回", out8 is m8)
lv._aimdo_streaming_enabled = lambda: True

# ── 4) 进程级翻转（2026-12-04 混合模式不可行定案：全经典/全流式二选一）────────
import types

_real_mm = sys.modules.get("comfy.memory_management")
_real_ca = sys.modules.get("comfy.cli_args")
try:
    fake_mm = types.SimpleNamespace(aimdo_enabled=True)
    fake_ca = types.SimpleNamespace(args=types.SimpleNamespace(disable_dynamic_vram=False))
    sys.modules["comfy.memory_management"] = fake_mm
    sys.modules["comfy.cli_args"] = fake_ca

    lv._AIMDO_GLOBAL_FLIP["done"] = False
    lv._maybe_disable_aimdo_streaming_global()
    check("全局翻转: aimdo_enabled 置 False", fake_mm.aimdo_enabled is False)
    check("全局翻转: args.disable_dynamic_vram 置 True（双保险）",
          fake_ca.args.disable_dynamic_vram is True)
    check("全局翻转: 幂等标记落位", lv._AIMDO_GLOBAL_FLIP["done"] is True)

    fake_mm.aimdo_enabled = True  # 模拟外部恢复
    lv._maybe_disable_aimdo_streaming_global()
    check("全局翻转: 幂等（二次调用不再翻转）", fake_mm.aimdo_enabled is True)

    lv._AIMDO_GLOBAL_FLIP["done"] = False
    os.environ["LK_DYNAMIC_VRAM"] = "1"
    try:
        lv._maybe_disable_aimdo_streaming_global()
        check("逃逸门: 不翻转", fake_mm.aimdo_enabled is True
              and lv._AIMDO_GLOBAL_FLIP["done"] is False)
    finally:
        del os.environ["LK_DYNAMIC_VRAM"]

    sys.modules["comfy.memory_management"] = None  # import 失败仿真
    fake_ca.args.disable_dynamic_vram = False
    lv._maybe_disable_aimdo_streaming_global()
    check("mm 导入失败: 静默跳过但 cli_args 双保险仍生效",
          fake_ca.args.disable_dynamic_vram is True
          and lv._AIMDO_GLOBAL_FLIP["done"] is True)

    # CoreModelPatcher 类还原（main.py enable 时换成 ModelPatcherDynamic；
    # 12-04 实证：只翻旗标不翻类，装载路径照旧流式）
    fake_mp = types.SimpleNamespace(
        ModelPatcher=object(), ModelPatcherDynamic=object(),
        CoreModelPatcher=None)
    fake_mp.CoreModelPatcher = fake_mp.ModelPatcherDynamic
    sys.modules["comfy.model_patcher"] = fake_mp
    lv._AIMDO_GLOBAL_FLIP["done"] = False
    lv._maybe_disable_aimdo_streaming_global()
    check("类还原: CoreModelPatcher 换回基类",
          fake_mp.CoreModelPatcher is fake_mp.ModelPatcher)

    fake_mp.CoreModelPatcher = fake_mp.ModelPatcher  # 已是基类
    lv._AIMDO_GLOBAL_FLIP["done"] = False
    lv._maybe_disable_aimdo_streaming_global()
    check("类还原: 已是基类时不动", fake_mp.CoreModelPatcher is fake_mp.ModelPatcher)
finally:
    if _real_mm is not None:
        sys.modules["comfy.memory_management"] = _real_mm
    if _real_ca is not None:
        sys.modules["comfy.cli_args"] = _real_ca
    sys.modules.pop("comfy.model_patcher", None)
    lv._AIMDO_GLOBAL_FLIP["done"] = False

print("\n" + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
