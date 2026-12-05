"""条件化缓存探针键敏感度矩阵（2026-12-04）。

正确性主轴：**敏感度 ⊇ 条件化构建依赖域**（假命中不可能），且**不含种子/
世代/采样调度**（抽卡换种与改调度全量重跑逐位命中=本缓存的收益场景）。

钉死：
- 变键：prompt / 参考图内容 / 参考音频内容（坑①：AUDIO dict 内容不进
  进程内指纹，探针必须识别）/ 镜头长度（坑②：frame_count 随长度变）/
  宽高 / 音频模式 / 模型名三件套 / ref_image_size / 缓存版本翻牌。
- 不变键：同内容张量克隆 / plan 里的 seed 与 rehash_map / 探针签名外的一切
  调度参数（结构性排除：base/coarse/entry_sigma/schedule 是精修节点控件，
  根本不在 plan 里，探针签名 (plan,index,connected) 也收不到）。
- 确定性：同输入两次调用同键。
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, _REPO)
sys.path.insert(0, COMFY)

import torch
from gh import bundle as bd
from gh import long_video as lv

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


def fake_media(seed=1, img=8, aud_n=2400, rate=24000):
    g = torch.Generator().manual_seed(seed)
    return {
        "img": torch.rand(1, 3, 64, 64, generator=g),
        "img2": torch.rand(1, 3, 64, 64, generator=g),
        "first": torch.rand(1, 3, 64, 64, generator=g),
        "aud": {"waveform": torch.randn(1, aud_n, generator=g), "sample_rate": rate},
        "aud2": {"waveform": torch.randn(1, aud_n, generator=g), "sample_rate": rate},
    }


def fake_plan(prompt="a cat", duration=5.0, audio_mode="", ref_image_size="match",
              clip_name="te.safetensors", w=704, h=1216, seed=0, rehash=None):
    return {
        "width": w, "height": h,
        "audio_mode": audio_mode,
        "ref_image_size": ref_image_size,
        "clip_name": clip_name,
        "video_vae_name": "v.safetensors",
        "audio_vae_name": "a.safetensors",
        # seed/rehash_map 只进采样 spec 键——探针刻意不读（变它们键必须不变）
        "seed": seed, "rehash_map": (rehash or {}),
        "segments": [{"prompt": prompt, "duration": duration,
                      "images": [], "videos": [], "audios": [], "loras": []}],
    }


def connected(m):
    return {"images": [m["img"]], "audios": [m["aud"]], "first_frame": m["first"]}


M = fake_media()
base = lv.cond_probe_key(fake_plan(), 0, connected(M))

# ── ① 确定性 / 克隆不变 ──────────────────────────────────────────
check("确定性：同输入两次调用同键", lv.cond_probe_key(fake_plan(), 0, connected(M)) == base)
check("克隆不变：同内容张量克隆→同键",
      lv.cond_probe_key(fake_plan(), 0, connected(fake_media())) == base)
check("键长度 12（key12 口径）", len(base) == 12)

# ── ② 变键轴（⊇ 构建依赖域）────────────────────────────────────
def variant(plan=None, conn=None, idx=0):
    return lv.cond_probe_key(plan or fake_plan(), idx, conn if conn is not None else connected(M))

check("prompt 变→变键", variant(plan=fake_plan(prompt="a dog")) != base)
check("参考图内容变→变键（同形状）",
      variant(conn={"images": [M["img2"]], "audios": [M["aud"]], "first_frame": M["first"]}) != base)
# 坑①：音频内容必须进键（AUDIO dict 识别）
check("参考音频内容变→变键（坑① AUDIO dict）",
      variant(conn={"images": [M["img"]], "audios": [M["aud2"]], "first_frame": M["first"]}) != base)
# 坑②：镜头长度（frame_count）必须进键
check("时长变→变键（坑② length/frame_count）", variant(plan=fake_plan(duration=8.0)) != base)
check("宽变→变键", variant(plan=fake_plan(w=768)) != base)
check("高变→变键", variant(plan=fake_plan(h=1024)) != base)
check("音频模式覆盖变→变键", variant(plan=fake_plan(audio_mode="reference_only")) != base)
check("CLIP 名变→变键", variant(plan=fake_plan(clip_name="te2.safetensors")) != base)
check("ref_image_size 变→变键", variant(plan=fake_plan(ref_image_size="fixed")) != base)
check("首帧内容变→变键",
      variant(conn={"images": [M["img"]], "audios": [M["aud"]],
                    "first_frame": torch.rand(1, 3, 64, 64)}) != base)
# 逐镜隔离：0 基 index 进入解析（不同镜不同键）
p2 = fake_plan()
p2["segments"].append(dict(p2["segments"][0]))
p2["segments"][1]["prompt"] = "shot two"
check("不同镜（index 进解析）→变键", lv.cond_probe_key(p2, 1, connected(M)) != base)

# ── ③ 抽卡/调度不变轴（收益语义）───────────────────────────────
check("seed 变→键不变（采样键的事）",
      lv.cond_probe_key(fake_plan(seed=999), 0, connected(M)) == base)
check("rehash_map 变→键不变（抽卡换种）",
      lv.cond_probe_key(fake_plan(rehash={"1": 3}), 0, connected(M)) == base)
# 调度参数结构性排除：精修节点控件（base/coarse/entry_sigma/schedule/shift）
# 不在 plan 里、探针签名 (plan,index,connected) 也收不到——往 plan 塞同名键
# 也不得影响。
p3 = fake_plan()
p3.update({"base_steps": 9, "coarse_steps": 4, "refine_entry_sigma": 0.9,
           "refine_schedule": "native_tail", "shift_video": 12.0})
check("调度参数塞进 plan→键仍不变（结构性排除）", lv.cond_probe_key(p3, 0, connected(M)) == base)

# ── ④ 版本翻牌 ──────────────────────────────────────────────────
_saved = bd.COND_CACHE_VERSION
try:
    bd.COND_CACHE_VERSION = "cndX"
    check("版本翻牌→全部变键",
          lv.cond_probe_key(fake_plan(), 0, connected(M)) != base)
finally:
    bd.COND_CACHE_VERSION = _saved
check("版本恢复后回到 base 键", lv.cond_probe_key(fake_plan(), 0, connected(M)) == base)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
