"""真值链自动回溯（_carry_backtrack_start）。

2026-11-20 定案：「改下游+静音上游」的子集起跑以过期上游存储尾为续接上文，
头部延续旧世代（锐度锚参考图同源放大，伴生图重建四跑实测）。回溯语义：
过期上游先重采再续接；新鲜上游零扰动（单镜改镜工作流行为逐位不变）。

边界（docstring 同步）：台账缺条目=从未跑过，不自动扩跑；远处过期（新鲜
祖先之下）不回溯——其混世代由运行时 carry 键在下游重采路径自愈；续接内容
漂移（上游重跑过、下游没跟）由键失配天然覆盖，无需回溯介入。
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import bundle as bundle_mod
from gh.long_video import _carry_backtrack_start

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

SEED = 123
PAYLOAD = {"steps": 6, "sampler_name": "lcm", "cfg": 1.0}


def make_plan(prompts):
    """最小合法 plan：spec_hash 只读这些键。"""
    return {
        "segments": [
            {"duration": 5, "prompt": p, "length": None, "loras": [],
             "audio_mode": "", "first_frame": "", "last_frame": "",
             "images": [], "videos": [], "audios": []}
            for p in prompts
        ],
        "film_prompt": "film",
        "width": 768, "height": 1376,
        "latent_continue": True,
        "audio_mode": "reference_only",
        "ref_image_size": None,
    }


def ledger_for(plan, seed=SEED, policy="fixed"):
    """台账 = 当前 plan 各镜的 spec_hash（等价于「全部新鲜」的束）。"""
    out = {}
    for i in range(len(plan["segments"])):
        seg_seed = seed if policy == "fixed" else seed + i
        out[str(i)] = {"spec_hash": bundle_mod.spec_hash(
            plan, i, seg_seed, PAYLOAD, bundle_mod.PASS_FIRST)}
    return out


def edited_plan(plan, *indices):
    """模拟「改过提示词但未重跑」：返回 prompt 已变的 plan 副本。"""
    import copy
    p = copy.deepcopy(plan)
    for i in indices:
        p["segments"][i]["prompt"] = p["segments"][i]["prompt"] + "（改）"
    return p


P = make_plan(["镜一", "镜二", "镜三", "镜四"])
FRESH = ledger_for(P)

# 1) 上游全新鲜 → 零回溯（单镜改镜工作流：改哪镜测哪镜，行为逐位不变）
check("全新鲜 start=3 → 3", _carry_backtrack_start(FRESH, 3, P, SEED, "fixed", PAYLOAD) == 3)
check("全新鲜 start=1 → 1", _carry_backtrack_start(FRESH, 1, P, SEED, "fixed", PAYLOAD) == 1)

# 2) 事故场景：改镜3测镜3，镜2改过未重跑 → 回溯到镜2（最近新鲜祖先之后）
P_e2 = edited_plan(P, 2)
check("镜2改过未重跑 start=3 → 2", _carry_backtrack_start(FRESH, 3, P_e2, SEED, "fixed", PAYLOAD) == 2)

# 3) 前缀全改 → 回溯到 0（首镜冷启动，正常语义）
P_e012 = edited_plan(P, 0, 1, 2)
check("前缀全改 start=3 → 0", _carry_backtrack_start(FRESH, 3, P_e012, SEED, "fixed", PAYLOAD) == 0)
P_e0 = edited_plan(P, 0)
check("镜1改过 start=1 → 0", _carry_backtrack_start(FRESH, 1, P_e0, SEED, "fixed", PAYLOAD) == 0)

# 4) 台账缺条目（从未跑过）= 回溯边界：不自动扩跑
PARTIAL = dict(FRESH)
del PARTIAL["1"]
check("镜2从未跑过 start=2 → 2（不扩跑）",
      _carry_backtrack_start(PARTIAL, 2, P, SEED, "fixed", PAYLOAD) == 2)

# 5) 远处过期（新鲜祖先之下）不回溯：改镜1，测镜3——镜2新鲜即停，
#    混世代由整片跑的 carry 键级联自愈（从前往后改纪律 + 键失配）
P_e0_far = edited_plan(P, 0)
check("远处过期 start=3 → 3（不越界回溯）",
      _carry_backtrack_start(FRESH, 3, P_e0_far, SEED, "fixed", PAYLOAD) == 3)

# 6) seed_policy=index（绝对种子=seed+镜号）同样成立
check("index 策略全新鲜 start=3 → 3",
      _carry_backtrack_start(ledger_for(P, policy="index"), 3, P, SEED, "index", PAYLOAD) == 3)
P_idx = edited_plan(P, 1)
check("index 策略镜2改过 start=2 → 1",
      _carry_backtrack_start(ledger_for(P, policy="index"), 2, P_idx, SEED, "index", PAYLOAD) == 1)

# 7) loose 逃生舱：过期上游照旧返回原 start（旧行为，快速预览用）
os.environ["LK_CARRY_GENERATION"] = "loose"
try:
    check("loose 模式 start=3 → 3（旧行为）",
          _carry_backtrack_start(FRESH, 3, P_e2, SEED, "fixed", PAYLOAD) == 3)
finally:
    os.environ.pop("LK_CARRY_GENERATION", None)
check("escape 后恢复回溯", _carry_backtrack_start(FRESH, 3, P_e2, SEED, "fixed", PAYLOAD) == 2)

# 8) 空台账（新束）→ 零回溯，首跑冷启动语义不受影响
check("空台账 start=2 → 2", _carry_backtrack_start({}, 2, P, SEED, "fixed", PAYLOAD) == 2)

print()
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
