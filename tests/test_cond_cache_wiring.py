"""条件化缓存放线源码钉（2026-12-04）：读臂必须在 TE 装载之前。

行为测试（test_runner_refine_smoke）验运行时语义；本文件钉【结构】——
防未来编辑漂移把命中轮重新拉回 TE 装载路径（读臂一旦挪到 _load_clip 之后，
全命中精修每轮白付 32B TE 冷载，行为测试若只断言计数不会立刻报警）。
镜像 test_frame_cache_plan.py 的源码级字符串钉手法。
"""
import os, sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _REPO)

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

LV = os.path.join(_REPO, "gh", "long_video.py")
BD = os.path.join(_REPO, "gh", "bundle.py")
src = open(LV, encoding="utf-8").read()
bsrc = open(BD, encoding="utf-8").read()

# ── 预构建循环内的顺序链：探针 → 读缓存 → （命中 continue）→ TE 懒载 →
#    ledger → 构建 → 落盘（链式 find：各锚从上一锚之后找，避开一跑臂同款
#    注释的更早出现）─────────────────────────────────────────────
i_probe = src.find("cond_key_a = cond_probe_key(plan, index, conn_a)")
i_cached = src.find("cached_cond = bundle_mod.load_cond_cache(bundle_dir, index, cond_key_a)", i_probe)
i_te = src.find("_load_clip(plan)  # TE 懒载：首个构建镜才付装载", i_cached)
i_ledger = src.find('ledger.begin(f"条件化(镜头{index + 1})")', i_te)
i_build = src.find("bundle = build_segment_bundle(\n                plan, index, first_frame_override=None, clip=clip_obj,", i_ledger)
i_save = src.find("bundle_mod.save_cond_cache(bundle_dir, index, cond_key_a", i_build)

check("读臂存在（探针调用在场）", i_probe > 0)
check("读缓存调用在场", i_cached > 0)
check("TE 懒载锚（预构建循环唯一注释）在场", i_te > 0)
check("构建调用锚在场", i_build > 0)
check("写臂在场（构建成功后落盘）", i_save > 0)
check("顺序：探针 → 读缓存 → TE 懒载 → ledger → 构建 → 写盘",
      0 < i_probe < i_cached < i_te < i_ledger < i_build < i_save)

# 命中轮零 TE：读臂命中分支必须在 _load_clip 之前 continue（prebuilt 回填+
# continue 在 TE 锚之前）
i_hit_continue = src.find("prebuilt[index] = cached_cond")
check("命中分支回填 prebuilt 在场", i_hit_continue > 0)
check("命中分支整体位于 TE 装载之前（零 TE 命中轮）", 0 < i_hit_continue < i_te)

# ── 总门与出口 ────────────────────────────────────────────────
check("精修总门=采样缓存同域 + cond_cache_enabled",
      "cond_cache_on = cache_on and bundle_mod.cond_cache_enabled()" in src)
i_gc = src.find("bundle_mod.gc_cond_cache(bundle_dir)")
i_ret = src.find("return out, first_positive")
check("成功出口 GC 在场且位于返回前", 0 < i_gc < i_ret)
check("预构建汇总行含条件缓存命中计数",
      "%d conditioning-cache hits" in src)

# ── bundle.py 侧 ─────────────────────────────────────────────
check("总开关 LK_COND_CACHE 在场", '"LK_COND_CACHE"' in bsrc)
check("预算旋钮 LK_COND_CACHE_GB 在场", '"LK_COND_CACHE_GB"' in bsrc)
check("版本翻牌常量在场", "COND_CACHE_VERSION" in bsrc)
check("weights_only=True 读回（payload 无任意对象逃逸）",
      "weights_only=True" in bsrc)
# gc_cond_cache 函数体绝不引用 _frames_（双族隔离，反向由行为测试钉）
i_gcc = bsrc.find("def gc_cond_cache")
i_gce = bsrc.find("def miss_reason")
check("gc_cond_cache 在场", i_gcc > 0 and i_gce > i_gcc)
check("gc_cond_cache 不触碰 _frames_ 命名族",
      "_frames_" not in bsrc[i_gcc:i_gce])

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
