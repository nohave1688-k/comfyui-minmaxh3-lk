"""成片交付出口卸载 wiring 钉（2026-12-04 崩杀根治批）。

两例 0xC0000005 同签名：重负载精修全片后，同进程下一条工作流 load_unet
重读 19GB DiT 时原生 AV（aimdo 在场/缺席各一例——aimdo 与 launcher 旗标
双双排除）。修复=全片交付出口 unload_all_models+soft_empty_cache，审片
切片不卸。行为无法离线复现（原生崩杀），故按 test_cond_cache_wiring 的
源码钉手法钉结构：①卸载门在成片出口（工作流图之后、except 之前=仅成功
路径）；②审片切片门在场且先于卸载门初始化；③旋钮 LK_EXIT_UNLOAD。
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

AO = os.path.join(_REPO, "gh", "audio_ops.py")
src = open(AO, encoding="utf-8").read()

# ── 审片切片标记：初始化在解码范围分支之前，切片成功置 True ─────
i_flag_init = src.find("_is_review_slice = False")
i_scope = src.find('if str(decode_scope or "").startswith(("审片", "Review")):')
i_flag_set = src.find("_is_review_slice = True")
check("审片标记初始化在场", i_flag_init > 0)
check("标记先于解码范围分支初始化（无路径未定义）", 0 < i_flag_init < i_scope)
check("切片成功分支置 True", i_flag_set > i_scope)

# ── 卸载门：位于成片出口成功路径（工作流图之后、失败 except 之前）──
i_png = src.find('_wf_png = os.path.join(full_output_folder, f"{base_name}_workflow.png")')
i_gate = src.find('if not _is_review_slice and os.environ.get("LK_EXIT_UNLOAD", "").strip() != "0":')
i_unload = src.find("_mm.unload_all_models()")
i_cache = src.find("_mm.soft_empty_cache()")
i_except = src.find("except BaseException:", i_gate)
check("卸载门在场（LK_EXIT_UNLOAD 旋钮 + 审片切片排除）", i_gate > 0)
check("unload_all_models 调用在场", i_unload > 0)
check("soft_empty_cache 跟随卸载", 0 < i_unload < i_cache)
check("顺序：工作流图 → 卸载门 → except（仅成功路径卸载）",
      0 < i_png < i_gate < i_except)
check("卸载调用在门之后（受审片门+旋钮双控）", i_gate < i_unload)
check("失败不阻断（独立 try/except 吞卸载异常）",
      'except Exception as _exc:' in src[i_gate:i_gate + 900])

# ── 注释留痕：取证结论必须随代码（防未来误删时丢失上下文）────────
check("崩杀取证注释在场（aimdo/旗标双排除结论）",
      "aimdo 排除" in src and "LK_EXIT_UNLOAD=0 关闭" in src)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
