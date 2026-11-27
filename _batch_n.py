# -*- coding: utf-8 -*-
"""一次性修复脚本（R2 P3 批 N1/N3-N8，用后即删）。"""

def rep(src, old, new, tag, count=1):
    if "\r\n" in src:
        old = old.replace("\n", "\r\n")
        new = new.replace("\n", "\r\n")
    c = src.count(old)
    assert c == count, f"{tag}: count={c}"
    return src.replace(old, new)

# ═══ N1 + N7：audio_ops 块注释 v2 口径 + 连续洞盲区披露 ═══
p = r"F:\ComfyUI-aki-v3.2\ComfyUI\custom_nodes\comfyui-minmaxh3-lk\gh\audio_ops.py"
src = open(p, encoding="utf-8").read()
src = rep(src, '''# 自然停顿渐变入坑且恢复渐变；消音洞是双硬沿（骤降+骤恢复）。修复=合拢交叉
# 淡化：挖掉静音段、洞两侧 12ms 交叉淡化对接（时间压缩 ≤300ms，语音无痕）。
# 作用域=镜内''',
'''# 自然停顿渐变入坑且恢复渐变；消音洞是双硬沿（骤降+骤恢复）。修复=沿软化
# （洞两侧 30ms 渐出渐入，时长不变）：v1 挖洞拼接的爆点=实机电流声事故
# （2026-11-27 已废，详见函数 docstring）。作用域=镜内''', "N1-block")
src = rep(src, '''    = 逃生舱。已知盲区（方向保守，只漏修不误修，R1-C F7 2026-11-27）：波形头
    250ms / 尾约 310ms 内的洞不修——扫描需要前向历史窗与后向恢复窗。"""''',
'''    = 逃生舱。已知盲区（方向保守，只漏修不误修，R1-C F7 2026-11-27）：波形头
    250ms / 尾约 310ms 内的洞不修——扫描需要前向历史窗与后向恢复窗；相邻双洞
    间隙 <125ms 时第二洞前沿基线落洞电平 → 本轮漏修（生成内容每次解码独立
    扫描，恒漏风险低）。"""''', "N7-doc")
open(p, "w", encoding="utf-8", newline="\n").write(src)
print("audio_ops N1/N7 OK")

# ═══ N3/N4/N5/N8：long_video ═══
p = r"F:\ComfyUI-aki-v3.2\ComfyUI\custom_nodes\comfyui-minmaxh3-lk\gh\long_video.py"
src = open(p, encoding="utf-8").read()

# N4：cache-off 文案两态合一
src = rep(src, '''"[LKH3] 二跑精修：分段缓存关闭——无台账可校验内容身份，匹配闸门跳过（音画异源自担）")''',
'''"[LKH3] 二跑精修：分段缓存不可用（关闭或无束目录）——无台账可校验内容身份，匹配闸门跳过（音画异源自担）")''', "N4")

# N3：进度条 total 取舍留痕
src = rep(src, '''    progress = None
    if getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True):''',
'''    progress = None
    # 进度条 total 按尾窗步数计（R2 N3 2026-11-27 留痕）：再生窗实跑全网格
    # max(2, base_steps) 步 → 有再生窗时进度瞬时 >100% 后回落（化妆性，
    # 修 = total 按窗分派求和，不值当）。
    if getattr(comfy.utils, "PROGRESS_BAR_ENABLED", True):''', "N3")

# N5：路由支内容身份回填
src = rep(src, '''                samples = bundle_mod.wrap_samples(_prev_cached, entry.get("audio_mode"))
                hit = True
                _routed = True''',
'''                samples = bundle_mod.wrap_samples(_prev_cached, entry.get("audio_mode"))
                hit = True
                _routed = True
                # 内容身份回填（R2 N5 2026-11-27）：spec_stable 已证明该镜内容
                # 与当前计划同源（台账旧键只是上游代次差异，plan 身份不含上文）
                # ——与命中回填同凭证逻辑；不回填则路由镜台账恒 legacy，接力
                # 闸门每轮重复计数。写失败不掀翻 run（下轮重补）。
                if entry.get("plan_hash") != _plan_hash:
                    entry["plan_hash"] = _plan_hash
                    try:
                        bundle_mod.save_manifest(bundle_dir, cache_manifest)
                    except Exception as _exc:
                        logging.warning("[LKH3] 镜头%d 计划身份回填写失败（下轮重补）: %s",
                                        index + 1, _exc)''', "N5")

# N8：审片章不含承接镜的明文声明
src = rep(src, '''# 不撒谎，破缝每轮如实告警）；锁版轮治愈恢复，承接+治愈一轮收敛。''',
'''# 不撒谎，破缝每轮如实告警）；锁版轮治愈恢复，承接+治愈一轮收敛。
        # 承接服务=旧内容原样 → 不进审片章（治愈镜除外，见 sampled_shots
        # 追加处）——审「内容变更」不审「已知坏缝」，R2 N8 声明。''', "N8")

open(p, "w", encoding="utf-8", newline="\n").write(src)
print("long_video N3/N4/N5/N8 OK")

# ═══ N6：test_audio_heal 290/320 边界对 ═══
p = r"F:\ComfyUI-aki-v3.2\ComfyUI\custom_nodes\comfyui-minmaxh3-lk\tests\test_audio_heal.py"
src = open(p, encoding="utf-8").read()
src = rep(src, '''check("洞 290ms 修复（hold_hi=300ms 档内——旧实现死区）",
      _len_after_hole(int(1.20 * _SR), int(1.20 * _SR) + int(0.290 * _SR)) < _S)''',
'''check("洞 290ms 修复（hold_hi=300ms 档内——旧实现死区）",
      _len_after_hole(int(1.20 * _SR), int(1.20 * _SR) + int(0.290 * _SR)) < _S)

# v2 边界对（R2 N6 2026-11-27，软化语义=时长不变，以「波形是否被软化」判定）：
# 290ms（hold 档内）→ 检出软化；320ms（hold_ms=310 越上界）→ 原样返回。
_h290 = repair_mute_holes(
    {"waveform": _plant_hole(_base, int(1.20 * _SR), int(1.20 * _SR) + int(0.290 * _SR)),
     "sample_rate": _SR}, [(0, _S)])["waveform"]
check("v2 洞 290ms：检出软化（波形改变）",
      not torch.equal(_h290, _plant_hole(_base, int(1.20 * _SR), int(1.20 * _SR) + int(0.290 * _SR))))
_h320 = repair_mute_holes(
    {"waveform": _plant_hole(_base, int(1.20 * _SR), int(1.20 * _SR) + int(0.320 * _SR)),
     "sample_rate": _SR}, [(0, _S)])["waveform"]
check("v2 洞 320ms：越 hold_hi 上界原样返回",
      torch.equal(_h320, _plant_hole(_base, int(1.20 * _SR), int(1.20 * _SR) + int(0.320 * _SR))))''', "N6")
open(p, "w", encoding="utf-8", newline="\n").write(src)
print("audio_heal N6 OK")
