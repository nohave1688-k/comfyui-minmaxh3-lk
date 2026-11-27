# -*- coding: utf-8 -*-
"""一次性修复脚本（消音谷 v5：谷内房间底噪填充，用后即删）。"""

def rep(src, old, new, tag):
    if "\r\n" in src:
        old = old.replace("\n", "\r\n")
        new = new.replace("\n", "\r\n")
    c = src.count(old)
    assert c == 1, f"{tag}: count={c}"
    return src.replace(old, new)

p = r"F:\ComfyUI-aki-v3.2\ComfyUI\custom_nodes\comfyui-minmaxh3-lk\gh\audio_ops.py"
src = open(p, encoding="utf-8").read()

# 1) 沿软化后追加谷内填充
src = rep(src, '''    logging.info("[LKH3] 消音谷沿软化：%d 个数字静音谷（%d 边）边缘渐变（时长不变）",
                 len(valleys), touched)
    return {**audio, "waveform": cleaned.unsqueeze(0)}''',
'''    # v5 谷内填充（2026-11-27 根治）：数字零在连续音频中 = 剪辑痕迹（真录音
    # 永远有底噪）。以 -50dBFS 房间底噪（1ms 低通白噪声，去嘶嘶感→闷远音色）
    # 填充谷内，听感从「音频故障」变为「短暂安静」。确定性（位置种子）。
    fill_rms = 0.003   # ≈ -50dBFS：低于所有语音/笑声 20dB+，但高于数字零（可闻「有东西」vs「没了」）
    for s0, s1 in valleys:
        vlen = s1 - s0
        if vlen <= 0:
            continue
        gen = torch.Generator()
        gen.manual_seed(s0)  # 位置种子 = 确定性可重复
        noise = torch.randn(wf.shape[0], vlen, generator=gen)
        k = max(1, int(0.001 * sr))  # 1ms 移动均值 → 低通（白噪声→暗噪声）
        noise = torch.nn.functional.avg_pool1d(
            noise.unsqueeze(1), kernel_size=k, stride=1, padding=k // 2
        ).squeeze(1)[..., :vlen]
        cur_rms = float(torch.sqrt(torch.mean(noise ** 2) + 1e-12))
        noise *= fill_rms / max(cur_rms, 1e-12)
        cleaned[:, s0:s1] = noise.to(device=cleaned.device, dtype=cleaned.dtype)
    logging.info("[LKH3] 消音谷沿软化：%d 个数字静音谷（%d 边）边缘缓坡 + 底噪填充",
                 len(valleys), touched)
    return {**audio, "waveform": cleaned.unsqueeze(0)}''', "v5-fill")

# 2) docstring 同步 v5
src = rep(src, '''    静音原样保留（= 模型选择的停顿），时长不变、内容零改动。
    边缘 50ms 内已是静音（峰值≤0.005）的边不重复处理。''',
'''    静音原样保留（= 模型选择的停顿），时长不变、内容零改动。
    边缘 50ms 内已是静音（峰值≤0.005）的边不重复处理。

    v5 谷内填充（2026-11-27）：数字零在连续音频中=剪辑痕迹——以 -50dBFS
    低通噪声填充谷内，使「绝对静音」变成「自然短停顿」（真录音永远有底噪）。
    填充值确定性生成（位置种子），不影响缓存键。''', "v5-doc")

# 3) 块注释同步
src = rep(src, '''# v3 = 【放弃判别，无条件沿软化】：凡是镜内 ≤-46dB 的数字静音谷
# （≥25ms），只软化它的两个边缘各 8ms（把单样本阶跃变成渐变）；谷内静音
# 原样保留（= 模型选择的停顿），时长不变、内容零改动。误修面 = 只可能碰
# 已经是数字静音的边界 8ms——自然停顿同样受益（硬切沿本身就是非自然产物）。''',
'''# v3 = 【放弃判别，无条件沿软化】：凡是镜内 ≤-46dB 的数字静音谷
# （≥25ms），只软化它的两个边缘（把单样本阶跃变成渐变）；时长不变、内容
# 零改动。误修面 = 只可能碰已经是数字静音的边界——自然停顿同样受益。
# v5 = 谷内房间底噪填充（-50dBFS 低通噪声）：数字零→自然短停顿（见函数）。''', "block-v5")

open(p, "w", encoding="utf-8", newline="\n").write(src)
print("v5 fill OK")
