# ComfyUI MiniMax H3 LK (Long Video)

> **语言 / Language**：中文（本文档） | [English](README.md)

<div align="center">
  <img src="docs/wechat_qr.jpg" width="220" alt="作者微信二维码"/>
  <p><b>微信添加作者，请说明来意，反馈与交流不答疑</b></p>
  <p><i>(WeChat QR for feedback &amp; community — Chinese only, no Q&amp;A)</i></p>
</div>

> 🎉 **v3.0.0 大版本更新** —— 文档导入分镜成型：面板直下「台本范本」与「技能包」
> （豆包/千问等 AI 助手按规范写台本）、导入即结果；音频接缝治理收敛；解码帧
> 缓存提速。**分段计划插座更名 `LKH3_H3_SEGMENTS`，旧存档工作流该连线需重连
> 一次**。详见[更新日志](#更新日志--changelog)。

> MiniMax H3 分段多镜头音视频生成插件 —— 基于 T8 的开源成果重建、
> 优化并整合的长视频一体化包。
>
> T8 式两跑高清化：分段引导一采（T8 原语分解）→ 潜空间放大 → 二跑分段精修，
> 全程打包 AV 潜空间（视频+音频联合生成、联合解码）。
>
> 📂 示范工作流：[examples/v15_standard.json](examples/v15_standard.json)——全功能
> 实战链（编排 + 矩阵分镜台 + 文档导入/单镜抽卡 + 一采 → 放大 → 精修 → 解码/一跑
> 接力），加载后即可跑通全链路。链上 4 枚 LoRA 加载器随包旁路（引用维护者本机
> 文件），按需解旁路并换成你自己的画风 LoRA。

## 🙏 致谢 / Credits

本包站在巨人的肩膀上，没有开源就没有这个 LK 包：

- **T8 大佬** — [comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)
  ：本包的**两跑高清化配方、原语分解式一跑（GUIDER + SamplerCustomAdvanced）、
  精修入口去噪参数**均对齐 T8 的开源实现与发布参数。

**English intro:** Segmented multi-shot **audio+video** generation for the MiniMax H3
hybrid Ref2VA model. One-stop film composer (whole-film prompt + per-shot LoRA
panels) → segmented first pass → packed AV-latent upscale → per-shot second-pass
refine → joint audio-video decode. 11 nodes (incl. streaming disk decode for unlimited-length films). Built on the foundations of
[T8's comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8) —
huge thanks. Full docs below are in Chinese.

## 节点总览（11 个）

| 节点 | 显示名 | 角色 |
|---|---|---|
| `LKH3Composer` | MiniMaxH3 长视频编排（LK） | 一站式编排：全片提示词 + 模型选择 + 分镜收集 + 空白 AV 模板 |
| `LKH3Shot` | MiniMaxH3分镜（LK） | 单个镜头：时长、提示词、参考媒体、LoRA 行（面板管理） |
| `LKH3ShotGroup` | MiniMaxH3 分镜组（LK） | 一组 ≤3 镜：分镜1（主）全套参考 socket，分镜2/3 面板编辑 + 默认继承主分镜参考；组链首尾相接解除 8 镜上限 |
| `LKH3ShotMatrix` | MiniMaxH3 矩阵分镜台（LK） | 整片分镜收纳一个节点：网格分镜表 + 弹窗编辑（‹›翻镜带上下文），无镜数上限。**静音 = 软删除**：分镜保持原位、队列时以 1 秒空镜占位（本轮其余镜缓存全不动、其下游下轮按新 stub 世代收敛重采一次，可恢复）；硬删除会改变片身份（镜数变化 → 换缓存束）导致整片重采 |
| `LKH3ShotRehash` | MiniMaxH3 单镜抽卡（LK） | 单镜重掷：镜号表（`7,12,14-20` 混合、静默容错）+ 三模式——抽卡（每轮自动新 take，台账跨轮记忆）/定格当前（默认安全档）/初稿。只动表内镜，其余镜缓存全命中；草稿审片自动解码重跑镜 |
| `LKH3DocImport` | MiniMaxH3 文档导入分镜（LK） | 格式性台本文档（md/txt/docx）→ 矩阵分镜台 + Composer 全片提示词。**导入即结果**：文档为唯一权威，行数 = 文档块数，提示词/时长/外壳以文档覆盖，台面现有行的参考媒体/LoRA/静音随导入清除（写入前有确认摘要）；「清空分镜参考=否」时同序号行保留参考资产——修订同一部片的文档免重传参考。面板附**「范本」下载**（自带说明节、可直接导入的最小台本）与**「技能包」下载**（装进豆包/千问等 AI 助手按规范写台本） |
| `LKH3SegmentGuider` | MiniMax-H3 分段引导（LK） | 一跑 GUIDER：持有分段循环（逐镜条件化 + LoRA + latent 续接），自带 SAMPLER/SIGMAS |
| `LKH3RefineSegments` | MiniMax-H3 二跑分段精修（LK） | 二跑：放大后的整条潜空间逐镜精修（HD 条件化重编码、精修调度、一跑音频原样保留） |
| `LKH3AVLearnedUpscale` | MiniMax-H3 AV学习型放大（LK） | 用 H3 放大检查点做 T8 dense 前向（相位校正栅格，连续倍率可用）；前向默认按分镜边界分批，显存峰值 O(单镜)，长片不随分镜数上涨（`前向分批=整片一次` 可回旧行为） |
| `LKH3AVDecode` | MiniMax-H3 AV解码出片（LK） | 打包 AV 潜空间 → 帧 + 音频 + 成片 mp4。auto 模式：小片张量出帧，超长片（整片输出缓冲 >2GiB，`LKH3_AV_TENSOR_LIMIT` 可调）自动切替身流式落盘——同一次 decode_temporal 调用、数值逐位一致、RAM=一个写块，十分钟片不 OOM。视频编码器默认 `h264_nvenc`（NVIDIA 硬编，速度优先；探测失败自动回退 libx264），可选 libx264 求同 CRF 最佳画质。**每条片自动伴生 `{成片名}_workflow.png`**（首帧画面 + 嵌完整工作流）——拖入 ComfyUI 即恢复该视频的生成工作流 |
| `LKH3LoadFirstPass` | MiniMaxH3 一跑接力（LK） | 从项目束载入草稿（一跑）分段缓存重建打包 AV latent——「草稿→审片→接力二跑」：静音成片解码出草稿，满意后静音草稿解码点队列，接力全程走逐镜缓存 |

分类统一在 `LK/MiniMax H3 Integration`；分段计划插座类型为 `LKH3_H3_SEGMENTS`
（v3.0.0 起启用；旧名 `LANXI_H3_SEGMENTS` 已弃用——旧存档工作流这根线需重连）。

## 标准工作流（一跑，T8 原语分解）

```
LKH3Shot / LKH3ShotGroup ×N ─分镜序列─▶ LKH3Composer ─segments──────▶ LKH3SegmentGuider ─GUIDER┐
                                    │           ├─空白AV模板─▶ SamplerCustomAdvanced ◀─SIGMAS┤
                                    │           │                ▲noise（RandomNoise 原语）  │
                                    │           └─CLIP/VAE────▶ （按需连给引导/精修/解码）    ─SAMPLER┘
                                    │
                                    └（SamplerCustomAdvanced 的 LATENT 输出）─▶ LKH3AVDecode ─▶ 图像 + 音频 ─▶ 保存视频
```

- **LKH3Composer**：`film_prompt` 拼到每个镜头提示词前（主体定义/风格块/`<图片n>` 标签）；
  `aspect`+`megapixels`（默认 0.5MP）定全局画布；`audio_mode`（lock_source / reference_only /
  native）管音频来源；`latent_continue` 开关段间潜空间续接；`range_start/end` 选跑哪些镜头。
  输出的 **空白AV模板**（含 `lk_layout` 布局）直接接 SamplerCustomAdvanced 的 `latent_image`，
  不再需要独立的模板/断环节点。
- **LKH3Shot / LKH3ShotGroup**：时长 1-15s（H3 单镜上限 15s；自动对齐 17n+5 帧网格）；参考媒体走原生连线插座
  （首/尾帧、参考图×6、参考视频×2、参考音频×3）；LoRA 行由前端面板管理
  （序列化在 `shot_json`）。分镜组把 ≤3 镜装进一个节点（分镜 2/3 面板编辑 +
  默认继承主分镜参考），组链首尾相接解除 8 镜上限。
- **LKH3SegmentGuider**：把 SamplerCustomAdvanced 拆出的原语组合成分段循环——
  逐镜条件化 + 逐镜 LoRA + 潜空间续接（上一镜尾部 7 latent token / 22 帧）。
  SAMPLER/SIGMAS 由本节点从同一份 steps/shifts 配方生成（单一事实来源，无独立契约节点）。
  每镜采样器按该镜自己的音频长度重建（整片契约采样器会错切分段张量，见节点描述）。
- **示范工作流**：[`examples/v15_standard.json`](examples/v15_standard.json)——
  全功能实战链：编排 + **矩阵分镜台**收纳分镜 + **文档导入/单镜抽卡** +
  一采（T8 原语分解，6 步蒸馏 σ 表）→ 放大 → 精修 → 解码 + **一跑接力**
  （草稿→审片→接力二跑）。

## 高清化工作流（二跑）

```
一跑 LATENT ─▶ LKH3AVLearnedUpscale（→ ~1080p）─▶ LKH3RefineSegments ─▶ LKH3AVDecode ─▶ 高清成片
                                                                     ▲ segments/CLIP/VAE 从 LKH3Composer 连线
```

- **LKH3AVLearnedUpscale**（唯一放大节点）：H3 放大检查点的 dense 前向
  （相位校正栅格，连续倍率可用），时间维按分镜分批，显存峰值 O(单镜)；
  音频与 `lk_layout` 元数据透传、mask 视频半边随目标画布重采样，额外多
  width/height/report_json 三个信息输出口。2.0× = 0.5MP 基础画布 →
  H3 训练上限 ~1920×1088。二跑解码阶段直接接 **LKH3AVDecode**
  （解码器 decode_mode=auto 会按整片输出缓冲自动分流：≤2GiB 出帧，超限
  自动替身流式落盘成 mp4——长片不会撞内存墙，RAM 恒为一个写块）。
- **LKH3RefineSegments**：逐镜切片精修，条件化按**放大后的画布**重建（参考图 HD 重编码，
  等价 T8 的 HIGH-conditioning）。精修调度为 **native_tail 网格**：取一跑自身调度的尾部、
  从 `coarse_steps` 截断，精修全程**落在蒸馏 LoRA 的训练网格上**（无 OOD）——重绘幅度
  只由 `base_steps`/`coarse_steps` 控制（精修步数 = base − coarse）。入口 σ 控件
  （`refine_entry_sigma`）与其线性爬坡调度已移除（2026-12-04：离网格线性爬坡实测劣化蒸馏模型）。
  噪声来自**全片共享的全局噪声场**按位置切片，邻镜重建相互关联。
  `carry_source`：anchor（固定质量锚点，推荐）/ chained（链式接缝）/ hybrid（锚点+精修尾混合）/ none（诊断）。
  `audio_policy="keep"` 时一跑音频逐位保留（音频与分辨率无关，二跑不重写）。

## 台本工作流（文档导入分镜）

写台本不必从零手搓：面板「范本」一键下载**自带说明节的最小台本范本**
（说明节导入时被解析器忽略，整份文件可直接导入通过校验），改掉示例内容即成
自己的台本；或把「技能包」装进豆包/千问等 AI 助手，让 AI 按规范生成/修订台本
（导入报错时把红色诊断原文贴回给 AI 修——导入端诊断是唯一权威，零漂移回修）。

- 台本只需四部分：一级标题 / 节目简介（≤20 字）/ 外壳（英文七段，字段名逐字
  固定）/ 分镜块（`**分镜块 N · 秒数 s**` + `[Shot N]` 行）。硬规则全为块内
  局部规则：整数秒 1–15（建议 ≤8）、块号连续、每块 ≤2 镜、切点整秒且在块内。
- 导入 = 文档为准整台覆盖（写前有人话确认摘要）；「清空分镜参考=否」可保留
  同序号行参考资产，修订同一部片免重传参考。
- 不需要切块总表与绝对区间：导入只读取每块提示词、整数时长与外壳，时间轴由
  管线自己累计（缺总表只有一条可忽略的黄色警告）。

## 逐镜缓存（项目束，全自动）

无需任何配置：编排节点自动在 `output/LK_H3_projects/` 下按片建缓存束
（束目录全自动，无 UI 控件；换盘/共享缓存设环境变量 `LK_BUNDLE_ROOT`）
——改哪镜只重跑哪镜：

```
{缓存束}/
├─ manifest.json       逐段缓存键（机器读）
└─ segNNN_<键前缀>_first/second.safetensors   分段缓存
```

- **分段缓存**：改哪镜只重跑哪镜。缓存键递归包含上游内容 hash + 参考媒体
  内容 hash——模型/提示词/LoRA/参考/参数任一变化，对应段正确 miss，绝不
  静默用旧数据。`range` 从中间起跑时，**上一镜规格未变**才会载入其尾部
  latent 作续接（接缝与整片一致）；上一镜规格已变（改过未重跑）则触发
  **真值链自动回溯**（2026-11-20）：本轮自动从最近的新鲜上游起跑，先重采
  回溯区间再续接原请求镜——过期上游不再被静默续接，杜绝「改下游+静音上游
  时头部延续旧世代」（锐度锚参考图同源）；回溯区间的镜最终成片反正要重采，
  总账不变。快速预览可设 `LK_CARRY_GENERATION=loose` 退回旧行为。上一镜
  缓存不在（含换画布/换参考导致的尺寸变化）则冷启动，绝不接错形状的尾巴。
- **已知盲区与自救**：模型经 `io.Model` 连线，包无法感知上游检查点/外接
  LoRA 强度的变更（改了不会 miss）。换过这类东西后想让整片缓存重建：
  删除对应束，或设 `LK_SEGMENT_CACHE=0` 跑一轮后恢复。删束不用找目录——
  **编排节点的「🗂 项目束管理…」按钮**列出全部束（画布/镜数/缓存段数/大小/
  最近活动），支持逐束删除与勾选批量删除（队列运行时拒绝；后端只认索引
  在案且带 manifest 的目录，删除不可恢复）。
- **分镜组自动兼容**：「分镜组」节点展平后走同一 plan 通道——逐镜 audio_mode、
  媒体内容 hash、缓存键全部自动生效，无需任何额外配置。
- **身份**：束的身份只含模型/画布/镜数——改某一镜的提示词不会换束；结构变更
  （换模型、改画布、增删镜头）会开新束。
- **全自动清理**：束内容全部可再生。全部束的磁盘占用超过 `LK_BUNDLE_CACHE_GB`
  （默认 16GB，设 0 关闭）按最旧优先**整束删除**；`LK_BUNDLE_CACHE_DAYS`
  可按最后活动时间清理（默认 0 = 关）。
- 开关：`LK_SEGMENT_CACHE=0` 完全关闭缓存（不建目录）。
- 帧层缓存（成片解码提速）：逐镜 uint8 帧缓存随束落盘；容量上限
  `LK_FRAME_CACHE_GB`（默认 32GB，设 0 不设上限），超限按最旧优先删帧缓存
  文件（草稿/精修两条画布链与陈旧代次共存约 17GB/代，32GB 留两代余量）；
  `LK_FRAME_CACHE=0` 整体关闭该臂（回原整片解码）。
- 条件化缓存（精修预构建提速）：每镜条件化 bundle（文本嵌入+参考 latent）按
  prompt/媒体/长度键随束落盘——键不含种子/世代/采样调度，抽卡轮与改调度全量
  重跑逐位命中、零文本编码器/VAE 装载；容量上限 `LK_COND_CACHE_GB`
  （默认 8GB，设 0 不设上限）；`LK_COND_CACHE=0` 整体关闭该臂（回全量重建）。

## 关键机制

- **逐镜懒构建 + `release_clip` 默认关闭**：每镜条件化在采样前即时构建（历史上的
  CLIP 装载/释放节奏）。**不要开启 release_clip**——int8 量化的 32B 文本编码器卸载后
  热重载的量化状态与首次不一致，参考嵌入会退化：表现为**重启后首轮参考正常、之后每轮
  排队参考逐渐丢失**（实测复现）。开启仅省显存，代价是参考稳定性
- **提示词与参考图必须一致**：提示词里的外观/服装/配件描述要和当前接的参考图匹配
  （换参考图后需同步重新生成或改写提示词）——文本描述旧角色 + 图像是新角色 =
  条件化互相矛盾，直接表现为"不像参考、不遵循提示词"
- **参考图尺寸建议 `match`**：参考图按画布面积匹配缩放后再进入条件化（与 T8 官方
  配方一致）。`max` 会把大图原样送入，视觉 token 数暴涨，在新版 comfy 的视觉预算下
  可能被截断
- **节点每队列全新构建**：编排/引导/精修三个管线节点声明 `NOT_IDEMPOTENT`，
  条件化与状态不跨队列复用（杜绝跨运行的脏状态）
- **NaN 防御**：精修的 `context_noise`/`carry_blend` 等浮点输入若因旧画布
  错位收到 NaN/非法值，自动回退默认值并打警告（日志关键词"非有限数值输入"），
  不再污染掩码与调度
- **采样调度日志带阶段标签**：`采样调度(一采镜头N)` / `采样调度(二跑窗口N)` 各自
  打印实际使用的 σ 表——蒸馏 LoRA 只在自家 σ 轨迹上服从条件化，排障时先看这两行
- **LK_debug 诊断（默认关）**：设环境变量 `LK_DEBUG=1` 后，每次运行写入
  `user/LK_debug/`——参考图编码前后的存证 PNG、潜空间统计（`refdbg.jsonl`）、
  参考潜空间回解码存证（`reflatent_*.png`）。参考不像时先看参考潜空间回解码：
  解码出来是本人 = 条件化无罪，问题在采样侧（存证默认关闭防无限落盘）
- **锐度锚（长片防软化）**：**长视频编排**的片级开关。每镜采样后解码上一镜末帧，作为
  本镜的**附加参考图**——时间注意力按上一镜真实锐度匹配，阻断 latent 续接链的
  "逐镜向软漂移"（photocopy 效应，实测把劣化起点从 ~30s 推到 40s+）。与手动参考
  并存（占下一个空闲参考槽，满 9 张时本镜跳过并告警）；开启时自动切回逐镜懒构建。
  级联/落库锚两种续接模式下都可开启（现役锚定规则下不存在混世代冲突）；子集重跑
  的起跑镜会自动解码上一镜存储尾帧作参考，子集采的镜 = 整片在该位置会采的镜。
  改此开关 = 改生成条件化，全部镜头缓存换代重采一次
- **潜空间续接**：上一镜尾部 7 个 latent token（=22 帧）+ 36 音频步写入下一镜头部，
  由 denoise_mask 锁定；输出侧裁掉重复帧，全片逐帧连续
- **打包 AV 潜空间**：视频 [1,24,T,H/16,W/16] + 音频 [1,32,2,T_a] 的 NestedTensor
  （`lk_layout` 记录逐镜布局），是所有采样/放大/解码节点的通用交换格式
- **aimdo 流式装载自愈（torch 2.13 系已知不兼容）**：ComfyUI 动态显存流式的
  流式分配器（aimdo）在显存吃紧时按 OOM 失败而不逐出——症状特征：**torch 显存
  占用极低却报 CUDA OOM**、日志见 `hostbuf_file_reader` 字样、失败位置漂移。
  命中该组合时 LKH3 在包加载期把**整个进程**切到经典 estimate-based 装载
  （= `--disable-dynamic-vram` 的进程级等价物）。实测混合模式不可行：aimdo 对
  流式模型全局征用显存池，经典装载的模型只分到几十 MB 显存（20GB DiT 曾被压到
  66MB 可用 → 全量离场 + 209 次 pin 失败）。同进程的非 LK 工作流也会走经典
  ——这是预期行为：该组合下流式本身就是坏状态。设环境变量
  `LK_DYNAMIC_VRAM=1` 重启可保留流式（诊断用 / 上游出修复版后用）。
  **推荐环境：PyTorch 2.12.x+cu130**——aimdo 流式在该版本完整可用（实机
  验证：21 镜精修全片 37 分钟、~20s/步、零 OOM），守卫在 2.12 上自动沉默
  （判据 torch ≥ 2.13）。torch 2.13 用户则由守卫兜底走经典装载（精修约慢
  2×），或主动加 `--disable-dynamic-vram`，两者行为一致。
- **成片交付出口卸载（稳定性）**：AV 解码节点整片交付完成后自动卸载全部
  模型并清空缓存（`unload_all_models` + `soft_empty_cache`）——下一条排队
  的工作流从干净内存起步。修复一个可复现的原生崩杀：精修全片留下 ~32GB
  offload 权重常驻后，**同进程下一条工作流**首次大模型读会在脏内存态上崩死
  （0xC0000005）。审片切片解码不卸载（审片→精修循环不应每轮白付 DiT 重载）；
  下一条工作流本来就要重读模型，代价仅数秒。设 `LK_EXIT_UNLOAD=0` 关闭。
  验证：每部片交付后见「成片交付完成：已卸载全部模型」日志行。
- **提示词优化器 SSRF 门与自建端点**：优化器只向内置服务商主机发请求
  （https、443 端口）——指向其他主机的 `api_url` 会被回落到该服务商预设并
  告警。要用自建端点（llama.cpp server / one-api 网关 / LM Studio），把主机名
  写进环境变量 `LK_PROMPT_API_HOSTS`（逗号/分号/空白分隔；只写主机名或 IP——
  不带 scheme/端口/路径/userinfo 的写法一律不认）。名单内主机可用明文 http 与
  任意端口（本地推理服务多为明文 http）；scheme 仍限 http/https。这是机器主人
  的知情逃生口——风险自负，改完重启 ComfyUI 生效。
- **pi-H3 少步蒸馏适配器（`pi_flow` 调度档）**：斯坦福+Luma 的 pi-H3 1.5
  （pi-Flow v2 蒸馏，2/4 步，轨迹近直线）已做成包内原生兼容——**零 piFlow 包
  依赖**（调度公式与 diffusers→comfy 适配器键映射自带，与官方 `Load LakonLab
  Adapter` 行为逐位等价，见 `gh/adapter.py`）。用法：①上游 UNETLoader 换
  `minimax_h3_fl2va_pruned_int8_convrot.safetensors`（适配器对该基模训练）；
  ②分镜台 LoRA 行加 `pi_h3_1_5_4step_adapter.safetensors`（可与风格 LoRA
  共存，按行序应用）；③一跑引导与二跑精修的调度都选 `pi_flow`、采样器选
  `euler`（pi_flow 档强制走 comfy 原生 FLOW_AV 路由，与 `dual_clock_euler`
  不配对时自动翻转并告警）；④精修 base/coarse 建议 `4/2`（pi-H3 网格
  `[1.0, 0.968, 0.9, 0.667, 0]` 的截尾 = 适配器自己的训练步位，重绘幅度
  口径与 T8 完全一致）。调度换档 = spec 换键：T8 与 pi-H3 配方可逐镜共存
  于同一束，切换不破坏存量缓存。步数不在 {2,4} 可跑但质量不保证（软提示）。
  DWD 适配器（含 `dwd_*` 键）与量化适配器明确报错指路（需专用解码链，二期）。
  pi-H3 对短/松散 prompt 明显劣化——喂台本真实 spec（MiniMax 官方长文格式）。
  稀疏注意力（Sol-Attn/Spark）未接：comfy 内置 `Model Sparse Attention`
  节点缺内核时自动全程 dense，画质无混淆项，纯步数收益不受影响。

## 安装

### 方式一：ComfyUI Manager（推荐）

Manager → **Custom Nodes Manager** → **Install via Git URL**，粘贴：

```
https://github.com/nohave1688-k/comfyui-minmaxh3-lk
```

Manager 会克隆仓库并自动安装 `requirements.txt` 中的依赖。

### 方式二：手动 git clone

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/nohave1688-k/comfyui-minmaxh3-lk.git
```

重启 ComfyUI。如需手动补依赖：

```bash
pip install -r ComfyUI/custom_nodes/comfyui-minmaxh3-lk/requirements.txt
```

### 依赖说明

- 硬依赖（`requirements.txt`，Manager 自动安装）：safetensors / numpy / Pillow /
  sentencepiece / transformers≥4.49 / accelerate / imageio-ffmpeg≥0.6.0（torch 由 ComfyUI 提供）
- 需要 MiniMax H3（Ref2VA 混合）模型文件放置于 ComfyUI 常规模型目录
- **二跑放大必需** H3 放大检查点
  `models/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`
  （T8 发布的 latent upscale 检查点）——缺失时节点下拉会回落到该默认名并在运行时
  明确报错（v2.0.1 起插值放大节点已移除，这是唯一的二跑放大路径）

## 升级与工作流兼容性

- 节点定义只来自安装的代码：**git 更新 → 重启 ComfyUI → 浏览器 Ctrl+F5**，三步完成升级，
  所有工作流的节点定义随之刷新；工作流文件只保存连线与控件数值
- **v3.0.0 分段计划插座类型更名** `LANXI_H3_SEGMENTS` → `LKH3_H3_SEGMENTS`：
  打开旧存档工作流时「分段计划」连线会断开——把 编排→引导/放大/精修 方向的
  分段计划线**重新连一次**即可（节点、控件与其他连线不受影响；每个画布几根线）
- **v3.0.0 文档导入输出口更名「全片提示词」**（原「外壳提示词」）：显示名改名
  不影响已有连线（按槽位序号连接）
- **v2.0.1 移除了 `LKH3AVUpscale`**（插值放大）：放大路径唯一化为
  `LKH3AVLearnedUpscale`（学习型，需 `models/latent_upscale_models/` 下的 H3 放大
  检查点）。打开含插值节点的旧工作流会提示节点缺失——把放大节点的连线原样
  改接学习型放大即可（latent 输出契约相同，scale_by 对应填入）
- **流式落盘解码已并入 `LKH3AVDecode`（decode_mode 控件）**：小片出帧、超长片
  自动替身流式落盘（同一次 decode_temporal 调用，数值与张量路径逐位一致）；
  含已删除 `LKH3AVDiskDecode` 节点的旧工作流请改用 `LKH3AVDecode`
- v1.3.0 移除了 `LKH3ReferenceFocus`：打开含这个节点的旧工作流会提示节点缺失——
  参考照片直接接入分镜的参考插座即可
- v1.2.0 起二跑精修的 `放大模型`/`放大倍率`（内部学习型放大）已移除——放大统一走
  外接放大节点（当时的 `LKH3AVUpscale` 插值——v2.0.1 起已移除，
  现统一走 `LKH3AVLearnedUpscale` 检查点 dense 前向）。
  **打开旧工作流若见 `续接头重加噪 = NaN` 或 `精修去噪强度 = 1.00`，
  说明该画布是旧槽位时代的存档**：重新从放大节点连线、或对照 V15 模板（v15_standard.json）核对精修控件值
  （`context_noise 0.15`）。包内已有 NaN 防御——错位值会回退
  默认并打警告（日志关键词"非有限数值输入"），不会静默出坏图
- 控件纪律：**新增只允许尾插**；删除必须带 onConfigure JS 迁移 + 发布注记
  （v3.1.0 的精修调度/入口σ 控件移除即按此执行——旧画布载入时自动迁移，无需手动修）

## 更新日志 / Changelog

**v3.1.0**
- **二采重绘控制精简为唯一路径**：删除 `refine_schedule` + `refine_entry_sigma`
  控件——重绘幅度只由 `base_steps`/`coarse_steps` 控制（native_tail 网格截尾，
  全程 on-grid）。absolute_linear 经蒸馏模型实测劣化画质（用户实测裁决）。
  旧画布载入时自动迁移（否则错位的入口 σ 值会静默落进 `carry_blend`）。
  缓存注记：入口 σ 恰为 0.30 的画布精修缓存键零失效；其他画布升级后首轮
  二采全量重采一次（被删值在 native_tail 下本是死旋钮——输出配方毫无变化，
  一次性代价）。

**v3.0.0（大版本更新）**

- **文档导入分镜按「导入即结果」重置**：解析期诊断（error 挡导入 / warning
  高亮）；导入 = 文档为准整台覆盖，写前一句人话确认（行数变化/删除范围/
  资产清除/外壳换代/换束提示），写后逐字核对、不一致自动回滚。**台本最小
  规范** = 一级标题 + 节目简介（≤20 字）+ 外壳英文七段 + 整数秒分镜块——
  无需切块总表与绝对区间（管线只读取提示词/时长/外壳，时间轴自己累计），
  剩余硬规则全为块内局部规则（整数秒 1–15、块号连续、每块 ≤2 镜、切点整秒
  在块内），AI 生成不再有跨块累计算术负担
- **面板新增「范本」下载**：自带说明节的自解析范本（说明节导入时被解析器
  忽略，整份文件可直接导入通过校验）；round-trip 守卫测试锁范本↔解析器同步
- **面板新增「技能包」下载**：Agent Skills 兼容格式（`lk3-script-doc.zip`），
  装进豆包/千问等 AI 助手即可按规范生成/修订台本；导入报错把诊断原文贴回
  AI 修 = 零漂移回修闭环；不支持装包的平台把 SKILL.md 正文贴为前置指令即可
- **文档导入输出口更名「全片提示词」**（原「外壳提示词」）：连线语义一目
  了然；按槽位序号连接，已有连线不受影响
- **破坏性：分段计划插座类型更名** `LANXI_H3_SEGMENTS` → `LKH3_H3_SEGMENTS`：
  旧存档工作流该连线断开需重连一次（见「升级与工作流兼容性」）
- **音频接缝治理收敛**：消音谷沿软化 v2（时长不变、不拼接、洞长下限 + 恢复
  沿硬恢复）；治愈循环 bug 根治（双条件无缝不变量——剪辑点下游不再每轮重
  治愈）；锚点承接降级（代次推进键失配时按台账旧键读 + 视频钉死走治愈，
  一代次一轮收敛、旧键文件保留可切回）；抽卡轮治愈顺延（defer 轮零成本）
- **解码帧缓存（提速）**：双侧上下文协议逐位全等的逐块流式解码帧缓存——命中
  读缓存零解码、miss 协议解码、认证门兜底整片回退（升级零失效）；放大 hop
  键重盖/剥键（堵「换模型命中脏帧」洞）
- **多轮深审修复批**：rehash 键位归一（0 基台账×1 基镜号曾致抽卡第二轮卡死）、
  治愈 pin_foot 方向反转、cache_off NameError、章遮蔽、路由不收敛、二采再生
  死代码、匹配闸门旁路、帧缓存臂相位错位等 P0/P1 项全部处置（测试 30 文件全绿）

**v2.1.0**

- **新增 `LKH3ShotMatrix` 矩阵分镜台**：整片分镜收纳在一个节点——面板为
  网格分镜表（首帧缩略图 + 时长 + 媒体图标），编辑走 DOM 弹窗（‹› 翻镜
  带上一镜尾/下一镜头上下文条），无镜数上限；输出与分镜组同型串接
  Composer 的「分镜序列」
- **静音 = 软删除**：分镜保持原位（位置与片身份都不变），队列时以 1 秒
  空镜占位（prompt 空 = 继承全片提示词的空镜语义），原内容完整保留、
  解除静音即恢复；本轮其余镜缓存全不动，其下游下轮按新 stub 世代收敛
  重采一次（锚点最新写入获胜）。硬删除会改变片身份（镜数变化 → 换缓存
  束）导致整片重采——缓存敏感的删镜请用静音
- **新增 `LKH3ShotRehash` 单镜抽卡**：重跑镜号表（`7,12,14-20` 单个与区间
  混合，中英文标点/全角数字均可、非法项静默忽略）× 三模式——抽卡（每轮
  队列自动新 take，台账跨轮记忆，无需管理任何数字）/ 定格当前 take（默认
  安全档：残留表全命中）/ 初稿（回原版）。只换代表内镜，其余镜缓存全命中；
  AV 解码出片的「解码范围=审片」自动切出本轮重跑镜（零录入）
- **新增 `LKH3DocImport` 文档导入分镜**：格式性台本文档（md/txt/docx，
  utf-8/utf-16/gbk 自动识别）一键导入矩阵分镜台 + Composer 全片提示词。
  解析期诊断（error 挡导入 / warning 高亮）；导入 = 文档为准整台覆盖，
  写入前一句人话确认（行数变化/删除范围/资产清除/换束提示），写后逐字
  核对、不一致自动回滚。节点上的「清空分镜参考」开关（默认是）：切到否 =
  同序号行保留参考图/参考音频/首尾帧/LoRA/静音——修订同一部片的文档时
  免重传参考；导入全新脚本保持默认是，否则旧参考错挂新片污染条件化
- 参考媒体文件缺失不再炸节点：矩阵分镜台逐槽位跳过并按行归属告警；
  参考视频增加存在性预检（原 dangling 对象会带病参与、失败延后到采样期）
- **镜内消音洞软化（opt-in）**：生成音频偶发硬截断数字静音洞（195ms 实锤）
  → 解码时软化洞沿（时长不变）。**默认关闭**：实机 A/B 发现语音→笑声/掌声
  的过渡谷与缺陷洞在判据下同签名（观众声起始被误判静音）——疑似该缺陷的
  片子可在队列前设 `LK_MUTE_REPAIR=on` 按片启用
- **时长范围收紧 2–30s → 1–15s**（H3 单镜上限 15s）：存量画布 >15s 的镜
  载入即被钳到 15（该镜规格变化 → 本镜重采一代）；静音空镜占位同步
  2s → 1s（静音镜本镜重采一次）。1s 镜实际成片约 0.7s 视频（39 帧 =
  12 个视频 token，裁掉 7-token 续接头后仍余 5 token；网格不变量不受影响，
  裁剪量恒为 7）——比 2s 镜短一档的实验性下限

**v2.0.1**

- **恢复 `LKH3AVDiskDecode`（流式落盘解码，三审加固版）**：按模型自身时间
  分块协议逐块流式解码（RAM 以单个解码块为界，成片时长不再受内存限制），
  分段 H.264 编码与 GPU 解码流水线并行，stream-copy 拼接整片 MP4；
  音频解码同样分块限峰 + 内容缓存（两跑拓扑下不重复解码），并新增
  **显存台账**（逐阶段峰值/token 成本，用户可据此测算自己硬件的工作点上限）
- **移除 `LKH3AVUpscale`（插值放大），放大路径唯一化为学习型放大**：
  两套放大并存只增加理解成本；插值是学习型的严格子集场景（无检查点依赖），
  而学习型检查点本就是包的推荐路径。`upscale_in_segments` 行为由学习型放大
  的"前向分批=按分镜"原生覆盖

**v2.0.0（大版本更新）**

- **节点收敛为 8 个**：移除短暂回归的 `LKH3AVDiskDecode`（流式落盘解码）——
  解码统一走 `LKH3AVDecode`（两跑标准工作流口径，全链路实测验证）
- **RefMod 子系统彻底移除**（16 个未注册节点 + reference_tools，约 5000 行）：
  参考照片直接接入分镜的参考插座，包结构大幅瘦身
- **新增 `LKH3ShotGroup` 分镜组**：≤3 镜一组，分镜 2/3 面板编辑 + 默认继承主分镜
  参考，组链首尾相接解除 8 镜上限；与逐镜缓存/逐镜 audio_mode 自动兼容
- **新增 `LKH3AVLearnedUpscale` 学习型放大**：H3 放大检查点 dense 前向（相位校正
  栅格，连续倍率可用），时间维按分镜分批，显存峰值 O(单镜)；附测试套件
- **新增锐度锚**：每镜采样后解码末帧作下一镜附加参考，阻断长片逐镜向软漂移
  （photocopy 效应，实测把劣化起点从 ~30s 推到 40s+）
- **项目束缓存系统**：逐镜性能缓存全自动（改哪镜只重跑哪镜、缓存键递归含内容
  hash、超限 `LK_BUNDLE_CACHE_GB` 整束自动清理）
- **前端面板大改**：分镜组支持、全局编号引擎修复、参考媒体与 LoRA 行对齐后端
  展平口径；中英 locale 全面同步
- 新增测试：学习型放大套件（`tests/test_learned_upscale.py`）

**v1.3.0**

- 项目束退化为**纯逐镜性能缓存**：目录自动生成（`output/LK_H3_projects/`），
  束内容全部可再生；移除复现说明/参考媒体副本/「接回」入口（复现工作流放弃）
- `LKH3ReferenceFocus`（参考聚焦）移除：参考照片直接接分镜的参考插座
- 前端：全局编号引擎修复（直接接编排的组误判「未接编排」）+ 分镜卡编号
  对齐后端展平口径（空主镜不占号）
- 诊断：参考潜空间回解码存证加形状守卫（不再每镜报 PIL 错误）

**v1.2.0**

- 新增 `LKH3AVDiskDecode`：逐段解码 + ffmpeg 增量编码，长片不再撞整片解码的内存墙
  （v2.0.0 起移除，解码统一走 `LKH3AVDecode`）
- 二跑精修移除内部学习型放大——放大统一走 `LKH3AVUpscale` 外接节点（该插值节点 v2.0.1 起已移除，现走 `LKH3AVLearnedUpscale`）
- `release_clip` 默认改为 **false**：int8 量化 32B 文本编码器卸载后热重载会退化参考嵌入
  （首轮正常、后续排队参考丢失，实测复现）
- 一采/二跑改为**逐镜懒构建**（条件化构建节奏回到参考无退化的历史行为）
- 编排/引导/精修声明 `NOT_IDEMPOTENT`：管线状态不跨队列复用
- NaN 防御、逐镜懒构建、调度日志阶段标签（`一采镜头N`/`二跑窗口N`）、
  `user/LK_debug/` 参考编码前后存证与统计（`refdbg.jsonl`）

**v1.1.0 及更早**

- T8 式两跑高清化（一采分段引导 + `LKH3AVUpscale` + 二跑分段精修）、参考聚焦、
  打包 AV 潜空间契约、提示词优化器、中英文面板

## 结构

```
gh/            引擎（编排/分镜、条件化、双时钟采样、预构建循环、精修、AV解码/落盘解码、提示词优化、项目束、学习型放大、文档导入）
web/js/        统一前端面板（分镜组 LoRA 行、参考媒体、提示词优化器、矩阵分镜台、文档导入）
locales/       中文语言包（nodeDefs.json 按节点/输入名组织；英文=代码 schema 基线）
tests/         测试（落盘解码流式等价、学习型放大、条件化哨兵结构钉、端口命名、文档导入/范本/技能包）
examples/      示范工作流（v15 全功能实战链）+ 台本范本（script_template.md）+ 台本技能包源（doc_skill/）
docs/          图片素材
```

## API 路由

`/lk/minimax_h3/loras`（LoRA 列表）、
`/lk/minimax-h3/prompt-optimizer/*`（提示词优化器配置/模型/状态）、
`/lk/minimax_h3/doc_import/parse`（台本解析）、
`/lk/minimax_h3/doc_import/template`（台本范本下载）、
`/lk/minimax_h3/doc_import/skill`（台本技能包下载）。

## 增量开发

- 分镜数据契约：`gh/nodes.py` 的 shot 计划构建与前端 `web/js/minimax_h3_unified_v3.js`
  的 `shot_json` 序列化需同步
- **widget 纪律：新增只增不换序**——工作流按位置回填控件数值，删除/重排会让旧画布
  错位；删除仅允许「onConfigure JS 迁移 + 发布注记」配套执行（范式见 v3.1.0 的
  精修调度控件移除），否则弃用控件保留 no-op 默认值
- 新增输入/输出记得同步 `locales/zh/nodeDefs.json`（英文显示名=代码 schema 基线；
  中文条目按输入名与输出索引组织，缺失时回退英文）
- 采样语义改动先读 `gh/long_video.py` 的 `run_long_video` / `run_refine_segments`
  与 `gh/sampling.py` 的双时钟实现；二跑调度的 T8 对齐依据写在节点 tooltip 与
  `run_refine_segments` docstring 里

## 致谢 / Credits

- **[T8mars / comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)**：
  两跑高清化配方、原语分解式一跑形态、精修入口去噪参数的出处

向开源致谢：**LK 包是在 T8 的工作基础上促成的。**

## 许可证 / License

[MIT](LICENSE)。
