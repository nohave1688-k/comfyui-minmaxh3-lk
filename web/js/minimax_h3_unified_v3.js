// MiniMaxH3 LK long-video studio frontend.
//
// The segment editor is rendered entirely with ComfyUI's native widget
// language: standard litegraph widgets (combo / number / toggle / button /
// multiline text) for every scalar control, plus one canvas-drawn widget per
// segment for the reference chips row. No in-node DOM overlay is installed,
// so other extensions see and hit-test plain widgets like on any native node.
//
// Segment data still flows to the backend through the hidden `segments_json`
// STRING widget (schema unchanged), so existing workflows keep loading.
import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";

const NODE = "LKH3Studio";
const RH_NODE_IDS = [
    NODE,
    "LKH3Settings",
    "LKH3Shot",
    "LKH3Shots",
];
const WIDTH = 500;
const ASPECTS = {
    adaptive: null,
    "16:9": 16 / 9, "9:16": 9 / 16, "3:2": 3 / 2, "2:3": 2 / 3, "4:3": 4 / 3,
    "3:4": 3 / 4, "1:1": 1, "21:9": 21 / 9,
};
const imageSlots = ["first_frame", "last_frame", ...Array.from({ length: 9 }, (_, i) => `ref_image_${i + 1}`)];
const videoSlots = Array.from({ length: 3 }, (_, i) => `ref_video_${i + 1}`);
const audioSlots = ["hybrid_audio", ...Array.from({ length: 3 }, (_, i) => `ref_audio_${i + 1}`)];
const mediaSlots = [...imageSlots, ...videoSlots, ...audioSlots];
const MAX_SEGMENTS = 8;
const MAX_SEG_IMAGES = 6;
const MAX_SEG_VIDEOS = 2;
const MAX_SEG_AUDIOS = 3;
const MAX_SEG_LORAS = 4;
const SEGMENT_LORA_ROUTE = "/lk/minimax_h3/loras";

const DOM_TRANSLATIONS = {
    "adaptive": "自适应",
    "match": "匹配",
    "1.2x": "1.2倍",
    "1.5x": "1.5倍",
    "2x": "2倍",
    "max": "最大值",
    "Mute video": "不参考音频",
    "Unmute video": "参考音频",
    "None": "无",

    "Refresh": "刷新",
    "Loading": "加载中",

    "Add LoRA": "＋ LoRA",
    // Long video segment editor
    "Long video segments": "长视频分段",
    "Segment": "分段",
    "Segments": "分段数量",
    "Duration (seconds)": "时长（秒）",
    "Prompt": "提示词",
    "Reference media": "参考素材",
    "Run": "运行",
    "Skipped": "跳过",
    "Copy previous": "复制上一段",
    "Remove segment": "删除分段",
    "Segment prompt: click a reference chip to insert its tag": "分段提示词：点击素材标签插入标记",
    "First frame": "首帧",
    "Last frame": "尾帧",
    "Picture": "图片",
    "Video": "视频",
    "Audio": "音频",
    "(none)": "（无）",
    "LoRA stack (model strength)": "LoRA 栈（模型强度）",
    "Model strength": "模型强度",
    "Refresh LoRA list": "刷新 LoRA 列表",
    "No LoRA found: check ComfyUI/models/loras, then click the refresh button.": "未找到 LoRA：请确认 ComfyUI/models/loras 下有文件，然后点刷新按钮。",
    "Run range": "运行范围",
    "Start": "起",
    "End": "止",
    "Latent continuation": "潜空间链接",
    "Latent continuation is ON: the previous segment's last 7 latent tokens are carried into the next segment; no first-frame keyframe and no pixel overlap are used.": "潜空间续接开启：上一段最后 7 个 latent token 带入下一段；不使用首帧关键帧和像素重叠。",
    "Latent continuation is OFF: segments are joined with a hard cut and no seam blending.": "潜空间续接关闭：各段直接硬切，不做接缝融合。",
    "Shots 1-4": "镜头组 1–4",
    "Shots 5-8": "镜头组 5–8",

    // ── 英文默认化改造（Manager 重审③）：表键=代码内联英文，值=原中文文案 ──
    "Adaptive": "自适应",
    " (linked)": "（连线）",
    "Follow composer": "跟随编排",
    "Lock source audio": "锁定原声",
    "Reference only": "仅参考",
    "Native generation": "原生生成",
    "Audio mode": "音频模式",
    "strength": "强度",
    "— (empty, not queued)": "—（空行不参与）",
    "Shot": "分镜",
    " (unwired)": "（未接编排）",
    "Drag the badge onto another shot card to swap order": "拖拽徽章可与其它分镜卡换序",
    "Main": "主",
    "Audio reference mode: how this shot's generated audio treats the reference audio (Follow composer = use the composer node's global setting)":
        "音频参考模式：本镜生成的音频如何对待参考音频（跟随编排 = 沿用编排节点的全局设置）",
    "Audio reference mode": "音频参考模式",
    "Inherit main shot": "继承主分镜",
    "Standalone": "独立",
    "Reference media: whether this shot's ref images/videos/audio follow the main shot (Inherit main shot) or use the standalone references uploaded via buttons (Standalone)":
        "参考内容：本镜的参考图/视频/音频沿用主分镜（继承主分镜）还是用按钮上传的独立参考（独立）",
    "Segment prompt (appended after the film-wide prompt)…": "分段提示词（叠加在全片提示词之后）…",
    "Remove": "移除",
    "+ LoRA": "＋LoRA",
    "Drag to reorder, click × to remove": "拖拽可排序，点击 × 移除",
    "+ Picture": "＋图片",
    "+ Video": "＋视频",
    "+ Audio": "＋音频",
    "+ First frame": "＋首帧",
    "+ Last frame": "＋尾帧",
    "Refs: follow the upstream chain context (default). Click a card then press Ctrl+V on empty space to paste a screenshot into refs (pasting inside the prompt box = text). Standalone refs take priority over inheritance.":
        "参考：跟随上游链上下文（默认）。点击卡片后在空白处 Ctrl+V 粘贴截图进参考（提示词框内粘贴 = 文字），独立参考优先于继承。",
    "Refs: inherit from the main shot (same as main). Click a card then press Ctrl+V on empty space to paste a screenshot into refs (pasting inside the prompt box = text). Standalone refs take priority over inheritance.":
        "参考：继承主分镜（与主分镜相同）。点击卡片后在空白处 Ctrl+V 粘贴截图进参考（提示词框内粘贴 = 文字），独立参考优先于继承。",
    "+ Add shot": "＋ 添加分镜",
    "3-shot limit reached (a shot group holds at most 3 shots per project bundle; for more, drop another shot group and butt the ranges together).":
        "已达 3 镜上限（一个项目束分镜组最多 3 镜；需要更多请再拖一个分镜组首尾相接）。",
    "Delete": "删除",
    "Preview failed to load: ": "预览加载失败：",
    "Reference": "参考",
    "Ref · video": "参考·视频",
    "Inherited from": "继承自分镜",
    "Previous image": "上一张",
    "Next image": "下一张",
    "Shot in this board": "本台分镜",
    "Muted": "已静音",
    "Previous shot": "上一镜",
    "Next shot": "下一镜",
    "Close (Esc)": "关闭（Esc）",
    "(no prompt)": "（无提示词）",
    "·muted": "·静音",
    "Duration (seconds, 1-15)": "时长（秒，1-15）",
    "Audio reference mode (Follow composer = use the composer node's global setting)": "音频参考模式（跟随编排 = 沿用编排节点的全局设置）",
    "Reference mode": "参考模式",
    "Follow main shot": "跟随主镜",
    "Follow previous shot": "跟随上一镜",
    "Main shot": "主镜",
    "inherited from the upstream chain": "继承自上游链",
    "This shot has its own refs — standalone (own refs always win). Delete all of them to bring back the follow mode.":
        "本镜已有自有参考——独立（自有参考优先于一切模式）。删光全部自有参考后恢复跟随模式。",
    "Reference mode: Follow main shot = reuse the board's first shot that declares refs (shown on tiles and here). Follow previous shot = reuse the nearest preceding shot that declares refs (skips refless shots — relink one row straight to any earlier declarer). Standalone = only this shot's own uploads. Old canvases: \u201cfollow nearest\u201d rows map to Follow previous shot bit-for-bit (upgrade resamples nothing); new shots default to Follow main shot.":
        "参考模式：跟随主镜 = 沿用台上第一个声明参考的镜（卡片与弹窗均明示当前主镜）。跟随上一镜 = 沿用前方最近声明参考的镜（跳过无参考行——单行重锚直达任意前置声明者）。独立 = 只用本镜自己上传的参考。旧画布：「跟随就近」行逐位映射为「跟随上一镜」（升级零重采）；新行默认「跟随主镜」。",
    "Adopt all as this shot's refs": "全部接管为本镜参考",
    "Copy the whole inherited set into this shot's own refs (file names only — nothing re-uploads). The shot then reads standalone; shots following the main shot are untouched.":
        "整个继承集拷入本镜自有参考（只拷文件名——零重传）。本镜随即按独立显示；跟随主镜的镜不受影响。",
    "Replace this inherited item: pick a file — the whole inherited set is adopted into this shot with just this item swapped (no re-upload of the rest; the shot then reads standalone, shots following the main shot are untouched)":
        "换此继承项：先选文件——整个继承集拷入本镜、仅替换这一项（其余零重传；本镜随即按独立显示，跟随主镜的镜不受影响）",
    "from upstream": "来自上游",
    "Upstream wired shot declares refs (tensor names invisible to the panel) — inheritance is live at queue time, per-item adopt is unavailable here.":
        "上游散点镜已接线声明参考（张量文件名前端不可见）——队列时继承照常生效，此处接管不可用。",
    "Some wired sources are tensor-only (their names are invisible here) — the queue inherits them too; they are not shown in this list.":
        "部分连线源是纯张量（文件名前端不可见）——队列时同样会继承，此处未列出。",
    "No ref source found on the board or the upstream chain — this shot queues with no refs.":
        "台上与上游链均无可继承的参考——本镜出片时无参考。",
    "Make following shots follow this one": "让后续镜跟随本镜",
    "Scene re-anchor: following shots that have no refs of their own (up to the next shot with refs) switch to Follow previous shot, so they follow this shot's refs. Explicit action by design — main-shot followers are never auto-captured. Each switched shot resamples once; rows after the next declarer are untouched.":
        "换场重锚：后续无自有参考的镜（到下一个带参考的镜为止）切为「跟随上一镜」，从而跟随本镜的参考。显式动作是设计使然——跟随主镜的镜绝不被自动捕获。每个被切换的镜重采一次；下一声明源之后的行不受波及。",
    "Switch": "切换",
    "following refless shot(s) to Follow previous shot? Each switched shot resamples once; shots after the next shot with refs stay on their mode.":
        "个后续无参考镜切为「跟随上一镜」？每个被切换的镜重采一次；下一带参考镜之后的行保持原模式。",
    "This shot's prompt (appended after the film-wide prompt)…": "本镜提示词（叠加在全片提示词之后）…",
    "LoRA list not loaded yet (becomes available automatically)": "LoRA 列表未加载（稍后自动可用）",
    "Click to preview": "点击预览",
    " (plays)": "（播放）",
    "Click anywhere outside a tile to finish editing (changes apply immediately). Press Ctrl+V on empty space to paste a screenshot into refs (pasting inside the prompt box = text).":
        "点击 tile 外任意处即完成编辑（改动即时生效）。在空白处 Ctrl+V 可粘贴截图进参考（提示词框内粘贴 = 文字）。",
    " Wheel layers: scrolling inside an edit box scrolls its content, anywhere else (incl. panel edges) zooms the canvas, Ctrl+wheel forces zoom.":
        "滚轮分层：编辑框内滚动内容，其余（含面板到边）缩放画布，Ctrl+滚轮强制缩放。",
    "Muted rows are read-only. Unmuting restores the original prompt/media/LoRAs as they were.": "静音行只读。解除静音后原提示词/媒体/LoRA 原样回来。",
    "Restore this shot": "恢复此镜",
    "Unmute: this shot regains its original content (this shot resamples once; with anchor continuation other shots' caches are untouched)":
        "解除静音：本镜恢复原内容（本镜重采一次；锚点续接下其余镜缓存不动）",
    "Done": "完成",
    "Click to open the edit modal · drag a card onto another to swap order (relocated shots resample)": "点击打开编辑弹窗 · 拖动卡片可与其它分镜换序（涉及位置的分镜会重采）",
    "Empty row, not queued": "空行不参与",
    "drag the card onto another to swap order": "拖动卡片可与其它分镜换序",
    "unwired — numbering is local order": "未接编排——编号为本地序",
    "Muted rows queue as a 1s stub; this shows the restored duration": "静音行队列时以 1s stub 占位；此处显示恢复后的时长",
    "Duration (seconds, adjust with ◀ ▶)": "时长（秒，◀ ▶ 直接调整）",
    "Muted row duration locked (adjustable after restore)": "静音行时长锁定（恢复后可调）",
    "Duration -1s (this shot resamples once)": "时长 -1s（本镜重采一次）",
    "Duration +1s (this shot resamples once)": "时长 +1s（本镜重采一次）",
    "(empty shot — fill a prompt or upload refs to join the queue)": "（空镜——填提示词或上传参考后参与队列）",
    "(no reference media)": "（无参考媒体）",
    "Mute (soft delete): queued as a 1-second empty shot, original content kept. With anchor continuation only this shot's cache changes; with chained continuation later shots cascade-resample":
        "静音（软删除）：队列时以 1 秒空镜占位，原内容保留。锚点续接下缓存只在本镜变；链式续接下其后镜级联重采",
    "Click a tile to edit · hover for the full prompt · top-right 🔇 mute (cache-safe) / × delete (whole film re-bundles)":
        "点击 tile 编辑 · 悬停看提示词全文 · 右上角 🔇 静音（缓存安全）/ × 删除（整片换束）",
    "Inside the modal ‹› moves between shots with previous-shot-tail / next-shot-head context strips. Mute = soft delete: 1-second empty shot placeholder, original content kept, cache-safe under anchor continuation, restorable; delete = the whole film re-bundles and resamples.":
        "弹窗内 ‹› 翻镜带上一镜尾/下一镜头上下文条。静音 = 软删除：1 秒空镜占位、原内容保留、锚点续接下缓存安全，可恢复；删除 = 整片换束重采。",
    "Matrix storyboard": "矩阵分镜台",
    "shots": "镜",
    "muted": "静音",
    "Target matrix storyboard no longer exists (deleted from canvas?)": "目标矩阵分镜台已不存在（从画布删除？）",
    "Matrix panel unreachable (node not rendered)": "矩阵面板不可达（节点未渲染）",
    "Document exceeds the": "文档超过",
    "size limit": "上限",
    "Parsing…": "解析中…",
    "Parse failed": "解析失败",
    "Parsed": "已解析",
    "blocks": "块",
    "errors": "项错误",
    "warnings": "项警告",
    "validation clean": "校验干净",
    "Parse request failed: ": "解析请求失败：",
    "row count": "行数",
    "Select and parse a document first": "先选择并解析文档",
    "There are": "存在",
    "error-level diagnostics (see the list below); fix the document before importing": "项 error 级诊断（见下方列表），修正文档后再导入",
    "The remembered target board (#": "记忆的目标矩阵台（#",
    ") no longer exists and the canvas has multiple matrix boards — re-pick in the dropdown below": "）已不存在且画布有多台矩阵——请在下方下拉重选",
    "Bind a target matrix storyboard first: connect the \u201cbind matrix board\u201d wire, or pick in the dropdown below":
        "先绑定目标矩阵分镜台：连「绑定矩阵台」线，或在下方下拉选择",
    "Document has no valid shot blocks — import refused (to clear the board, delete rows manually)": "文档没有有效分镜块——拒绝导入（要清空台面请手动删行）",
    "Matrix panel unreachable — import aborted": "矩阵面板不可达——导入中止",
    "Target matrix storyboard no longer exists": "目标矩阵分镜台已不存在",
    "Will import: current": "将导入：当前",
    "shots -> document": "镜 → 文档",
    "shots · total duration": "镜 · 总时长",
    "document wins": "文档为准",
    "⚠⚠ Shell changed — after import the WHOLE FILM resamples (the shell is spliced into every shot's prompt and into cache keys, ":
        "⚠⚠ 外壳已变更——导入后【全片】所有镜头将重采（外壳拼接进每镜提示词并进缓存键，",
    "shots without an orange frame in the matrix resample too). To change only individual shots = change the document's shell section back to match the current one.":
        "矩阵里没亮橙框的镜也会重采）。只想改个别镜头 = 把文档外壳段落改回与当前一致。",
    "Current shell": "当前外壳",
    "chars": "字符",
    "Document shell": "文档外壳",
    "Of these": "其中",
    "shots' content will update (orange frame highlight)": "镜内容将更新（橙框高亮）",
    "will be deleted": "将删除",
    " (their refs go away with the rows)": "（其参考随行删除）",
    "⚠ Existing rows' reference media / LoRAs / mute marks will be cleared too": "⚠ 现有行的参考媒体 / LoRA / 静音标记将一并清除",
    "Reference media / LoRAs / mute kept by same row number (": "参考媒体 / LoRA / 静音按同序号保留（",
    "rows carry assets": "行带资产）",
    "Composer film-wide prompt will be replaced by the document shell": "Composer 全片提示词将替换为文档外壳",
    " (see the warning above)": "（见顶部警告）",
    "Shell matches current — cache generations unaffected by the shell": "外壳与当前一致——缓存世代不受外壳影响",
    "⚠ The wired composer node no longer exists — shell write skipped": "⚠ 绑定的编排节点已不存在——外壳写入跳过",
    "⚠ Another": "⚠ 另有",
    "doc-import node(s) also bind this matrix board": "个文档导入节点也绑定此矩阵台",
    "the later import overwrites the earlier one": "后导入者覆盖先导入者",
    "Shot row count": "分镜行数",
    "change -> segment_count changes -> the whole film re-bundles and fully resamples": "变化 → segment_count 变化 → 整片换束全重采",
    "Confirm import?": "确定导入？",
    "Matrix board write failed": "矩阵台写入失败",
    "Post-import verification mismatch (": "导入后核对不一致（",
    ") — matrix rows rolled back": "）——矩阵行已回滚",
    "Imported:": "已导入：",
    "blocks verified verbatim": "块逐字核对一致",
    "shell not written": "外壳未写入",
    "Shot block": "分镜块",
    "Block": "块",
    "(not on canvas)": "（画布上没有）",
    "(please select)": "（请选择）",
    "Document import shots": "文档导入分镜",
    "Change document": "换文档",
    "Select document": "选择文档",
    "Download failed (restart ComfyUI so the backend is ready, then retry): ": "下载失败（重启 ComfyUI 后端就绪后再试）：",
    "Template": "范本",
    "Download the script template: it is itself a zero-error document you can import directly; the header notes section teaches how to edit it (the notes section is ignored on import)":
        "下载台本范本：本身就是一份零错误可直接导入的文档，头部说明节教你怎么改（说明节导入时忽略）",
    "Template downloaded: replace the intro/shell/shot blocks and it's ready to import": "范本已下载：替换简介/外壳/分镜块内容后即可导入",
    "Skill pack": "技能包",
    "Download the script skill pack (zip): install into Doubao/Qianwen-style AI assistants so they write scripts to spec; on platforms that can't install skills, paste the bundled SKILL.md text as the preamble":
        "下载台本技能包（zip）：装进豆包/千问等 AI 助手，让它按规范写台本；不支持装技能的平台，把包内 SKILL.md 正文贴为前置指令即可",
    "Skill pack downloaded: install it into a Doubao/Qianwen-style AI assistant to write scripts to spec": "技能包已下载：装进豆包/千问等 AI 助手即可按规范写台本",
    "Matrix board": "矩阵台",
    "The target is decided by the \u201cbind matrix board\u201d wire (disconnect it to use the dropdown)": "目标由「绑定矩阵台」连线决定（断开连线后可改用下拉）",
    "wired": "绑定线",
    "Composer": "编排",
    "Import": "导入",
    "First \u201cSelect document\u201d to parse it (parse state clears on restart — pick the file again)": "先「选择文档」解析文档（重启后解析状态会清空，需重新选择一次）",
    "Bind a target matrix board first: connect the \u201cbind matrix board\u201d wire, or pick in the dropdown below": "先绑定目标矩阵台：连「绑定矩阵台」线，或在下方下拉选择",
    "There are error-level diagnostics (see the error list); fix the document before importing": "存在 error 级诊断（见错误列表），修正文档后再导入",
    "Import = result: the document overwrites the board as-is (a confirmation summary shows before writing)": "导入即结果：以文档为准覆盖台面（写入前有确认摘要）",
    "Import = result: the document overwrites the board — row count/prompts/durations/shell all follow the document": "导入即结果：文档为准覆盖台面——行数/提示词/时长/外壳以文档为准",
    " (a confirmation summary shows before writing). Existing rows' reference media/LoRAs/mute are cleared by default; ": "（写入前有确认摘要）。默认清空现有行的参考媒体/LoRA/静音；",
    "when revising the same film, switch the node's \u201cclear shot refs\u201d to No = rows keep their refs by matching number. ": "修订同一部片时把节点上的「清空分镜参考」切到否 = 同序号行保留参考。",
    "Queueing never writes the panel; every write is an explicit action here.": "队列不写面板；一切写入都是这里的显式动作。",
    "Imported": "已导入",
    "blocks · source": "块 · 来源",
    "Not imported": "未导入",
    "Delete selected": "删除选中",
    "Selected": "已选",
    "bundle(s)": "个束",
    "The queue is running/pending — clear the queue before deleting bundles (deleting a running bundle wrecks this run's cache).":
        "队列正在运行/排队——先清空队列再删束（运行中的束被删会炸本轮缓存）。",
    "Batch delete": "批量删除",
    "All sampling caches of these films will be wiped; next run resamples everything (irreversible).": "这些片子的全部采样缓存将被清空，下次跑片全部重采（不可恢复）。",
    "Batch delete finished:": "批量删除完成：",
    "succeeded": "成功",
    "failed": "失败",
    "Loading…": "读取中…",
    "Failed to read: ": "读取失败：",
    "No project bundles yet (they appear here after you run a film).": "还没有任何项目束（跑一次片子后这里会出现）。",
    "first-pass cache": "一采缓存",
    "segments / refine": "段 / 精修",
    "segments": "段",
    "last activity": "最近活动",
    "Delete whole bundle": "删除整束",
    "This film has": "该片有",
    "cached sampling segments; after deletion everything resamples": "段采样缓存，删除后全部重采",
    "After deletion the next run starts from zero": "删除后下次跑片从零开始",
    "Delete the whole bundle (irreversible)?": "整束删除（不可恢复）？",
    "Delete failed: ": "删除失败：",
    "Project bundle manager": "项目束管理",
    "A bundle = a film's segment cache directory; after deletion that film fully resamples on its next run.": "束 = 片子的分段缓存目录；删除后该片下次跑全部重采。",
    " When prompts changed but the head still carries old-film content, deleting the matching bundle cleans it up.": "改过提示词后头部带旧片内容时，删对应束即可清干净。",
    "Close": "关闭",
    "Select all": "全选",
    "🗂 Bundle manager…": "🗂 项目束管理…",
    "Shots": "镜",
    "shell": "外壳",
    "Deleting changes the film identity (shot count changes -> new cache bundle), the whole film resamples. To keep the cache, mute instead.":
        "删除会改变片身份（镜数变化 → 换缓存束），整片全部重采。想保缓存请改用「静音」。",
    "Muted: queued as a 1-second empty shot (original content kept, restored on unmute). With anchor continuation other shots' caches are unaffected; with chained continuation later shots cascade-resample. If the muted shot was sampled before, its empty-shot tail is pinned as an anchor — to get a real continuation after unmuting, delete the matching segN_anchor.safetensors in the project bundle.":
        "已静音：队列时以 1 秒空镜占位（原内容保留，解除静音即恢复）。锚点续接下其余镜缓存不受影响；链式续接下其后镜会级联重采。若静音镜先被采样过，其空镜尾会固化为锚点——解除静音后如需真实续接，删除项目束里对应 segN_anchor.safetensors。",
};

function currentLocale() {
    // Locale comes ONLY from ComfyUI's own language setting (Manager review
    // round 3): browser-language sniffing (navigator.language/localStorage/
    // document lang) is intentionally not consulted - unset setting = EN.
    const candidates = [
        app?.ui?.settings?.getSettingValue?.("Comfy.Locale"),
        app?.ui?.settings?.getSettingValue?.("Comfy.Language"),
    ];
    return candidates.find(value => typeof value === "string" && value.trim())?.toLowerCase() || "en";
}

function isChineseLocale() { return /^(zh|cn|中文)/i.test(currentLocale()); }
function t(text) { return isChineseLocale() ? (DOM_TRANSLATIONS[text] || text) : text; }

const ASPECT_INTERNAL_VALUES = [
    "adaptive", "16:9", "9:16", "3:2", "2:3", "4:3", "3:4", "1:1", "21:9",
];
const ASPECT_DISPLAY_VALUES = {
    adaptive: "自适应",
    "16:9": "16:9",
    "9:16": "9:16",
    "3:2": "3:2",
    "2:3": "2:3",
    "4:3": "4:3",
    "3:4": "3:4",
    "1:1": "1:1",
    "21:9": "21:9",
};
function aspectInternalValue(value) {
    const aliases = {
        "自适应": "adaptive",
        "16:9 (Widescreen)": "16:9",
        "9:16 (Portrait)": "9:16",
        "21:9 (Ultrawide)": "21:9",
    };
    return aliases[value] || value;
}
function aspectOptionLabel(value) {
    const internal = aspectInternalValue(value);
    return isChineseLocale() ? (ASPECT_DISPLAY_VALUES[internal] || internal) : internal;
}
function normalizeAspectWidget(node) {
    const control = widget(node, "aspect");
    if (!control) return;
    const normalized = aspectInternalValue(control.value);
    if (!ASPECT_INTERNAL_VALUES.includes(normalized)) return;
    if (control.value !== normalized) control.value = normalized;
    control._ghH3AspectInternalValue = normalized;
}
function installAspectDisplay(node) {
    const control = widget(node, "aspect");
    if (!control || control._ghH3AspectDisplayWrapped || typeof control.draw !== "function") return;
    const originalDraw = control.draw;
    control.draw = function(ctx, nodeRef, width, y, height) {
        const savedValue = this.value;
        const savedValues = this.options?.values;
        const internalValues = ASPECT_INTERNAL_VALUES.slice();
        try {
            if (this.options && Array.isArray(savedValues)) {
                this.options.values = internalValues.map(aspectOptionLabel);
                this.value = aspectOptionLabel(savedValue);
            }
            return originalDraw.call(this, ctx, nodeRef, width, y, height);
        } finally {
            this.value = savedValue;
            if (this.options && Array.isArray(savedValues)) this.options.values = savedValues;
        }
    };
    control._ghH3AspectDisplayWrapped = true;
}
function drawAspectDisplayOverlay(node, ctx) {
    if (!isChineseLocale()) return;
    const control = widget(node, "aspect");
    if (!control || control.value !== "adaptive" || control === node.__ghH3ActiveWidget) return;
    const y = Number(control.y);
    const height = Number(control.height) || 30;
    const width = Number(node.size?.[0]) || 0;
    if (!Number.isFinite(y) || width <= 80) return;
    const left = 34;
    const right = width - 34;
    ctx.save();
    ctx.fillStyle = node.bgcolor || "#252a34";
    ctx.fillRect(left, y + 2, Math.max(0, right - left), Math.max(0, height - 4));
    ctx.fillStyle = "#e4e8ed";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `${Math.max(12, Math.round(height * 0.55))}px Arial,sans-serif`;
    ctx.fillText(t("Adaptive"), (left + right) / 2, y + height / 2);
    ctx.restore();
}

function round32(v) { return Math.max(32, Math.floor(v / 32 + 0.5) * 32); }
function canvas(aspect, mp, adaptiveRatio = 16 / 9) {
    const area = Math.max(0.2, Number(mp) || 0.5) * 1024 * 1024;
    const ratio = ASPECTS[aspectInternalValue(aspect)] ?? adaptiveRatio;
    const width = round32(Math.sqrt(area * ratio));
    const height = ratio === 1 ? width : round32(Math.sqrt(area / ratio));
    return `${width}x${height}`;
}
function widget(node, name) { return node.widgets?.find(w => w.name === name); }
function setWidget(node, name, value) {
    const w = widget(node, name); if (!w) return;
    // Zero is a valid value for integer/float controls such as the optional
    // primary-audio ordinal. Only actual empty values should become (none).
    const next = value === null || value === undefined || value === "" ? "(none)" : value;
    if (w.value === next) return;
    w.value = next;
    w.callback?.call(w, w.value);
}
function cleanPrompt(value) { return value && value !== "(none)" ? value : ""; }
function normalizeIntWidget(node, name, fallback, minimum, maximum) {
    const w = widget(node, name); if (!w) return fallback;
    const parsed = Number(w.value);
    const value = Number.isFinite(parsed)
        ? Math.max(minimum, Math.min(maximum, Math.trunc(parsed)))
        : fallback;
    if (w.value !== value) {
        w.value = value;
        w.callback?.call(w, value);
    }
    return value;
}
function sanitizeHiddenInputs(node) {
    normalizeIntWidget(node, "drive_audio_ordinal", 1, 0, 6);
    const task = widget(node, "task_type");
    if (task && !["auto", "t2va", "i2va", "l2va", "fl2va", "ref2va", "hybrid"].includes(task.value)) {
        task.value = "auto";
    }
}
function hideWidget(w) {
    if (!w) return;
    w.hidden = true; w.options = w.options || {}; w.options.hidden = true;
    w.computeSize = () => [0, -4]; w.serialize = true;
}
function fileUrl(name) {
    if (!name || name === "(none)") return "";
    const parts = String(name).replaceAll("\\", "/").split("/").filter(Boolean);
    const filename = parts.pop() || "";
    const params = new URLSearchParams({ filename, type: "input", subfolder: parts.join("/") });
    const path = `/view?${params.toString()}`;
    return typeof api.apiURL === "function" ? api.apiURL(path) : path;
}
async function uploadFile(file, subfolder = "") {
    const body = new FormData(); body.append("image", file, file.name); body.append("type", "input");
    if (subfolder) body.append("subfolder", subfolder);
    const response = await api.fetchApi("/upload/image", { method: "POST", body });
    if (!response.ok) throw new Error(`Upload failed: ${response.status}`);
    const result = await response.json();
    return [result.subfolder, result.name].filter(Boolean).join("/");
}

// ── 移动端安全选档（2026-12-08 用户实机报障：手机访问 webui 时卡片上传
// 相册/文件都不成功）────────────────────────────────────────────────
// 病灶 = 游离（未挂 DOM）的 <input type=file>：iOS Safari/移动 Chrome 对
// 「不在 DOM 里的 input.click()」经常直接不开选图器，且游离元素可能在用户
// 选图前被 GC（change 永不触发）——桌面 Chrome 对两者都宽容，故只在移动端
// 显形。正解 = 挂 body + 屏外定位（不用 display:none——旧版 iOS 对它同样
// 拒开）；change/cancel（cancel 为较新事件）后即移除；cancel 不触发的旧
// 浏览器靠「下次选档清上一个」兜底——任一时刻至多残留一个 1px 屏外节点。
let lkmtxPickFileLast = null;
function lkmtxPickFile(accept, onFile) {
    lkmtxPickFileLast?.remove();
    const input = document.createElement("input");
    input.type = "file";
    if (accept) input.accept = accept;
    input.style.position = "fixed";
    input.style.left = "-10000px";
    input.style.top = "0";
    input.style.width = "1px";
    input.style.height = "1px";
    input.style.opacity = "0";
    const cleanup = () => {
        input.remove();
        if (lkmtxPickFileLast === input) lkmtxPickFileLast = null;
    };
    input.addEventListener("change", () => {
        const file = input.files?.[0];
        cleanup();
        if (file) onFile(file);
    });
    input.addEventListener("cancel", cleanup);
    document.body.appendChild(input);
    lkmtxPickFileLast = input;
    input.click();
}


// ── shared drawing helpers for the canvas chips widget ─────────────────────
function roundRectPath(ctx, x, y, w, h, r) {
    const radius = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
}

function createPanel(node) {
    const stateKey = "gh_h3_state";
    node.properties = node.properties || {};
    const savedState = (() => {
        try { return JSON.parse(node.properties?.[stateKey] || "{}"); } catch { return {}; }
    })();
    const stateWidget = widget(node, "gh_state_json");
    if (stateWidget?.value) {
        try { Object.assign(savedState, JSON.parse(stateWidget.value)); } catch {}
    }

    // During workflow restoration ComfyUI briefly exposes default widget values
    // before onConfigure has restored this panel's per-segment state. Never let
    // that transient state overwrite the serialized workflow.
    let restoringState = true;
    let restoreEpoch = 0;
    let segmentPersistTimer = null;
    let segmentLoras = null;
    let segmentLorasLoading = false;
    let adaptiveRatio = 16 / 9;

    const state = { mode: "multi_segment" };

    // ── segment data model (mirrors the LKH3 shot segment dicts in gh/long_video.py) ──
    const segmentClone = value => JSON.parse(JSON.stringify(value));
    const defaultSegment = (duration = 5) => ({
        // 全局时长界 1..15（long_video MIN/MAX_DURATION 同源；R1 深审：分组
        // 面板残留旧 2..30，与 Shot 控件/矩阵台/后端钳位三方分叉）。
        duration: Math.max(1, Math.min(15, Math.round(Number(duration) || 5))),
        prompt: "", first_frame: "", last_frame: "", images: [], videos: [], audios: [], loras: [],
    });
    const normalizeSegment = (raw, index) => {
        const base = defaultSegment(raw?.duration);
        {
            const durRaw = Math.round(Number(raw?.duration));
            if (Number.isFinite(durRaw) && (durRaw < 1 || durRaw > 15)) {
                console.warn(`[MiniMax H3 Integration] Segment-group duration ${durRaw}s out of range 1-15s, clamped (this shot's spec changes -> one resample generation)`);
            }
        }
        const segment = {
            duration: Math.max(1, Math.min(15, Math.round(Number(raw?.duration) || base.duration))),
            prompt: String(raw?.prompt || ""),
            first_frame: String(raw?.first_frame || ""),
            last_frame: String(raw?.last_frame || ""),
            images: (Array.isArray(raw?.images) ? raw.images : [])
                .map(item => String(item || "").trim()).filter(Boolean).slice(0, MAX_SEG_IMAGES),
            videos: (Array.isArray(raw?.videos) ? raw.videos : [])
                .map(item => (typeof item === "string" ? { name: item, muted: false } : {
                    name: String(item?.name || ""), muted: !!item?.muted,
                }))
                .filter(item => item.name).slice(0, MAX_SEG_VIDEOS),
            audios: (Array.isArray(raw?.audios) ? raw.audios : [])
                .map(item => (typeof item === "string" ? { name: item, trimStart: 0, trimEnd: null } : {
                    name: String(item?.name || ""),
                    trimStart: Math.max(0, Number(item?.trimStart) || 0),
                    trimEnd: item?.trimEnd == null ? null : Number(item.trimEnd),
                }))
                .filter(item => item.name).slice(0, MAX_SEG_AUDIOS),
            loras: (Array.isArray(raw?.loras) ? raw.loras : [])
                .map(item => (typeof item === "string" ? { name: item, strength_model: 1 } : {
                    name: String(item?.name || ""),
                    // strength 0 是合法值（中和一行）——isFinite 守卫而不是 || 1，
                    // 否则画布重载时 0 被吞回 1（后端已同款修复）。
                    strength_model: Math.max(-10, Math.min(10, (() => {
                        const s = Number(item?.strength_model);
                        return Number.isFinite(s) ? s : 1;
                    })())),
                }))
                .filter(item => item.name && item.name !== "(none)" && item.name !== "None").slice(0, MAX_SEG_LORAS),
        };
        return segment;
    };
    let segments = (Array.isArray(savedState.segments) ? savedState.segments : [])
        .slice(0, MAX_SEGMENTS).map((raw, index) => normalizeSegment(raw, index));
    let segmentRange = {
        start: Math.max(1, Math.min(MAX_SEGMENTS, Math.round(Number(savedState?.segmentRange?.start) || 1))),
        end: Math.max(1, Math.min(MAX_SEGMENTS, Math.round(Number(savedState?.segmentRange?.end) || (segments.length || 1)))),
    };
    if (segmentRange.start > segmentRange.end) [segmentRange.start, segmentRange.end] = [segmentRange.end, segmentRange.start];
    if (segments.length) {
        segmentRange.start = Math.max(1, Math.min(segments.length, segmentRange.start));
        segmentRange.end = Math.max(segmentRange.start, Math.min(segments.length, segmentRange.end));
    }
    let latentContinue = savedState?.latentContinue !== false;
    let activeSegment = 0;

    function syncSegmentsWidget() {
        // 按名现取（R1 深审 2026-11-22）：widget-store 重建会换 segments_json
        // 对象，写创建期缓存的孤儿引用 = 防抖窗口内的编辑在队列时刻静默丢
        // payload（与 shot_json/group_json/matrix_json 三兄弟面板同规）。
        const w = widget(node, "segments_json");
        if (!w) return;
        w.value = JSON.stringify({
            version: 1,
            segments: segments.map(item => segmentClone(item)),
            range: { ...segmentRange },
            latent_continue: latentContinue,
        });
    }
    function scheduleSegmentSync() {
        clearTimeout(segmentPersistTimer);
        segmentPersistTimer = setTimeout(() => {
            syncSegmentsWidget();
            persistState();
        }, 250);
    }
    function ensureSegments() {
        // The eight shot blocks are fixed: pad the loaded state to the full
        // count so every block always has a backing segment object.
        while (segments.length < MAX_SEGMENTS) {
            const segment = defaultSegment(widget(node, "duration_seconds")?.value || 5);
            if (segments.length === 0) segment.prompt = cleanPrompt(widget(node, "prompt")?.value) || "";
            segments.push(segment);
        }
        segments.length = MAX_SEGMENTS;
        segmentRange.start = Math.max(1, Math.min(MAX_SEGMENTS, segmentRange.start));
        segmentRange.end = Math.max(segmentRange.start, Math.min(MAX_SEGMENTS, segmentRange.end));
    }
    const serializedState = () => JSON.stringify({
        segments: segments.map(item => segmentClone(item)),
        segmentRange: { ...segmentRange },
        latentContinue,
        activeSegment,
    });
    function persistState() {
        if (restoringState) return;
        const value = serializedState();
        node.properties[stateKey] = value;
        if (stateWidget && stateWidget.value !== value) stateWidget.value = value;
    }
    if (stateWidget) {
        stateWidget.serialize = true;
        stateWidget.options = stateWidget.options || {};
        stateWidget.options.serialize = true;
        stateWidget.serializeValue = () => {
            persistState();
            return stateWidget.value;
        };
    }
    // segments_json 是后端权威载荷：队列时刻强制 flush（防抖窗口内的编辑
    // 必须落进本次 payload）；按名现取防重建孤儿（其余三面板钩子同规）。
    const installSegmentsFlushHook = () => {
        const w = widget(node, "segments_json");
        if (!w || w._lkStudioFlushHook) return;
        w._lkStudioFlushHook = true;
        w.serializeValue = () => { if (!restoringState) syncSegmentsWidget(); return w.value; };
    };
    installSegmentsFlushHook();

    // ── adaptive ratio for the "adaptive" aspect canvas size display ─────────
    const aspect = widget(node, "aspect");
    const mp = widget(node, "megapixels");
    function refreshAdaptiveRatio() {
        if (aspectInternalValue(aspect?.value) !== "adaptive") {
            adaptiveRatio = 16 / 9;
            return;
        }
        const name = segments[0]?.first_frame || segments[0]?.images?.[0] || "";
        if (!name) {
            adaptiveRatio = 16 / 9;
            return;
        }
        const image = new Image();
        image.onload = () => {
            if (image.naturalWidth && image.naturalHeight) {
                adaptiveRatio = image.naturalWidth / image.naturalHeight;
                redrawMediaWidgets();
            }
        };
        image.onerror = () => { adaptiveRatio = 16 / 9; };
        image.crossOrigin = "anonymous";
        image.src = fileUrl(name);
    }

    // ── segment tag numbering (must match the backend's dense numbering) ─────
    const segmentUnmutedVideos = seg => (seg.videos || []).filter(item => !item.muted).length;
    const segmentKeyframeCount = index => (segments[index]?.first_frame ? 1 : 0)
        + (segments[index]?.last_frame ? 1 : 0);
    function segmentTagText(seg, index, kind, refIndex) {
        if (kind === "first_frame") return "<Picture 1>";
        if (kind === "last_frame") return `<Picture ${seg.first_frame ? 2 : 1}>`;
        if (kind === "image") return `<Picture ${segmentKeyframeCount(index) + refIndex + 1}>`;
        if (kind === "video") return `<Video ${refIndex + 1}>`;
        if (kind === "audio") return `<Audio ${segmentUnmutedVideos(seg) + refIndex + 1}>`;
        return "";
    }

    // ── LoRA name source (ComfyUI object_info, fallback to this pack's route) ──
    function extractLoraNames(info) {
        if (!info || typeof info !== "object") return [];
        const className = Object.keys(info)[0];
        const spec = info?.[className]?.input;
        const field = spec?.required?.lora_name || spec?.optional?.lora_name;
        const options = Array.isArray(field?.[0]) ? field[0] : [];
        return options.filter(name => typeof name === "string" && name && name !== "None");
    }
    async function fetchLoraNames() {
        const names = new Set();
        // ComfyUI's own node definitions carry the authoritative loras list and
        // work even when this pack's Python side has not been reloaded yet.
        for (const className of ["LoraLoaderModelOnly", "LoraLoader"]) {
            try {
                const response = await api.fetchApi(`/object_info/${className}`, { cache: "no-store" });
                if (!response.ok) continue;
                extractLoraNames(await response.json()).forEach(name => names.add(name));
            } catch (error) {
                console.warn("[MiniMax H3 Integration] object_info LoRA lookup failed:", error);
            }
        }
        if (!names.size) {
            try {
                const response = await api.fetchApi(`${SEGMENT_LORA_ROUTE}?t=${Date.now()}`, { cache: "no-store" });
                if (response.ok) {
                    const data = await response.json();
                    (Array.isArray(data.loras) ? data.loras : []).forEach(name => names.add(name));
                }
            } catch (error) {
                console.warn("[MiniMax H3 Integration] /minimax_h3/loras failed:", error);
            }
        }
        return [...names].sort((a, b) => a.localeCompare(b));
    }
    function loadSegmentLoras() {
        if (segmentLorasLoading || segmentLoras) return;
        segmentLorasLoading = true;
        fetchLoraNames()
            .then(names => { segmentLoras = names; })
            .catch(error => {
                console.error("[MiniMax H3 Integration] LoRA list unavailable:", error);
                segmentLoras = [];
            })
            .finally(() => {
                segmentLorasLoading = false;
                // Always rebuild: the widget tree may have been restored while
                // this fetch was in flight, and the rebuild itself is safe at
                // any point (it renders whatever `segments` currently holds).
                rebuildSegmentWidgets();
            });
    }
    function refreshSegmentLoras() {
        segmentLoras = null;
        loadSegmentLoras();
    }

    // ── media uploads (same POST /upload/image endpoint as LoadImage) ────────
    function uploadSegment(seg, kind) {
        lkmtxPickFile(kind === "video" ? "video/*" : kind === "audio" ? "audio/*" : "image/*", async (file) => {
            try {
                const name = await uploadFile(file);
                if (kind === "first_frame") seg.first_frame = name;
                else if (kind === "last_frame") seg.last_frame = name;
                else if (kind === "image" && seg.images.length < MAX_SEG_IMAGES) seg.images.push(name);
                else if (kind === "video" && seg.videos.length < MAX_SEG_VIDEOS) seg.videos.push({ name, muted: false });
                else if (kind === "audio" && seg.audios.length < MAX_SEG_AUDIOS) seg.audios.push({ name, trimStart: 0, trimEnd: null });
                syncSegmentState();
            } catch (error) {
                console.error("[MiniMax H3 Integration] segment upload failed:", error);
            }
        });
    }

    // ── prompt tag insertion into the native multiline widget ────────────────
    function insertSegmentPrompt(seg, index, text) {
        if (!text) return;
        const promptW = promptWidgetByIndex.get(index);
        const el = promptElByIndex.get(index);
        if (el && document.activeElement === el) {
            const start = el.selectionStart ?? el.value.length;
            const end = el.selectionEnd ?? start;
            const next = el.value.slice(0, start) + text + el.value.slice(end);
            seg.prompt = next;
            el.value = next;
            el.selectionStart = el.selectionEnd = start + text.length;
            if (promptW) promptW.value = next;
            scheduleSegmentSync();
            return;
        }
        seg.prompt = String(seg.prompt || "") + text;
        if (promptW?.setValue) promptW.setValue(seg.prompt);
        else if (promptW) promptW.value = seg.prompt;
        scheduleSegmentSync();
    }

    // ── native widget scaffolding ────────────────────────────────────────────
    // Every panel widget is a plain non-serializing litegraph widget: other
    // extensions can see and route them, while widgets_values (and therefore
    // old workflows/templates/API saves) stay byte-compatible with the DOM era.
    function addPanelWidget(type, name, value, callback, options = {}) {
        const w = node.addWidget(type, name, value, callback, options);
        w.serialize = false;
        w.options = { ...(w.options || {}), serialize: false };
        w._ghh3Panel = true;
        return w;
    }
    // Multiline prompts follow ComfyUI's own convention for prompt boxes: a
    // standard DOM widget carrying a `comfy-multiline-input` textarea (exactly
    // what the core prompt widgets render), so typing/IME/zoom behave like on
    // any native node. Canvas-drawn textareas are "Node 2.0 only" in the
    // current frontend, so this is the native path in both render modes.
    function addMultilineWidget(name, value, placeholder, onChange) {
        const el = document.createElement("textarea");
        el.className = "comfy-multiline-input";
        el.placeholder = placeholder || "";
        el.spellcheck = false;
        el.style.height = "110px";
        el.style.minHeight = "110px";
        el.style.resize = "none";
        el.style.boxSizing = "border-box";
        const w = node.addDOMWidget(name, "customtext", el, { serialize: false });
        w.serialize = false;
        w.options = { ...(w.options || {}), serialize: false };
        w._ghh3Panel = true;
        // The canvas layout must reserve the element's real height, otherwise
        // the following rows overlap the textarea.
        const promptHeight = 112;
        w.computeSize = () => [0, promptHeight];
        el.value = value || "";
        el.addEventListener("input", () => {
            w.value = el.value;
            onChange(el.value);
        });
        w.setValue = v => {
            w.value = String(v ?? "");
            if (el.value !== w.value) el.value = w.value;
        };
        return w;
    }

    const globalWidgets = {};
    function clampRangeIndex(value) {
        const parsed = Math.round(Number(value) || 1);
        return Math.max(1, Math.min(MAX_SEGMENTS, parsed));
    }
    function buildGlobalWidgets() {
        // The eight shot blocks are always present (4+4); the run range is the
        // switch that decides which blocks are active. Blocks outside the
        // range collapse to their dimmed header row.
        const countValues = Array.from({ length: MAX_SEGMENTS }, (_, i) => String(i + 1));
        globalWidgets.rangeStart = addPanelWidget("combo", `${t("Run range")} · ${t("Start")}`, String(segmentRange.start), value => {
            if (restoringState) return;
            segmentRange.start = clampRangeIndex(value);
            if (segmentRange.start > segmentRange.end) segmentRange.end = segmentRange.start;
            syncSegmentState();
            updateSegmentVisibility();
        }, { values: countValues });
        globalWidgets.rangeEnd = addPanelWidget("combo", `${t("Run range")} · ${t("End")}`, String(segmentRange.end), value => {
            if (restoringState) return;
            segmentRange.end = clampRangeIndex(value);
            if (segmentRange.end < segmentRange.start) segmentRange.start = segmentRange.end;
            syncSegmentState();
            updateSegmentVisibility();
        }, { values: countValues });
        globalWidgets.latent = addPanelWidget("toggle", t("Latent continuation"), latentContinue, value => {
            if (restoringState) return;
            latentContinue = !!value;
            syncSegmentState();
        });
        refreshRangeOptions();
    }
    function refreshRangeOptions() {
        const values = Array.from({ length: MAX_SEGMENTS }, (_, i) => String(i + 1));
        if (globalWidgets.rangeStart) globalWidgets.rangeStart.options = { ...(globalWidgets.rangeStart.options || {}), values };
        if (globalWidgets.rangeEnd) globalWidgets.rangeEnd.options = { ...(globalWidgets.rangeEnd.options || {}), values };
        if (globalWidgets.rangeStart) globalWidgets.rangeStart.value = String(segmentRange.start);
        if (globalWidgets.rangeEnd) globalWidgets.rangeEnd.value = String(segmentRange.end);
    }
    function redrawMediaWidgets() {
        for (const mediaW of mediaWidgetByIndex.values()) mediaW.triggerDraw?.();
        node.setDirtyCanvas?.(true, true);
    }
    function syncSegmentState() {
        syncSegmentsWidget();
        persistState();
        redrawMediaWidgets();
    }

    // ── per-segment mutations ────────────────────────────────────────────────
    // The eight shot blocks are fixed; no add/remove controls exist. Blocks
    // outside the run range collapse (updateSegmentVisibility) and keep their
    // data, so extending the range brings them back fully populated.
    function copyPreviousSegment(index) {
        const previous = segments[index - 1];
        if (!previous) return;
        segments[index] = normalizeSegment(segmentClone(previous), index);
        syncSegmentState();
        rebuildSegmentWidgets();
    }

    // ── canvas chips widget (one per segment) ────────────────────────────────
    // Drawn with LiteGraph primitives and routed through the standard widget
    // mouse pipeline, the same approach as rgthree's Power Lora Loader rows:
    // no DOM overlay, so hit-testing, screenshots and canvas interactions all
    // behave like on a fully native node.
    const measureCtx = document.createElement("canvas").getContext("2d");
    const CHIP_FONT = "10px Arial,sans-serif";
    const CHIP_H = 20;
    const CHIP_PAD = 8;
    const ROW_GAP = 4;
    const HEADER_H = 20;
    const FOOTER_H = 20;
    const NOTE_H = 16;
    const CHIP_COLORS = {
        chipBg: "#1a2938",
        chipBorder: "#35526a",
        chipDragBorder: "#0aa4d6",
        chipText: "#dbe8f1",
        chipRemove: "#c6d4de",
        addBg: "#0f1c27",
        addBorder: "#2f5c72",
        addText: "#08b4ed",
        headerText: "#e7f0f7",
        btnText: "#9db1c0",
        removeBtnText: "#d47d8b",
        badgeRunBg: "#134b3d",
        badgeRunText: "#8fe3c6",
        badgeSkipBg: "#26414f",
        badgeSkipText: "#9fc2cf",
        noteText: "#7f93a4",
        sizeText: "#0db5e8",
    };
    const thumbCache = new Map();
    function segmentThumb(name) {
        if (!name) return null;
        let entry = thumbCache.get(name);
        if (!entry) {
            const img = new Image();
            entry = { img, loaded: false };
            img.onload = () => { entry.loaded = true; redrawMediaWidgets(); };
            img.onerror = () => { entry.loaded = false; };
            img.src = fileUrl(name);
            thumbCache.set(name, entry);
        }
        return entry;
    }

    function makeMediaChipsWidget(seg, index) {
        const inRange = () => index + 1 >= segmentRange.start && index + 1 <= segmentRange.end;
        const isLast = () => index === segments.length - 1;
        const w = {
            name: `${t("Segment")} ${index + 1} · ${t("Reference media")}`,
            type: "ghh3_media",
            value: "",
            options: { serialize: false },
            serialize: false,
            _ghh3Panel: true,
            _ghh3MediaWidget: true,
            _originX: 0,
            last_y: 0,
        };
        const drag = {
            active: false, started: false, pending: null,
            downX: 0, downY: 0, list: null, fromIdx: -1, hoverIdx: -1,
        };
        let regions = [];

        function chipItems() {
            const items = [];
            if (seg.first_frame) items.push({ kind: "first_frame", label: t("First frame"), tagKind: "first_frame", value: seg.first_frame, thumb: true });
            else items.push({ kind: "add", label: `+${t("First frame")}`, act: { type: "upload", arg: "first_frame" } });
            if (seg.last_frame) items.push({ kind: "last_frame", label: t("Last frame"), tagKind: "last_frame", value: seg.last_frame, thumb: true });
            else items.push({ kind: "add", label: `+${t("Last frame")}`, act: { type: "upload", arg: "last_frame" } });
            (seg.images || []).forEach((name, i) => items.push({
                kind: "chip", label: `${t("Picture")} ${segmentKeyframeCount(index) + i + 1}`, tagKind: "image",
                value: name, thumb: true, draggable: true, list: "images", idx: i,
            }));
            items.push({ kind: "add", label: `+${t("Picture")}`, act: { type: "upload", arg: "image" }, disabled: (seg.images || []).length >= MAX_SEG_IMAGES });
            (seg.videos || []).forEach((item, i) => items.push({
                kind: "video", label: `${t("Video")} ${i + 1}`, tagKind: "video",
                value: item.name, muted: !!item.muted, draggable: true, list: "videos", idx: i,
            }));
            items.push({ kind: "add", label: `+${t("Video")}`, act: { type: "upload", arg: "video" }, disabled: (seg.videos || []).length >= MAX_SEG_VIDEOS });
            (seg.audios || []).forEach((item, i) => items.push({
                kind: "chip", label: `${t("Audio")} ${segmentUnmutedVideos(seg) + i + 1}`, tagKind: "audio",
                value: item.name, draggable: true, list: "audios", idx: i,
            }));
            items.push({ kind: "add", label: `+${t("Audio")}`, act: { type: "upload", arg: "audio" }, disabled: (seg.audios || []).length >= MAX_SEG_AUDIOS });
            return items;
        }

        function measureChip(item) {
            measureCtx.font = CHIP_FONT;
            const textWidth = measureCtx.measureText(item.label).width;
            let extra = 6;
            if (item.thumb) extra += 18;
            if (item.kind === "video") extra += 15;
            if (item.kind !== "add") extra += 13;
            return Math.ceil(10 + textWidth + extra);
        }
        function layoutRows(width) {
            const items = chipItems();
            const rows = [];
            let row = [];
            let x = CHIP_PAD;
            const limit = Math.max(140, width - CHIP_PAD);
            for (const item of items) {
                const chipW = measureChip(item);
                if (row.length && x + chipW > limit) {
                    rows.push(row);
                    row = [];
                    x = CHIP_PAD;
                }
                item._w = chipW;
                item._x = x;
                row.push(item);
                x += chipW + ROW_GAP;
            }
            if (row.length) rows.push(row);
            return rows;
        }
        w.computeSize = function(width) {
            const rows = layoutRows(Number(width) || WIDTH);
            const note = isLast() ? NOTE_H + 2 : 0;
            return [width, 6 + HEADER_H + rows.length * (CHIP_H + ROW_GAP) + FOOTER_H + note];
        };

        function localMouse(e, pos) {
            let x = Number(pos?.[0]) || 0;
            let y = Number(pos?.[1]) || 0;
            const ox = Number(e?.offsetX), oy = Number(e?.offsetY);
            const sameAsOffsets = Number.isFinite(ox) && Number.isFinite(oy)
                && Math.abs(ox - x) < 0.75 && Math.abs(oy - y) < 0.75;
            if (!sameAsOffsets) {
                // Node-relative coordinates (classic renderer or the pointer-up
                // dispatch path); convert into this widget's local space.
                x -= w._originX || 0;
                y -= w.last_y || 0;
            }
            return [x, y];
        }
        function hitRegion(x, y) {
            // Forward iteration: sub-regions (mute / strength / remove) are
            // pushed before the chip-wide insert region and must win.
            for (const region of regions) {
                if (x >= region.x && x <= region.x + region.w && y >= region.y && y <= region.y + region.h) return region;
            }
            return null;
        }
        function drawTextButton(ctx, x, y, bw, bh, label, color) {
            ctx.fillStyle = CHIP_COLORS.addBg;
            ctx.strokeStyle = CHIP_COLORS.chipBorder;
            ctx.lineWidth = 1;
            roundRectPath(ctx, x, y, bw, bh, 4);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = color || CHIP_COLORS.btnText;
            ctx.font = CHIP_FONT;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(label, x + bw / 2, y + bh / 2 + 0.5);
        }
        function drawChip(ctx, item, cy) {
            const x = item._x;
            const cw = item._w;
            if (item.kind === "add") {
                ctx.globalAlpha = item.disabled ? 0.4 : 1;
                ctx.fillStyle = CHIP_COLORS.addBg;
                ctx.strokeStyle = CHIP_COLORS.addBorder;
                ctx.setLineDash([3, 3]);
                roundRectPath(ctx, x, cy, cw, CHIP_H, 4);
                ctx.fill();
                ctx.stroke();
                ctx.setLineDash([]);
                ctx.fillStyle = CHIP_COLORS.addText;
                ctx.font = CHIP_FONT;
                ctx.textAlign = "left";
                ctx.textBaseline = "middle";
                ctx.fillText(item.label, x + 6, cy + CHIP_H / 2 + 0.5);
                ctx.globalAlpha = 1;
                if (!item.disabled) regions.push({ x, y: cy, w: cw, h: CHIP_H, act: "upload", arg: item.act.arg });
                return;
            }
            const dragging = drag.active && drag.started && drag.list === item.list && drag.fromIdx === item.idx;
            const hoverTarget = drag.active && drag.started && drag.list === item.list && drag.hoverIdx === item.idx && drag.fromIdx !== item.idx;
            ctx.globalAlpha = (!inRange() ? 0.45 : 1) * (dragging ? 0.55 : 1);
            ctx.fillStyle = CHIP_COLORS.chipBg;
            ctx.strokeStyle = hoverTarget ? CHIP_COLORS.chipDragBorder : CHIP_COLORS.chipBorder;
            ctx.lineWidth = hoverTarget ? 1.5 : 1;
            roundRectPath(ctx, x, cy, cw, CHIP_H, 4);
            ctx.fill();
            ctx.stroke();
            let tx = x + 5;
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            if (item.thumb) {
                const entry = segmentThumb(item.value);
                if (entry?.loaded && entry.img.naturalWidth) {
                    const img = entry.img;
                    const size = CHIP_H - 6;
                    const scale = Math.min(size / img.naturalWidth, size / img.naturalHeight);
                    const dw = Math.max(1, img.naturalWidth * scale);
                    const dh = Math.max(1, img.naturalHeight * scale);
                    ctx.save();
                    roundRectPath(ctx, tx, cy + 3, size, size, 3);
                    ctx.clip();
                    ctx.drawImage(img, tx + (size - dw) / 2, cy + 3 + (size - dh) / 2, dw, dh);
                    ctx.restore();
                } else {
                    ctx.strokeStyle = CHIP_COLORS.chipBorder;
                    roundRectPath(ctx, tx, cy + 3, CHIP_H - 6, CHIP_H - 6, 3);
                    ctx.stroke();
                }
                tx += 18;
            }
            ctx.fillStyle = CHIP_COLORS.chipText;
            ctx.font = CHIP_FONT;
            ctx.fillText(item.label, tx, cy + CHIP_H / 2 + 0.5);
            measureCtx.font = CHIP_FONT;
            tx += measureCtx.measureText(item.label).width + 3;
            if (item.kind === "video") {
                // Mute toggle: muted videos contribute no reference audio.
                const muteX = x + cw - 12 - 15;
                ctx.fillStyle = item.muted ? "#8fe3c6" : CHIP_COLORS.chipText;
                ctx.font = "9px Arial,sans-serif";
                ctx.fillText(item.muted ? "🔇" : "🔊", muteX + 2, cy + CHIP_H / 2 + 0.5);
                regions.push({ x: muteX, y: cy + 1, w: 15, h: CHIP_H - 2, act: "mute", idx: item.idx });
            }
            // remove (×) occupies the right edge of every data chip
            const removeX = x + cw - 12;
            ctx.fillStyle = CHIP_COLORS.chipRemove;
            ctx.font = "10px Arial,sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("×", removeX + 6, cy + CHIP_H / 2 + 0.5);
            regions.push({ x: removeX, y: cy + 1, w: 12, h: CHIP_H - 2, act: "remove", list: item.list, idx: item.idx, kind: item.kind });
            regions.push({
                x, y: cy, w: cw, h: CHIP_H, act: "insert", tagKind: item.tagKind, idx: item.idx,
                list: item.list, draggable: !!item.draggable,
            });
            ctx.globalAlpha = 1;
        }

        w.draw = function(ctx, nodeRef, width, y, height) {
            // WidgetLegacy (vue nodes) renders into a per-widget canvas with y=1;
            // the classic renderer passes the widget's stacked y offset.
            const vueLike = Number(y) <= 2;
            const originX = vueLike ? 0 : 6;
            const originY = vueLike ? 0 : Number(y) || 0;
            this.last_y = Number(y) || 0;
            this._originX = originX;
            const widgetWidth = Number(width) || WIDTH;
            const rows = layoutRows(widgetWidth);
            regions = [];
            this._hitRegions = regions;
            ctx.save();
            ctx.translate(originX, originY);
            ctx.textBaseline = "middle";
            // header row: segment title + run badge (+ canvas size on segment 1)
            const dim = inRange() ? 1 : 0.6;
            ctx.globalAlpha = dim;
            const titleText = `${t("Segment")} ${index + 1}`;
            ctx.font = "bold 11px Arial,sans-serif";
            ctx.fillStyle = CHIP_COLORS.headerText;
            ctx.textAlign = "left";
            ctx.fillText(titleText, 0, HEADER_H / 2 + 1);
            const titleW = ctx.measureText(titleText).width;
            ctx.font = "9px Arial,sans-serif";
            const badgeText = inRange() ? t("Run") : t("Skipped");
            const badgeW = Math.ceil(ctx.measureText(badgeText).width) + 8;
            ctx.fillStyle = inRange() ? CHIP_COLORS.badgeRunBg : CHIP_COLORS.badgeSkipBg;
            roundRectPath(ctx, titleW + 8, 2, badgeW, HEADER_H - 4, 4);
            ctx.fill();
            ctx.fillStyle = inRange() ? CHIP_COLORS.badgeRunText : CHIP_COLORS.badgeSkipText;
            ctx.textAlign = "center";
            ctx.fillText(badgeText, titleW + 8 + badgeW / 2, HEADER_H / 2 + 1);
            // header buttons, right-aligned: [复制上一段]
            ctx.font = CHIP_FONT;
            const buttons = [];
            if (index > 0) buttons.push({ label: t("Copy previous"), act: "copy" });
            let bx = widgetWidth - 8;
            for (let i = buttons.length - 1; i >= 0; i -= 1) {
                const button = buttons[i];
                const bw = Math.ceil(ctx.measureText(button.label).width) + 12;
                bx -= bw;
                drawTextButton(ctx, bx, 1, bw, HEADER_H - 2, button.label, CHIP_COLORS.btnText);
                regions.push({ x: bx, y: 1, w: bw, h: HEADER_H - 2, act: button.act });
                bx -= 4;
            }
            if (index === 0) {
                ctx.fillStyle = CHIP_COLORS.sizeText;
                ctx.font = "10px Arial,sans-serif";
                ctx.textAlign = "right";
                ctx.fillText(canvas(aspectInternalValue(aspect?.value), mp?.value, adaptiveRatio), Math.max(0, bx - 8), HEADER_H / 2 + 1);
            }
            // chip rows
            let cy = HEADER_H + ROW_GAP;
            for (const rowItems of rows) {
                for (const item of rowItems) drawChip(ctx, item, cy);
                cy += CHIP_H + ROW_GAP;
            }
            // footer: +LoRA / refresh — then the latent hint on the last segment
            ctx.font = CHIP_FONT;
            const footer = [];
            if (seg.loras.length < MAX_SEG_LORAS) footer.push({ label: t("Add LoRA"), act: "add-lora" });
            footer.push({ label: "↻", act: "refresh-loras" });
            let fx = CHIP_PAD;
            for (const item of footer) {
                const bw = Math.ceil(ctx.measureText(item.label).width) + 12;
                drawTextButton(ctx, fx, cy, bw, CHIP_H - 2, item.label);
                regions.push({ x: fx, y: cy, w: bw, h: CHIP_H - 2, act: item.act });
                fx += bw + ROW_GAP;
            }
            if (isLast()) {
                const note = t(latentContinue
                    ? "Latent continuation is ON: the previous segment's last 7 latent tokens are carried into the next segment; no first-frame keyframe and no pixel overlap are used."
                    : "Latent continuation is OFF: segments are joined with a hard cut and no seam blending.");
                ctx.fillStyle = CHIP_COLORS.noteText;
                ctx.font = "9px Arial,sans-serif";
                ctx.textAlign = "left";
                let clipped = note;
                while (clipped.length > 4 && ctx.measureText(clipped).width > widgetWidth - CHIP_PAD * 2) clipped = clipped.slice(0, -1);
                ctx.fillText(clipped, 0, cy + CHIP_H + NOTE_H / 2);
            }
            ctx.restore();
            ctx.globalAlpha = 1;
        };

        function clearDrag() {
            drag.active = false;
            drag.started = false;
            drag.pending = null;
            drag.list = null;
            drag.fromIdx = -1;
            drag.hoverIdx = -1;
        }
        function commitReorder(listName, fromIdx, hoverIdx) {
            if (!listName || hoverIdx < 0 || fromIdx < 0 || fromIdx === hoverIdx) return;
            const items = seg[listName];
            if (!Array.isArray(items) || fromIdx >= items.length) return;
            const to = Math.max(0, Math.min(items.length - 1, hoverIdx));
            const [moved] = items.splice(fromIdx, 1);
            items.splice(to, 0, moved);
            syncSegmentState();
        }
        function runAction(region) {
            switch (region.act) {
                case "upload": uploadSegment(seg, region.arg); break;
                case "insert": insertSegmentPrompt(seg, index, segmentTagText(seg, index, region.tagKind, region.idx)); break;
                case "mute": {
                    const item = seg.videos?.[region.idx];
                    if (item) {
                        item.muted = !item.muted;
                        syncSegmentState();
                    }
                    break;
                }
                case "remove": {
                    if (region.kind === "first_frame") seg.first_frame = "";
                    else if (region.kind === "last_frame") seg.last_frame = "";
                    else if (Array.isArray(seg[region.list])) seg[region.list].splice(region.idx, 1);
                    syncSegmentState();
                    break;
                }
                case "copy": copyPreviousSegment(index); break;
                case "add-lora": {
                    if (seg.loras.length < MAX_SEG_LORAS) {
                        seg.loras.push({ name: "", strength_model: 1 });
                        syncSegmentState();
                        rebuildSegmentWidgets();
                    }
                    break;
                }
                case "refresh-loras": refreshSegmentLoras(); break;
                default: break;
            }
        }
        w.mouse = function(e, pos, nodeRef) {
            const type = String(e?.type || "");
            const [lx, ly] = localMouse(e, pos);
            if (type === "pointerdown") {
                const region = hitRegion(lx, ly);
                drag.pending = region || null;
                drag.downX = lx;
                drag.downY = ly;
                drag.active = !!(region && region.draggable);
                drag.started = false;
                drag.list = drag.active ? region.list : null;
                drag.fromIdx = drag.active ? region.idx : -1;
                drag.hoverIdx = drag.fromIdx;
                return true;
            }
            if (type === "pointermove") {
                if (drag.active) {
                    if (!drag.started && Math.abs(lx - drag.downX) + Math.abs(ly - drag.downY) > 6) drag.started = true;
                    if (drag.started) {
                        const target = hitRegion(lx, ly);
                        drag.hoverIdx = target && target.list === drag.list ? target.idx : -1;
                        return true;
                    }
                }
                return false;
            }
            if (type === "pointerup" || type === "pointercancel") {
                const pending = drag.pending;
                const moved = Math.abs(lx - drag.downX) + Math.abs(ly - drag.downY);
                const wasDragging = drag.active && drag.started;
                // Capture the drag target before clearDrag wipes the state.
                const reorder = { list: drag.list, fromIdx: drag.fromIdx, hoverIdx: drag.hoverIdx };
                clearDrag();
                if (wasDragging) {
                    commitReorder(reorder.list, reorder.fromIdx, reorder.hoverIdx);
                    return true;
                }
                if (pending && moved <= 6) runAction(pending);
                return true;
            }
            return false;
        };
        return w;
    }

    // ── segment widget tree ──────────────────────────────────────────────────
    const segmentWidgets = [];
    const promptWidgetByIndex = new Map();
    const promptElByIndex = new Map();
    const mediaWidgetByIndex = new Map();
    const loraOptions = entry => {
        const names = Array.isArray(segmentLoras) ? segmentLoras : [];
        const values = ["None", ...names];
        if (entry?.name && !values.includes(entry.name)) values.push(entry.name);
        return values;
    };
    function clearSegmentWidgets() {
        for (const w of segmentWidgets) {
            // DOM-backed widgets (segment prompts) must drop their overlay
            // element explicitly, or removed rows leave ghost textareas behind.
            if (w.element?.parentNode) w.element.parentNode.removeChild(w.element);
            w.onRemove?.();
            const at = node.widgets.indexOf(w);
            if (at >= 0) node.widgets.splice(at, 1);
        }
        segmentWidgets.length = 0;
        segmentRowWidgets.clear();
        promptWidgetByIndex.clear();
        promptElByIndex.clear();
        mediaWidgetByIndex.clear();
    }
    // One canvas-drawn non-interactive label row separating the two 4-shot
    // groups (the 4+4 arrangement).
    function makeGroupSeparator(label) {
        const w = {
            name: `ghh3_group_${label}`,
            type: "ghh3_label",
            value: "",
            options: { serialize: false },
            serialize: false,
            _ghh3Panel: true,
        };
        w.computeSize = () => [0, 18];
        w.draw = function(ctx, nodeRef, width, y) {
            const vueLike = Number(y) <= 2;
            const originX = vueLike ? 0 : 6;
            const originY = vueLike ? 0 : Number(y) || 0;
            this.last_y = Number(y) || 0;
            ctx.save();
            ctx.translate(originX, originY);
            ctx.globalAlpha = 0.9;
            ctx.strokeStyle = "#2a4353";
            ctx.beginPath();
            ctx.moveTo(0, 15);
            ctx.lineTo(Math.max(0, (Number(width) || WIDTH) - 8), 15);
            ctx.stroke();
            ctx.fillStyle = "#7f93a4";
            ctx.font = "bold 10px Arial,sans-serif";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(label, 0, 8);
            ctx.restore();
            ctx.globalAlpha = 1;
        };
        return w;
    }

    // Segments outside the run range collapse to their dimmed chips header:
    // their editable rows are hidden but the data stays intact, so extending
    // the range brings the block back exactly as it was left.
    const segmentRowWidgets = new Map();
    function applyRowHidden(w, hidden) {
        if (!w || w.hidden === hidden) return;
        w.hidden = hidden;
        w.options = { ...(w.options || {}), hidden };
    }
    function segmentInRange(index) {
        return index + 1 >= segmentRange.start && index + 1 <= segmentRange.end;
    }
    function updateSegmentVisibility() {
        for (const [index, rows] of segmentRowWidgets) {
            const hidden = !segmentInRange(index);
            for (const w of rows) applyRowHidden(w, hidden);
        }
        if (node.graph) fitNodeHeight();
    }

    function buildSegmentWidgets() {
        segmentRowWidgets.clear();
        segments.forEach((seg, index) => {
            if (index === 0 || index === 4) {
                const separator = makeGroupSeparator(index === 0 ? t("Shots 1-4") : t("Shots 5-8"));
                node.addCustomWidget(separator);
                segmentWidgets.push(separator);
            }
            const labelPrefix = `${t("Segment")} ${index + 1}`;
            const rows = [];
            const durationW = addPanelWidget("number", `${labelPrefix} · ${t("Duration (seconds)")}`, seg.duration, value => {
                // 全局时长界 1..15（与 Shot 控件/矩阵台/后端钳位同源；R1 深审）
                seg.duration = Math.max(1, Math.min(15, Math.round(Number(value) || 5)));
                durationW.value = seg.duration;
                scheduleSegmentSync();
            }, { min: 2, max: 30, step: 1, precision: 0 });
            rows.push(durationW);
            const promptW = addMultilineWidget(`${labelPrefix} · ${t("Prompt")}`, seg.prompt, t("Segment prompt: click a reference chip to insert its tag"), value => {
                seg.prompt = String(value ?? "");
                scheduleSegmentSync();
            });
            promptWidgetByIndex.set(index, promptW);
            promptElByIndex.set(index, promptW.element);
            rows.push(promptW);
            const mediaW = makeMediaChipsWidget(seg, index);
            node.addCustomWidget(mediaW);
            mediaWidgetByIndex.set(index, mediaW);
            segmentWidgets.push(durationW, promptW, mediaW);
            // Connector rows: the shot's image/video/audio link points live
            // inside the block. The matching input slots (conn_image_i etc.)
            // are bound to these rows, so their sockets render right here.
            // They stay visible even when the block is collapsed by the run
            // range: wiring points are permanent, hidden rows would leave
            // their sockets floating at stale positions.
            for (const { group, label } of CONN_SLOT_GROUPS) {
                const row = makeConnRowWidget(group, index, label);
                node.addCustomWidget(row);
                segmentWidgets.push(row);
            }
            seg.loras.forEach((entry, slot) => {
                const comboW = addPanelWidget("combo", `LoRA ${slot + 1}`, entry.name || "None", value => {
                    if (restoringState) return;
                    const name = !value || value === "None" ? "" : String(value);
                    if (!name) {
                        seg.loras.splice(slot, 1);
                        syncSegmentState();
                        rebuildSegmentWidgets();
                    } else {
                        entry.name = name;
                        syncSegmentState();
                    }
                }, { values: loraOptions(entry) });
                const strengthW = addPanelWidget("number", `LoRA ${slot + 1} · ${t("Model strength")}`, entry.strength_model ?? 1, value => {
                    entry.strength_model = Math.max(-10, Math.min(10, Number(value) || 0));
                    scheduleSegmentSync();
                }, { min: -10, max: 10, step: 0.05, precision: 2 });
                rows.push(comboW, strengthW);
                segmentWidgets.push(comboW, strengthW);
            });
            segmentRowWidgets.set(index, rows);
        });
        updateSegmentVisibility();
    }
    // ── per-segment connection slots (fixed pool of 8 per kind) ──────────────
    // The backend declares conn_image/conn_video/conn_audio Autogrow groups
    // with a MAX_SEGMENTS pool, matching the fixed 4+4 shot blocks: one input
    // slot per shot group, materialized once. In "per segment (in order)"
    // mode slot N feeds shot N.
    const CONN_SLOT_GROUPS = [
        { group: "conn_image", type: "IMAGE", label: t("Picture") },
        { group: "conn_video", type: "VIDEO", label: t("Video") },
        { group: "conn_audio", type: "AUDIO", label: t("Audio") },
    ];
    // A thin row inside a shot block that hosts that shot's link sockets:
    // the input slots carry a {name} widget stub pointing at this row, and
    // the frontend's widget-input-slot layout renders their sockets here.
    function makeConnRowWidget(group, index, label) {
        const name = `${group}_row_${index}`;
        const w = {
            name,
            type: "ghh3_connrow",
            value: "",
            options: { serialize: false },
            serialize: false,
            _ghh3Panel: true,
        };
        w.computeSize = () => [0, 22];
        w.draw = function(ctx, nodeRef, width, y) {
            const vueLike = Number(y) <= 2;
            const originX = vueLike ? 0 : 6;
            const originY = vueLike ? 0 : Number(y) || 0;
            this.last_y = Number(y) || 0;
            ctx.save();
            ctx.translate(originX, originY);
            ctx.globalAlpha = 0.55;
            ctx.fillStyle = "#7f93a4";
            ctx.font = "9px Arial,sans-serif";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(`└ ${label}${t(" (linked)")}`, 26, 12);
            ctx.restore();
            ctx.globalAlpha = 1;
        };
        return w;
    }
    function syncConnSlots() {
        if (!node.graph || !Array.isArray(node.inputs)) return;
        for (const { group, type, label } of CONN_SLOT_GROUPS) {
            for (let i = 0; i < MAX_SEGMENTS; i += 1) {
                const name = `${group}_${i}`;
                const existing = node.inputs.find(inp => inp.name === name);
                if (existing) {
                    // Ensure the row binding exists even on inputs restored
                    // from older workflows.
                    if (!existing.widget?.name) existing.widget = { name: `${group}_row_${i}` };
                    continue;
                }
                let insertAt = node.inputs.length;
                for (let j = node.inputs.length - 1; j >= 0; j -= 1) {
                    const inp = node.inputs[j];
                    if (typeof inp?.name === "string" && inp.name.startsWith(group + "_")) { insertAt = j + 1; break; }
                }
                node.inputs.splice(insertAt, 0, {
                    name,
                    label: `${label} ${i + 1}${t(" (linked)")}`,
                    type,
                    optional: true,
                    widget: { name: `${group}_row_${i}` },
                });
            }
        }
        node.setDirtyCanvas?.(true, true);
    }

    // Fit the node body to its widgets in BOTH directions — grow after an add,
    // shrink after a removal — so the body never keeps large blank areas.
    // node.computeSize() ignores the live layout in the current frontend, so
    // measure the geometry arrange() just computed instead: the bottom edge of
    // the deepest visible widget row plus a small padding.
    function fitNodeHeight() {
        if (!node.graph) return;
        node.arrange?.();
        let bottom = 0;
        for (const w of node.widgets || []) {
            if (w.hidden) continue;
            const y = Number.isFinite(w.y) ? w.y : 0;
            const h = Number(w.computedHeight);
            bottom = Math.max(bottom, y + (Number.isFinite(h) && h > 0 ? h : 30));
        }
        const target = Math.ceil(bottom + 10);
        if (Number.isFinite(target) && target > 120 && Math.abs((node.size?.[1] ?? 0) - target) > 2) {
            node.setSize([node.size[0], target]);
        }
    }

    function rebuildSegmentWidgets() {
        clearSegmentWidgets();
        buildSegmentWidgets();
        // The current frontend assigns widget geometry during layout passes
        // (node.arrange), not per frame — run it after every structural change
        // or newly added rows stay at y=0 and DOM widgets misplace. arrange
        // asserts a graph reference, so skip it while the node is still being
        // constructed (the first draw arranges it once added to the graph).
        if (node.graph) node.arrange?.();
        syncConnSlots();
        fitNodeHeight();
        node.setDirtyCanvas?.(true, true);
    }

    // ── aspect / megapixels widget integration (canvas-drawn, kept native) ───
    normalizeAspectWidget(node);
    installAspectDisplay(node);
    if (aspect) aspect.callback = ((old) => function(v) {
        const internalValue = ASPECT_INTERNAL_VALUES.includes(v) ? v : aspectInternalValue(v);
        old?.call(this, internalValue);
        this.value = internalValue;
        this._ghH3AspectInternalValue = internalValue;
        refreshAdaptiveRatio();
        redrawMediaWidgets();
    })(aspect.callback);
    if (mp) mp.callback = ((old) => function(v) { old?.call(this, v); redrawMediaWidgets(); })(mp.callback);

    // ── legacy schema widgets stay hidden; their values are submitted as before ──
    const legacyHiddenNames = [
        "main_mode", "prompt", "task_type", ...mediaSlots,
        "audio_denoise_strength", "drive_audio_ordinal", "strict_prompt_tags",
        "gh_state_json", "refmods_json", "segments_json",
    ];
    function applyHiddenWidgets() {
        for (const name of legacyHiddenNames) hideWidget(widget(node, name));
        sanitizeHiddenInputs(node);
    }
    applyHiddenWidgets();

    // ── locale switches re-create the widget tree with translated labels ─────
    function rebuildAllWidgets() {
        for (const key of Object.keys(globalWidgets)) {
            const w = globalWidgets[key];
            const at = node.widgets.indexOf(w);
            if (at >= 0) node.widgets.splice(at, 1);
            delete globalWidgets[key];
        }
        clearSegmentWidgets();
        buildGlobalWidgets();
        rebuildSegmentWidgets();
    }
    const onLocaleStorage = () => rebuildAllWidgets();
    window.addEventListener("storage", onLocaleStorage);

    // ── serialization: segments_json stays the authoritative backend payload ──
    const oldSerialize = node.onSerialize;
    node.onSerialize = function(...args) {
        sanitizeHiddenInputs(this);
        syncSegmentsWidget();
        persistState();
        const result = oldSerialize?.apply(this, args);
        const serializedNode = args[0];
        if (serializedNode) {
            serializedNode.properties = serializedNode.properties || {};
            serializedNode.properties[stateKey] = node.properties[stateKey];
        }
        return result;
    };

    // ── restore: rebuild the widget tree from segments_json ──────────────────
    function restoreFrom(configuredState) {
        let restored = {};
        // Priority: the configured snapshot (onConfigure args) and the node
        // properties applied by configure() are authoritative — they come from
        // the saved workflow. The segments_json widget value can be stale: a
        // freshly created node seeds it with a default payload before
        // configure() runs, so it must be consulted last.
        const sources = [configuredState, node.properties?.[stateKey], widget(node, "segments_json")?.value, stateWidget?.value];
        for (const source of sources) {
            if (!source) continue;
            try {
                const parsed = JSON.parse(source);
                if (parsed && (Array.isArray(parsed.segments) || parsed.range || parsed.segmentRange)) {
                    restored = parsed;
                    break;
                }
            } catch {}
        }
        const restoredSegments = Array.isArray(restored.segments) ? restored.segments
            : (Array.isArray(savedState.segments) ? savedState.segments : null);
        if (restoredSegments?.length) {
            segments = restoredSegments.slice(0, MAX_SEGMENTS).map((raw, idx) => normalizeSegment(raw, idx));
        }
        // Always pad to the fixed block count: the eight shot groups exist
        // whether or not the saved workflow used them.
        ensureSegments();
        const restoredRange = restored.range || restored.segmentRange;
        segmentRange = {
            start: Math.max(1, Math.min(MAX_SEGMENTS, Math.round(Number(restoredRange?.start) || 1))),
            end: Math.max(1, Math.min(MAX_SEGMENTS, Math.round(Number(restoredRange?.end) || MAX_SEGMENTS))),
        };
        if (segmentRange.start > segmentRange.end) [segmentRange.start, segmentRange.end] = [segmentRange.end, segmentRange.start];
        const restoredLatent = restored.latentContinue !== undefined ? restored.latentContinue : restored.latent_continue;
        latentContinue = restoredLatent !== undefined ? restoredLatent !== false : savedState.latentContinue !== false;
        activeSegment = Math.max(0, Math.min(segments.length - 1, Math.round(Number(restored.activeSegment ?? savedState.activeSegment) || 0)));
        if (globalWidgets.latent) globalWidgets.latent.value = latentContinue;
        refreshRangeOptions();
        refreshAdaptiveRatio();
        rebuildSegmentWidgets();
        syncSegmentsWidget();
    }
    for (const hook of ["onAdded", "onConfigure", "onGraphConfigured"]) {
        const old = node[hook];
        node[hook] = function(...args) {
            const configuredState = hook === "onConfigure" ? args[0]?.properties?.[stateKey] : null;
            const result = old?.apply(this, args);
            applyHiddenWidgets();
            if (hook === "onAdded") {
                // The node just entered the graph: run one layout pass so the
                // panel rows get their stacked positions immediately (rAF is
                // throttled in background tabs, so this runs synchronously),
                // and materialize the per-shot connection slots.
                if (this.graph) {
                    this.arrange?.();
                    syncConnSlots();
                }
                return result;
            }
            restoringState = true;
            const currentRestoreEpoch = ++restoreEpoch;
            // setTimeout, not requestAnimationFrame: rAF never fires while the
            // tab is hidden or occluded, which would leave the panel unrestored
            // until the tab becomes visible again.
            setTimeout(() => {
                if (currentRestoreEpoch !== restoreEpoch) return;
                restoreFrom(configuredState);
                if (currentRestoreEpoch === restoreEpoch) {
                    restoringState = false;
                    persistState();
                }
            }, 0);
            return result;
        };
    }

    const oldDrawForeground = node.onDrawForeground;
    node.onDrawForeground = function(...args) {
        const result = oldDrawForeground?.apply(this, args);
        drawAspectDisplayOverlay(this, args[0]);
        return result;
    };

    const oldRemoved = node.onRemoved;
    // flush 钩子 watchdog（与分镜/组/矩阵/导入四面板同规）：store 重建换
    // segments_json 对象后钩子随旧对象一起失效，幂等重挂（安装器内部有
    // _lkStudioFlushHook 去重）。
    const segmentsFlushWatchdog = setInterval(() => {
        if (!node.graph) return;
        installSegmentsFlushHook();
    }, 2000);
    node.onRemoved = function(...args) {
        clearInterval(segmentsFlushWatchdog);
        clearTimeout(segmentPersistTimer);
        window.removeEventListener("storage", onLocaleStorage);
        return oldRemoved?.apply(this, args);
    };

    // ── initial build ────────────────────────────────────────────────────────
    setWidget(node, "main_mode", state.mode);
    buildGlobalWidgets();
    ensureSegments();
    rebuildSegmentWidgets();
    syncSegmentsWidget();
    loadSegmentLoras();
    refreshAdaptiveRatio();
    if (!Number(node.size?.[0]) || node.size[0] < WIDTH) {
        node.size[0] = WIDTH;
        node.setDirtyCanvas?.(true, true);
    }
    // Same reasoning as the restore hooks: a timer fires even in hidden tabs,
    // so the initial persist cannot be starved by rAF throttling.
    setTimeout(() => {
        if (restoreEpoch !== 0) return; // a workflow configure is already queued
        restoringState = false;
        persistState();
    }, 0);
    return true;
}

// ── MiniMaxH3分镜 (LKH3Shot) ─────────────────────────────────────────────────
// Eight fixed shot blocks; global model/canvas settings arrive from the
// MiniMaxH3模型设置 node through the settings link, so this node has no
// settings widgets of its own. Run range + latent continuation are plain
// schema widgets on the node and act as the per-block on/off switch: blocks
// outside the range collapse to their dimmed chips header (data preserved).
// ── MiniMaxH3分镜 (LKH3Shot) ─────────────────────────────────────────────────
// One compact shot node: duration/prompt/media live on the schema (sockets for
// media), while per-shot LoRA rows are managed here through the
// hidden shot_json widget.
function createShotPanel(node) {
    // widget-store 重建会换 shot_json 对象——按名现取，杜绝「flush 钩子挂
    // 新对象、sync 写孤儿引用」的口径分裂（矩阵/分镜组面板同规）。
    const findShotJsonW = () => widget(node, "shot_json");
    // The frontend's widget-store restore can lose hidden-widget payloads on
    // round trips, so the panel also mirrors its state into node.properties
    // (which always survive serialization) and prefers them on restore.
    const stateKey = "gh_h3_shot_state";
    node.properties = node.properties || {};

    let loras = [];
    // audio_mode 曾是裸标识符：非严格模式下首次赋值静默落成 window 全局，
    // 但全局尚不存在时的首次"读取"（syncShotJson 序列化）就是
    // ReferenceError——看门狗在加载窗口触发 shot_json 回调后踩中过一次。
    // 正式声明，彻底排掉这颗雷。
    let audioMode = "";
    let loras_fetched = null;
    let loras_fetching = false;
    let restoring = true;
    let restoreEpoch = 0;
    let syncTimer = null;
    const shotWidgets = [];
    let lastRowCount = 0;

    function parseShotJson(strict = false) {
        const sources = [node.properties?.[stateKey], findShotJsonW()?.value];
        for (const source of sources) {
            if (!source) continue;
            try {
                const parsed = JSON.parse(source);
                if (parsed && Array.isArray(parsed.loras)) {
                    loras = parsed.loras;
                    audioMode = typeof parsed.audio_mode === "string"
                        ? parsed.audio_mode.trim().toLowerCase() : "";
                    return true;
                }
            } catch {}
        }
        if (!strict) {
            loras = [];
            audioMode = "";
        }
        return false;
    }
    function syncShotJson() {
        // Never write while a workflow restore is in flight: the restored
        // widget value arrives asynchronously and an early write would clobber
        // it with the pre-restore (empty) state.
        if (restoring) return;
        const value = JSON.stringify({ loras, audio_mode: audioMode });
        const jsonW = findShotJsonW();
        if (jsonW && jsonW.value !== value) jsonW.value = value;
        node.properties[stateKey] = value;
    }
    function scheduleSync() {
        clearTimeout(syncTimer);
        syncTimer = setTimeout(syncShotJson, 250);
    }
    function fetchLoras() {
        if (loras_fetching || loras_fetched) return Promise.resolve(loras_fetched || []);
        loras_fetching = true;
        const names = new Set();
        const jobs = ["LoraLoaderModelOnly", "LoraLoader"].map(async className => {
            try {
                const response = await api.fetchApi(`/object_info/${className}`, { cache: "no-store" });
                if (!response.ok) return;
                const info = await response.json();
                const classNameKey = Object.keys(info)[0];
                const spec = info?.[classNameKey]?.input;
                const field = spec?.required?.lora_name || spec?.optional?.lora_name;
                (Array.isArray(field?.[0]) ? field[0] : []).forEach(n => {
                    if (typeof n === "string" && n && n !== "None") names.add(n);
                });
            } catch {}
        });
        return Promise.all(jobs).then(async () => {
            if (!names.size) {
                try {
                    const response = await api.fetchApi(`/lk/minimax_h3/loras?t=${Date.now()}`, { cache: "no-store" });
                    if (response.ok) {
                        const data = await response.json();
                        (Array.isArray(data.loras) ? data.loras : []).forEach(n => names.add(n));
                    }
                } catch {}
            }
            loras_fetched = [...names].sort((a, b) => a.localeCompare(b));
            loras_fetching = false;
            return loras_fetched;
        });
    }
    function clearPanelWidgets() {
        for (const w of shotWidgets) {
            const at = node.widgets.indexOf(w);
            if (at >= 0) node.widgets.splice(at, 1);
        }
        shotWidgets.length = 0;
    }
    function addRow(type, name, value, callback, options = {}) {
        const w = node.addWidget(type, name, value, callback, options);
        w.serialize = false;
        w.options = { ...(w.options || {}), serialize: false };
        w._ghh3Shot = true;
        shotWidgets.push(w);
        return w;
    }
    function addButtonRow(label, onClick) {
        const w = node.addWidget("button", label, null, () => onClick());
        w.serialize = false;
        w.options = { ...(w.options || {}), serialize: false };
        w._ghh3Shot = true;
        shotWidgets.push(w);
        return w;
    }
    function fit() {
        if (node.graph) node.arrange?.();
        const fitted = typeof node.computeSize === "function" ? node.computeSize() : null;
        if (fitted && Number.isFinite(fitted[1]) && Math.abs(node.size[1] - Math.ceil(fitted[1])) > 2) {
            node.setSize([node.size[0], Math.ceil(fitted[1])]);
        }
        node.setDirtyCanvas?.(true, true);
    }

    function rebuildRows() {
        clearPanelWidgets();
        // ── per-shot audio mode (empty = follow the composer's global mode) ──
        const AUDIO_MODES = [
            ["", t("Follow composer")],
            ["lock_source", t("Lock source audio")],
            ["reference_only", t("Reference only")],
            ["native", t("Native generation")],
        ];
        const audioLabel = (key) => (AUDIO_MODES.find(m => m[0] === key) || AUDIO_MODES[0])[1];
        addRow("combo", t("Audio mode"), audioLabel(audioMode), v => {
            if (restoring) return;
            audioMode = (AUDIO_MODES.find(m => m[1] === v) || AUDIO_MODES[0])[0];
            scheduleSync();
        }, { values: AUDIO_MODES.map(m => m[1]) });
        const loraNames = loras_fetched || [];
        loras.forEach((entry, i) => {
            const values = ["None", ...loraNames];
            if (entry.name && !values.includes(entry.name)) values.push(entry.name);
            const combo = addRow("combo", `LoRA ${i + 1}`, entry.name || "None", v => {
                if (restoring) return;
                const name = !v || v === "None" ? "" : String(v);
                if (!name) { loras.splice(i, 1); scheduleSync(); rebuildRows(); }
                else { entry.name = name; scheduleSync(); }
            }, { values });
            addRow("number", `LoRA ${i + 1} ${t("strength")}`, entry.strength_model ?? 1, v => {
                entry.strength_model = Math.max(-10, Math.min(10, Number(v) || 0));
                scheduleSync();
            }, { min: -10, max: 10, step: 0.05, precision: 2 });
        });
        if (loras.length < MAX_SEG_LORAS) addButtonRow(t("Add LoRA"), () => {
            if (loras.length >= MAX_SEG_LORAS) return;
            loras.push({ name: "", strength_model: 1 });
            scheduleSync();
            rebuildRows();
            fetchLoras().then(() => rebuildRows());
        });
        lastRowCount = shotWidgets.length;
        fit();
    }

    async function refreshLibraries() {
        await fetchLoras();
        rebuildRows();
    }

    // ── lifecycle ────────────────────────────────────────────────────────────
    parseShotJson();
    rebuildRows();
    refreshLibraries();
    // Creation-time init is done: allow panel edits to sync (workflow
    // configure re-arms `restoring` through the hooks below).
    restoring = false;

    // 队列时刻强制 flush：创建期先装一次（R1 深审：原先只在 watchdog 里首挂
    // ——创建后 1.5s 内队列且恰有防抖窗口未落盘的编辑会丢 payload）。
    // watchdog 里的幂等重挂仍保留，兜 store 重建换对象。
    {
        const jsonW0 = (node.widgets || []).find(w => w.name === "shot_json");
        if (jsonW0 && !jsonW0._lkShotFlushHook) {
            jsonW0._lkShotFlushHook = true;
            jsonW0.serializeValue = () => { syncShotJson(); return jsonW0.value; };
        }
    }

    // Watchdog for newer frontends (1.57.6+): they rebuild node.widgets from
    // the schema definition and can wipe dynamically added (serialize:false)
    // panel rows at any widget-store sync.  When the panel rows vanish while
    // the state still holds rows, re-apply them.  Cheap (a filter per 1.5s),
    // and it keeps the LoRA editor alive across frontend updates.
    const panelWatchdog = setInterval(() => {
        if (!node.graph || restoring) return;
        const alive = (node.widgets || []).filter(w => w._ghh3Shot).length;
        if (lastRowCount > 0 && alive === 0) {
            rebuildRows();
            // 同一场 store 重建也会把 schema widget 重置回默认渲染——
            // 顺路把它们的显示值拉回序列化真值。
            resyncSchemaWidgets(node, "segment panel rebuild");
        }
        // 队列时刻强制 flush（防抖窗口内的编辑必须落进本次 payload）；
        // store 重建会换 shot_json 对象，幂等重挂（与矩阵/分镜组面板同规）。
        const jsonW = (node.widgets || []).find(w => w.name === "shot_json");
        if (jsonW && !jsonW._lkShotFlushHook) {
            jsonW._lkShotFlushHook = true;
            jsonW.serializeValue = () => { syncShotJson(); return jsonW.value; };
        }
    }, 1500);

    // 删除节点时清掉 1.5s watchdog：不清的话每个被删的分镜节点都泄漏一整个
    // 面板闭包（node + graph 引用），整个会话累积。
    const oldRemoved = node.onRemoved;
    node.onRemoved = function(...args) {
        clearInterval(panelWatchdog);
        clearTimeout(syncTimer);
        return oldRemoved?.apply(this, args);
    };

    const oldSerialize = node.onSerialize;
    node.onSerialize = function(...args) {
        syncShotJson();
        const serializedNode = args[0];
        if (serializedNode) {
            serializedNode.properties = serializedNode.properties || {};
            serializedNode.properties[stateKey] = node.properties[stateKey];
        }
        return oldSerialize?.apply(this, args);
    };
    // First layout pass once the node is in the graph (the creation-time fit
    // is skipped because the graph reference doesn't exist yet).
    const oldAdded = node.onAdded;
    node.onAdded = function(...args) {
        const result = oldAdded?.apply(this, args);
        if (this.graph) fit();
        return result;
    };
    for (const hook of ["onConfigure", "onGraphConfigured"]) {
        const old = node[hook];
        node[hook] = function(...args) {
            const result = old?.apply(this, args);
            restoring = true;
            const epoch = ++restoreEpoch;
            // The frontend restores widget values asynchronously: retry until
            // the saved rows actually arrive (bounded), never clobber while
            // restoring.
            let attempt = 0;
            const tryRestore = () => {
                if (epoch !== restoreEpoch) return;
                const accepted = parseShotJson(true);
                if (accepted || attempt >= 4) {
                    rebuildRows();
                    restoring = false;
                    return;
                }
                attempt += 1;
                setTimeout(tryRestore, 300);
            };
            setTimeout(tryRestore, 0);
            return result;
        };
    }
    return true;
}

app.registerExtension({
    name: "longvideo.minimax_h3_integration",
    rh: {
        type: "nodes",
        nodes: RH_NODE_IDS,
    },
    async setup() {
        if (typeof app.ensureNodesRegistered !== "function") return;
        await app.ensureNodesRegistered(new Set(RH_NODE_IDS));
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "LKH3LongVideo") {
            // The sampler face stays minimal: the sampling recipe lives in the
            // 采样设置 node / external NOISE-SIGMAS-SAMPLER primitives. Hidden
            // widgets still serialize, so legacy workflows keep their values.
            const previousLongVideo = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = previousLongVideo?.apply(this, arguments);
                const hideNames = new Set([
                    "steps", "shift_video", "shift_audio", "sampler_name", "scheduler",
                    "seed", "control_after_generate", "seed_policy", "context_noise", "cfg",
                ]);
                for (const w of this.widgets || []) {
                    if (hideNames.has(w.name)) {
                        w.hidden = true;
                        w.options = { ...(w.options || {}), hidden: true };
                    }
                }
                return result;
            };
            return;
        }
        if (nodeData.name === "LKH3SegmentGuider") {
            // Output-slot self-healing: canvases saved across output-list changes
            // keep stale serialized names/types (e.g. the removed conditioning
            // output). The Vue render layer can also re-apply the serialized
            // labels after onConfigure, so the fix runs immediately, on the next
            // animation frame and once more after 100ms.
            const EXPECTED_OUTPUTS = [
                { name: "GUIDER", type: "GUIDER" },
                { name: "sampler", type: "SAMPLER" },
                { name: "sigmas", type: "SIGMAS" },
            ];
            const fixOutputs = (node) => {
                if (!node.outputs) return;
                for (let i = 0; i < EXPECTED_OUTPUTS.length; i++) {
                    const want = EXPECTED_OUTPUTS[i];
                    const slot = node.outputs[i];
                    if (slot) {
                        if (slot.name !== want.name) slot.name = want.name;
                        if (slot.type !== want.type) slot.type = want.type;
                    } else {
                        node.addOutput(want.name, want.type);
                    }
                }
                // Ghost sockets: canvases saved across output-list changes can
                // carry MORE serialized outputs than the definition (the removed
                // conditioning output lives on as a 4th socket, and wires may
                // still hang there — the server would index past the returned
                // tuple). Relocate those wires to the expected slot of the same
                // type, then truncate to the definition.
                if (node.outputs.length > EXPECTED_OUTPUTS.length) {
                    for (let i = EXPECTED_OUTPUTS.length; i < node.outputs.length; i++) {
                        for (const lid of (node.outputs[i].links || []).slice()) {
                            const all = node.graph?._links;
                            const lk = typeof all?.get === "function" ? all.get(lid) : all?.[lid];
                            if (!lk || lk.origin_id !== node.id) continue;
                            const target = EXPECTED_OUTPUTS.findIndex((e) => e.type === lk.type);
                            if (target < 0) continue;
                            const dst = node.outputs[target];
                            dst.links = dst.links || [];
                            if (!dst.links.includes(lid)) dst.links.push(lid);
                            lk.origin_slot = target;
                        }
                    }
                    node.outputs.length = EXPECTED_OUTPUTS.length;
                    node.setDirtyCanvas?.(true, true);
                }
            };
            const previousGuiderCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = previousGuiderCreated?.apply(this, arguments);
                fixOutputs(this);
                return result;
            };
            const previousGuiderConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function() {
                const result = previousGuiderConfigure?.apply(this, arguments);
                fixOutputs(this);
                requestAnimationFrame(() => fixOutputs(this));
                setTimeout(() => fixOutputs(this), 100);
                return result;
            };
            return;
        }
        // Output-list self-healing for the runtime-bundle consolidation: old
        // canvases serialize the composer's 5 outputs (CLIP/VAEs removed),
        // the decode node's 4 outputs (latents removed) and the refine's 2
        // (conditioning removed) - truncate ghosts and relocate same-type
        // wires, mirroring the guider's fix.
        const RUNTIME_OUTPUTS = {
            // LKH3Composer deliberately NOT listed: its bundle output is
            // appended after the original five slots, so pre-bundle canvases
            // keep every bare wire on its original slot and need no healing.
            LKH3AVDecode: [
                { name: "frames", type: "IMAGE" },
                { name: "audio", type: "AUDIO" },
                { name: "video_mp4", type: "VIDEO" },
            ],
            LKH3RefineSegments: [
                { name: "AV Latent", type: "LATENT" },
            ],
        };
        if (RUNTIME_OUTPUTS[nodeData.name]) {
            const EXPECTED = RUNTIME_OUTPUTS[nodeData.name];
            const fixNodeOutputs = (node) => {
                if (!node.outputs) return;
                for (let i = 0; i < EXPECTED.length; i++) {
                    const want = EXPECTED[i];
                    const slot = node.outputs[i];
                    if (slot) {
                        if (slot.name !== want.name) slot.name = want.name;
                        if (slot.type !== want.type) slot.type = want.type;
                    } else {
                        node.addOutput(want.name, want.type);
                    }
                }
                if (node.outputs.length > EXPECTED.length) {
                    for (let i = EXPECTED.length; i < node.outputs.length; i++) {
                        for (const lid of (node.outputs[i].links || []).slice()) {
                            const all = node.graph?._links;
                            const lk = typeof all?.get === "function" ? all.get(lid) : all?.[lid];
                            if (!lk || lk.origin_id !== node.id) continue;
                            const target = EXPECTED.findIndex((e) => e.type === lk.type);
                            if (target < 0) continue;
                            const dst = node.outputs[target];
                            dst.links = dst.links || [];
                            if (!dst.links.includes(lid)) dst.links.push(lid);
                            lk.origin_slot = target;
                        }
                    }
                    node.outputs.length = EXPECTED.length;
                    node.setDirtyCanvas?.(true, true);
                }
            };
            const previousCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = previousCreated?.apply(this, arguments);
                fixNodeOutputs(this);
                return result;
            };
            const previousConfigure = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function() {
                const result = previousConfigure?.apply(this, arguments);
                fixNodeOutputs(this);
                requestAnimationFrame(() => fixNodeOutputs(this));
                setTimeout(() => fixNodeOutputs(this), 100);
                return result;
            };
            return;
        }
        if (nodeData.name === "LKH3Shot") {
            const previousShot = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = previousShot?.apply(this, arguments);
                if (!this._ghH3PanelReady && createShotPanel(this)) this._ghH3PanelReady = true;
                return result;
            };
            return;
        }
        if (nodeData.name === "LKH3ShotGroup") {
            const previousGroup = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = previousGroup?.apply(this, arguments);
                if (!this._ghh3GroupPanelReady) {
                    const panel = createGroupPanel(this);
                    if (panel) {
                        this._ghh3GroupPanelReady = true;
                        const prevAdded = this.onAdded;
                        this.onAdded = function() {
                            prevAdded?.apply(this, arguments);
                            panel.onAdded();
                        };
                        const prevConfigure = this.onConfigure;
                        this.onConfigure = function(state) {
                            prevConfigure?.apply(this, arguments);
                            panel.onConfigure(state);
                        };
                        const prevGraphConfigured = this.onGraphConfigured;
                        this.onGraphConfigured = function() {
                            prevGraphConfigured?.apply(this, arguments);
                            panel.onGraphConfigured();
                        };
                        const prevSerialize = this.onSerialize;
                        this.onSerialize = function(data) {
                            prevSerialize?.apply(this, arguments);
                            panel.onSerialize(data);
                        };
                        const prevRemoved = this.onRemoved;
                        this.onRemoved = function() {
                            prevRemoved?.apply(this, arguments);
                            panel.onRemoved();
                        };
                    }
                }
                return result;
            };
            return;
        }
        if (nodeData.name === "LKH3ShotMatrix") {
            const previousMatrix = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = previousMatrix?.apply(this, arguments);
                if (!this._ghh3MatrixPanelReady) {
                    const panel = createMatrixPanel(this);
                    if (panel) {
                        this._ghh3MatrixPanelReady = true;
                        const prevAdded = this.onAdded;
                        this.onAdded = function() {
                            prevAdded?.apply(this, arguments);
                            panel.onAdded();
                        };
                        const prevConfigure = this.onConfigure;
                        this.onConfigure = function(state) {
                            prevConfigure?.apply(this, arguments);
                            panel.onConfigure(state);
                        };
                        const prevGraphConfigured = this.onGraphConfigured;
                        this.onGraphConfigured = function() {
                            prevGraphConfigured?.apply(this, arguments);
                            panel.onGraphConfigured();
                        };
                        const prevSerialize = this.onSerialize;
                        this.onSerialize = function(data) {
                            prevSerialize?.apply(this, arguments);
                            panel.onSerialize(data);
                        };
                        const prevRemoved = this.onRemoved;
                        this.onRemoved = function() {
                            prevRemoved?.apply(this, arguments);
                            panel.onRemoved();
                        };
                    }
                }
                return result;
            };
            return;
        }
        if (nodeData.name === "LKH3DocImport") {
            const previousDocImport = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function() {
                const result = previousDocImport?.apply(this, arguments);
                if (!this._ghh3DocPanelReady) {
                    const docPanel = createDocImportPanel(this, nodeData);
                    if (docPanel) {
                        this._ghh3DocPanelReady = true;
                        const prevAdded = this.onAdded;
                        this.onAdded = function() {
                            prevAdded?.apply(this, arguments);
                            docPanel.onAdded();
                        };
                        const prevConfigure = this.onConfigure;
                        this.onConfigure = function(state) {
                            prevConfigure?.apply(this, arguments);
                            docPanel.onConfigure(state);
                        };
                        const prevRemoved = this.onRemoved;
                        this.onRemoved = function() {
                            prevRemoved?.apply(this, arguments);
                            docPanel.onRemoved();
                        };
                    }
                }
                return result;
            };
            return;
        }
        if (nodeData.name !== NODE) return;
        const previous = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function() {
            const result = previous?.apply(this, arguments);
            if (!this._ghH3PanelReady && createPanel(this)) this._ghH3PanelReady = true;
            return result;
        };
    },
});

// ── 分镜组面板 v2（LKH3ShotGroup）─────────────────────────────────────────
// 视觉对齐旧「长视频操作台」布局：青色描边卡片 + 头部徽章行 + 提示词框 +
// LoRA 快速行 + 虚线「＋添加分镜」。整块面板是单个 DOM widget，
// 状态仍双镜像（properties + group_json），后端语义不变。

const GROUP_AUDIO_MODES = [
    ["", "Follow composer"],
    ["lock_source", "Lock source audio"],
    ["reference_only", "Reference only"],
    ["native", "Native generation"],
];
const GROUP_MAX_LORAS = 4;
// 粘贴仲裁：同页多个分镜组面板时，一次粘贴只由最近活跃的面板响应
// （token 比对 + 活跃度门槛，避免抢 ComfyUI 原生的画布图片粘贴）。
let lkgrpActiveToken = null;
let lkgrpActiveTs = 0;
const GROUP_PANEL_WIDTH = 460;
const GROUP_MAX_SHOTS = 3;

let groupLorasCache = null;
async function fetchGroupLoras(force = false) {
    if (groupLorasCache && !force) return groupLorasCache;
    let names = [];
    try {
        for (const route of ["/object_info/LoraLoaderModelOnly", "/object_info/LoraLoader"]) {
            const response = await api.fetchApi(route, { cache: "no-store" });
            if (!response.ok) continue;
            const info = await response.json();
            for (const entry of Object.values(info || {})) {
                const input = entry?.input?.required?.lora_name;
                if (Array.isArray(input) && Array.isArray(input[0])) names.push(...input[0]);
            }
            if (names.length) break;
        }
    } catch (error) { /* 落到本包路由 */ }
    if (!names.length) {
        try {
            const response = await api.fetchApi(`${SEGMENT_LORA_ROUTE}?t=${Date.now()}`, { cache: "no-store" });
            const data = response.ok ? await response.json() : {};
            if (Array.isArray(data.loras)) names = data.loras;
        } catch (error) {
            console.warn("[MiniMax H3 Integration] LoRA list unavailable:", error);
        }
    }
    groupLorasCache = [...new Set(names)].sort((a, b) => a.localeCompare(b));
    return groupLorasCache;
}

let lkgrpStyleInstalled = false;
function ensureGroupPanelStyle() {
    if (lkgrpStyleInstalled || typeof document === "undefined") return;
    const style = document.createElement("style");
    style.textContent = `
      .lkgrp-root{display:flex;flex-direction:column;gap:8px;padding:2px 2px 6px;font:12px/1.4 Arial,sans-serif;color:#e1e9ef}
      .lkgrp-card{border:1px solid #2e6f86;border-radius:8px;background:#1a2938;overflow:hidden;box-shadow:0 0 0 1px rgba(24,189,211,.12)}
      .lkgrp-card.lkgrp-collapsed{background:#16222d}
      .lkgrp-card.lkgrp-empty{opacity:.45}
      .lkgrp-head{display:flex;align-items:center;gap:6px;padding:6px 8px;background:#213548;border-bottom:1px solid #2e6f86}
      .lkgrp-card.lkgrp-collapsed .lkgrp-head{border-bottom:0}
      .lkgrp-badge{font-size:11px;font-weight:bold;color:#7fe3ef;white-space:nowrap}
      .lkgrp-head .lkgrp-label{font-size:10px;color:#7f93a4;white-space:nowrap}
      .lkgrp-badge .lkgrp-main-tag{font-size:9px;color:#0db5e8;border:1px solid #1e6f86;border-radius:4px;padding:0 4px;margin-left:4px;vertical-align:1px}
      .lkgrp-head input[type=number],.lkgrp-head select{background:#12202c;color:#dbe8f1;border:1px solid #354b5d;border-radius:4px;font:11px Arial,sans-serif;padding:2px 4px;height:22px}
      .lkgrp-head input[type=number]{width:52px}
      .lkgrp-head select{max-width:96px}
      .lkgrp-spacer{flex:1}
      .lkgrp-toggle{border:1px solid #3a5363;border-radius:4px;background:#1d2b36;color:#cfe0ea;padding:1px 7px;cursor:pointer;font-size:10px}
      .lkgrp-toggle:hover{border-color:#18bdd3;color:#fff}
      .lkgrp-body{display:flex;flex-direction:column;gap:6px;padding:7px 8px 8px}
      .lkgrp-prompt{width:100%;min-height:84px;resize:vertical;overflow:auto;box-sizing:border-box;border:1px solid #2c4356;border-radius:6px;background:#1d2731;color:#e1e9ef;padding:7px;font:12px/1.4 Arial,sans-serif;outline:none;scrollbar-width:thin;scrollbar-color:#1f3540 transparent}
      .lkgrp-prompt::placeholder{color:#52616d}
      .lkgrp-prompt:focus{border-color:#18bdd3}
      .lkgrp-row{display:flex;align-items:center;gap:5px;width:100%;min-width:0}
      .lkgrp-row select{flex:1 1 120px;min-width:0;width:auto;max-width:100%}
      .lkgrp-row input[type=number]{flex:0 0 56px}
      .lkgrp-row .lkgrp-x{flex:0 0 auto}
      .lkgrp-row select{flex:1;min-width:0;background:#12202c;color:#dbe8f1;border:1px solid #354b5d;border-radius:4px;font:11px Arial,sans-serif;padding:2px 4px;height:22px}
      .lkgrp-row input[type=number]{width:56px;background:#12202c;color:#dbe8f1;border:1px solid #354b5d;border-radius:4px;font:11px Arial,sans-serif;height:22px;padding:2px 4px}
      .lkgrp-row .lkgrp-x{border:0;background:transparent;color:#c6d4de;font-size:12px;cursor:pointer;padding:0 3px}
      .lkgrp-row .lkgrp-x:hover{color:#ff8f8f}
      .lkgrp-label{font-size:10px;color:#7f93a4;white-space:nowrap}
      .lkgrp-number{display:flex;align-items:center;border:1px solid #354b5d;border-radius:4px;overflow:hidden;background:#12202c;height:24px}
      .lkgrp-number button{border:0;background:#1d2b36;color:#cfe0ea;width:20px;height:100%;cursor:pointer;font-size:10px;padding:0}
      .lkgrp-number button:hover{background:#294955;color:#fff}
      .lkgrp-number input{width:44px;height:100%;border:0;background:#12202c;color:#dbe8f1;font:11px Arial,sans-serif;text-align:center;padding:0 2px;outline:none}
      .lkgrp-head select,.lkgrp-row select{-webkit-appearance:none;appearance:none;background-image:linear-gradient(45deg,transparent 50%,#7f93a4 50%),linear-gradient(135deg,#7f93a4 50%,transparent 50%);background-position:calc(100% - 12px) 9px,calc(100% - 7px) 9px;background-size:5px 5px;background-repeat:no-repeat;padding-right:18px}
      .lkgrp-chip{border:1px dashed #35526a;border-radius:5px;background:#16242f;color:#9fc6d4;padding:2px 8px;cursor:pointer;font-size:10px}
      .lkgrp-chip:hover{border-color:#18bdd3;color:#dff4f7}
      .lkgrp-chips{display:flex;gap:5px;flex-wrap:wrap}
      .lkgrp-add{border:1px dashed #35526a;border-radius:7px;background:transparent;color:#9fc6d4;padding:6px;cursor:pointer;font-size:11px;text-align:center;width:100%}
      .lkgrp-badge[draggable="true"]{cursor:grab}
      .lkgrp-badge[draggable="true"]:active{cursor:grabbing}
      .lkgrp-mchip{cursor:grab}
      .lkgrp-drop-target{border-color:#18bdd3 !important;box-shadow:0 0 0 2px rgba(24,189,211,.35) inset;background:#1b3142 !important}
      .lkgrp-add:hover{border-color:#18bdd3;color:#dff4f7}
      .lkgrp-hint{font-size:10px;color:#52616d;line-height:1.3}
    `;
    document.head.appendChild(style);
    lkgrpStyleInstalled = true;
}

// ── 全局编号引擎（Composer 权威）───────────────────────────────────────────
// 从每个 Composer 的「分镜序列」口正向遍历链：散点 = 1 镜；组 = 参与镜数
// （enabled/有内容）。产出 (a) 激活节点集合——只有挂在 Composer 主链上的
// 组/散点才显示全局序号（分支链不激活，防止分支导致编号混乱）；
// (b) 每个节点的链前镜数（groupBase）。
let lkgrpNumbering = { stamp: 0, baseByNode: new Map(), activeNodes: new Set() };
let lkgrpNumberingPending = null;   // 闸命中后的补偿重算定时器（合并不丢最后一次）

// 单节点参与统计（2026-12-07 自 lkgrpRefreshNumbering 上提为模块级单一事实
// 源）：count=参与镜数（与后端 execute 口径逐字对应），duration=参与镜时长
// 合计（静音 stub = 1s = 后端 MIN_DURATION，行值已由面板 normalizeRow 钳
// 1-15），muted=静音参与镜数。编号引擎取 .count；矩阵头部统计沿链汇总全部。
function lkgrpParticipatingStats(node) {
    if (node.type === "LKH3Shot") {
        const w = (node.widgets || []).find(w2 => w2.name === "duration");
        const d = Math.round(Number(w?.value));
        return { count: 1, duration: Number.isFinite(d) ? Math.max(1, Math.min(15, d)) : 5, muted: 0 };
    }
    if (node.type === "LKH3ShotMatrix") {
        const st = node.properties?.["gh_h3_matrix_state"];
        let count = 0, duration = 0, muted = 0;
        (st?.shots || []).forEach((s) => {
            // 矩阵口径 = 后端 execute 逐字对应：有内容即参与（静音镜以
            // 1 秒空镜 stub 占位），空行透明。
            const content = String(s.prompt || "").trim() ||
                (s.images || []).length || (s.videos || []).length ||
                (s.audios || []).length || s.first_frame || s.last_frame;
            if (!content) return;
            count += 1;
            if (s.muted === true) { muted += 1; duration += 1; }
            else {
                const d = Math.round(Number(s.duration));
                duration += Number.isFinite(d) ? Math.max(1, Math.min(15, d)) : 5;
            }
        });
        return { count, duration, muted };
    }
    if (node.type === "LKH3ShotGroup") {
        const st = node.properties?.["gh_h3_group_state"];
        let count = 0, duration = 0, muted = 0;
        (st?.shots || []).forEach((s, i) => {
            // 与后端展平口径一致：主镜卡（首卡）只看内容不看 enabled
            // （主镜 enabled 恒为 true，空主镜不参与）；弹出镜看
            // enabled/内容。
            const content = String(s.prompt || "").trim() ||
                (s.images || []).length || (s.videos || []).length ||
                (s.audios || []).length || s.first_frame || s.last_frame;
            if (i === 0 ? !content : !(s.enabled || content)) return;
            count += 1;
            const d = Math.round(Number(s.duration));
            duration += Number.isFinite(d) ? Math.max(1, Math.min(15, d)) : 5;
        });
        return { count, duration, muted };
    }
    return { count: 0, duration: 0, muted: 0 };
}

function lkgrpRefreshNumbering() {
    // 防重入闸：多面板同图时每个 watchdog 都会触发全图遍历——200ms 内的
    // 重复触发合并为一次（stamp 本为此而设，此前是死代码）。闸命中不再裸
    // return（R1 深审：会吞掉紧随其后的合法重算，徽标编号要等下个 watchdog
    // 周期才刷新）——记一个 220ms 后的补偿 tick，只保留最后一次。
    if (lkgrpNumbering.stamp && Date.now() - lkgrpNumbering.stamp < 200) {
        if (!lkgrpNumberingPending) {
            lkgrpNumberingPending = setTimeout(() => {
                lkgrpNumberingPending = null;
                lkgrpRefreshNumbering();
            }, 220);
        }
        return;
    }
    const baseByNode = new Map();
    const activeNodes = new Set();
    const composers = (app.graph?._nodes || []).filter(n => n.type === "LKH3Composer");
    const groupInOf = (node) => {
        // Composer 的链入口叫 shot_group_chain，组/散点叫 group_in
        const inName = node.type === "LKH3Composer" ? "shot_group_chain" : "group_in";
        const linkId = (node.inputs || []).find(i => i.name === inName)?.link;
        if (linkId == null) return null;
        const links = app.graph.links;
        const link = typeof links.get === "function" ? links.get(linkId) : links[linkId];
        return link ? app.graph.getNodeById(link.origin_id) : null;
    };
    const participating = (node) => lkgrpParticipatingStats(node).count;
    for (const composer of composers) {
        // 分镜序列口支持多连线（分支扩展）：每条入线是一条链，按连线顺序
        // 依次展平编号。Composer 入口名 shot_group_chain，组/散点 group_in。
        const inSlot = (composer.inputs || []).find(i => i.name === "shot_group_chain");
        const linkIds = inSlot?.link != null ? [inSlot.link]
            : (inSlot?.links || []);
        for (const linkId of linkIds) {
            if (linkId == null) continue;
            const links = app.graph.links;
            const firstLink = typeof links.get === "function" ? links.get(linkId) : links[linkId];
            const chainTail = firstLink ? app.graph.getNodeById(firstLink.origin_id) : null;
            if (!chainTail) continue;
            // 沿链尾反向收集整条链（链尾在前）：链尾自身也算链成员——
            // 它才是直接挂在 Composer 上的节点，漏掉它会让整条链的
            // 激活判定颠倒（直接接编排的节点永远「未接编排」）。
            const chain = [];
            let cur = chainTail;
            const seenChain = new Set();
            while (cur && !seenChain.has(cur.id)) {
                seenChain.add(cur.id);
                chain.push(cur);
                cur = groupInOf(cur);
            }
            chain.reverse(); // 链头在前
            let run = 0;
            for (const upstreamNode of chain) {
                if (activeNodes.has(upstreamNode.id)) continue; // 多分支重复引用：首个激活
                activeNodes.add(upstreamNode.id);
                const n = participating(upstreamNode);
                baseByNode.set(upstreamNode.id, run);
                run += n;
            }
        }
    }
    // 非 Composer 链回填（实机反馈：矩阵台之前接分镜，tile 编号不反映上游）——
    // 未挂编排的矩阵/组也统计其 group_in 上游参与镜数（baseByNode 单独回填，
    // 不进 activeNodes：徽章保留「未接编排」标签，但编号含上游偏移）。
    for (const n of (app.graph?._nodes || [])) {
        if (n.type !== "LKH3ShotMatrix" && n.type !== "LKH3ShotGroup" && n.type !== "LKH3Shot") continue;
        if (activeNodes.has(n.id) || baseByNode.has(n.id)) continue;
        if (!groupInOf(n)) continue; // 无上游：本地编号，无需回填
        let cnt = 0;
        const seenBack = new Set();
        let curBack = n;
        while (curBack && !seenBack.has(curBack.id)) {
            seenBack.add(curBack.id);
            const up = groupInOf(curBack);
            if (!up) break;
            cnt += participating(up);
            curBack = up;
        }
        if (cnt) baseByNode.set(n.id, cnt);
    }
    lkgrpNumbering = { stamp: Date.now(), baseByNode, activeNodes };
}

function createGroupPanel(node) {
    ensureGroupPanelStyle();
    const stateKey = "gh_h3_group_state";
    // widget-store 重建会换 group_json 对象——按名现取（矩阵面板同规），
    // 杜绝「flush 钩子挂新对象、sync 写孤儿引用」的口径分裂。
    const findGroupJsonW = () => (node.widgets || []).find(w2 => w2.name === "group_json");
    const defaultShot = () => ({
        duration: 5, prompt: "", audio_mode: "", loras: [],
        images: [], videos: [], audios: [], first_frame: "", last_frame: "",
        inherit_refs: true, enabled: false, expanded: false,
    });
    let shots = [defaultShot(), defaultShot(), defaultShot()];
    let restoring = false;
    let restoreEpoch = 0;
    let epochAtRestoreStart = 0;
    let syncTimer = null;
    let loras = [];
    let rootEl = null;
    let panelWidget = null;
    // （高度改为状态估算，见 estimateHeight）

    const snapshot = () => JSON.parse(JSON.stringify({ shots }));

    const parseGroupState = (strict) => {
        let raw = node.properties?.[stateKey];
        const jsonWidget = findGroupJsonW();
        if ((!raw || !strict) && jsonWidget?.value) {
            try { raw = JSON.parse(jsonWidget.value); } catch { raw = null; }
        }
        let parsed = null;
        try { parsed = typeof raw === "string" ? JSON.parse(raw) : raw; } catch { parsed = null; }
        const rows = parsed?.shots;
        if (!Array.isArray(rows)) {
            if (!strict) shots = [defaultShot(), defaultShot(), defaultShot()];
            return false;
        }
        const clamp = (value, low, high, fallback) => {
            const numeric = Math.round(Number(value));
            return Number.isFinite(numeric) ? Math.max(low, Math.min(high, numeric)) : fallback;
        };
        // normalizeRow（沿用旧操作台 normalizeSegment 的结构）：逐字段类型收敛 +
        // 钳制 + 过滤，手改 group_json 也不会让面板出现坏值。
        const normalizeRow = (raw, index) => {
            const row = raw && typeof raw === "object" ? raw : {};
            const audio = typeof row.audio_mode === "string" ? row.audio_mode.trim().toLowerCase() : "";
            return {
                duration: clamp(row.duration, 1, 15, 5),
                prompt: String(row.prompt || ""),
                audio_mode: ["lock_source", "reference_only", "native"].includes(audio) ? audio : "",
                loras: (Array.isArray(row.loras) ? row.loras : [])
                    .map(item => typeof item === "string"
                        ? { name: item, strength_model: 1 }
                        : { name: String(item?.name || ""),
                            // 同上：isFinite 守卫保住合法的 0。
                            strength_model: Math.max(-10, Math.min(10, (() => {
                                const s = Number(item?.strength_model);
                                return Number.isFinite(s) ? s : 1;
                            })())) })
                    .filter(item => item.name).slice(0, GROUP_MAX_LORAS),
                images: (Array.isArray(row.images) ? row.images : [])
                    .map(item => String(item || "").trim()).filter(Boolean),
                videos: (Array.isArray(row.videos) ? row.videos : [])
                    .map(item => String(item || "").trim()).filter(Boolean),
                audios: (Array.isArray(row.audios) ? row.audios : [])
                    .map(item => String(item || "").trim()).filter(Boolean),
                first_frame: String(row.first_frame || "").trim(),
                last_frame: String(row.last_frame || "").trim(),
                inherit_refs: row.inherit_refs !== false,
                enabled: index === 0 ? true : !!row.enabled,
                expanded: index === 0 ? true : !!row.expanded,
            };
        };
        shots = [0, 1, 2].map((i) => normalizeRow(rows[i], i));
        return true;
    };

    const syncGroupJson = () => {
        if (restoring) return;
        const payload = JSON.stringify(snapshot());
        const w = findGroupJsonW();
        if (w) w.value = payload;
        node.properties = node.properties || {};
        node.properties[stateKey] = JSON.parse(payload);
    };
    const scheduleSync = () => {
        if (restoring) return;
        if (syncTimer) clearTimeout(syncTimer);
        syncTimer = setTimeout(syncGroupJson, 250);
    };

    const el = (tag, cls, text) => {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text !== undefined) e.textContent = text;
        return e;
    };
    // 面板高度按状态确定性估算（卡片头 36 / 展开体 = 提示词 100 + 行 26 /
    // 加钮 30 / 提示 20 / 卡距 8 / 底部 42），不依赖运行时测量。
    const estimateHeight = () => {
        let h = 14;
        for (const shot of shots) {
            h += 36;
            if (shot.expanded) {
                h += 100;
                h += shot.loras.length * 26 + 30;
                if (shot !== shots[0]) h += 20;
            }
            h += 8;
        }
        h += 42;
        return Math.max(150, h);
    };
    let fitScheduled = false;
    const fit = () => {
        if (!node.graph || fitScheduled) return; // createNode 阶段未入图：布局由 onAdded 补
        fitScheduled = true;
        requestAnimationFrame(() => {
            fitScheduled = false;
            if (!node.graph) return;
            try {
                node.setSize?.([GROUP_PANEL_WIDTH, estimateHeight() + 8]);
                app.graph.setDirtyCanvas?.(true, true);
            } catch { /* 未入图阶段静默 */ }
        });
    };
    const measure = () => {
        if (!rootEl) return;
        fit();
    };

    // 全局序号：沿 上游分镜组 连线回溯，统计链上位于本组之前的参与镜数
    // （散点 = 1 镜；组 = enabled/有内容的镜数；成环或断线即停）。
    // 全局序号：查 Composer 权威编号引擎。本组不在任何 Composer 主链上
    // （未激活）→ 返回 null → 徽章回落组内号；激活 → 上游链前镜数。
    const countShotsBefore = () => {
        // 与 render 同口径去 activeNodes 门（R2 F-3）：非激活链也有回填的
        // 上游计数——门控会让 watchdog 的变化判据恒 null，上游增删镜不重渲染。
        return lkgrpNumbering.baseByNode.get(node.id) ?? 0;
    };
    let lastUpstreamShots = null;
    let dragInProgress = false;
    // 粘贴上传目标：最近点击/编辑的卡（默认主镜）。剪贴板里的图片直接
    // 进入该卡的参考列表——截图类参考无需经过文件选择框。
    let activeCardIndex = 0;
    const myToken = Symbol();
    const handlePasteImage = async (ev) => {
        if (restoring) return;
        // 焦点驱动：提示词栏（或任何输入框）处于输入状态 = 这次粘贴是文字，
        // 完全交给默认行为——即使剪贴板是"文字+图片"混合内容也不拦截上传
        // （否则文字会被错误吞掉）。非输入状态才尝试粘贴图片进参考列表。
        const target = ev.target;
        const inTextEntry = target instanceof HTMLTextAreaElement
            || target instanceof HTMLInputElement
            || (target && target.isContentEditable);
        if (inTextEntry) return;
        const items = ev.clipboardData?.items;
        if (!items) return;
        const imageItem = [...items].find(it => it.kind === "file" && it.type.startsWith("image/"));
        if (!imageItem) return; // 剪贴板无图片：不拦截
        // 仲裁：只有最近活跃的分镜组面板响应这一次粘贴（10s 活跃度门槛，
        // 超时放行给 ComfyUI 原生的画布图片粘贴）。
        if (lkgrpActiveToken !== myToken) return;
        if (Date.now() - lkgrpActiveTs > 10000) return;
        ev.preventDefault(); ev.stopPropagation();
        const file = imageItem.getAsFile();
        if (!file) return;
        try {
            // 专用子目录：绝不与 ComfyUI 原生粘贴目录（input/pasted/）或
            // 其他来源混用——清理时不存在归属歧义。
            const name = await uploadFile(file, "LK_paste");
            const shot = shots[activeCardIndex];
            if (!shot) return;
            shot.images.push(name);
            scheduleSync(); render();
        } catch (error) {
            console.warn("[MiniMax H3 Integration] Paste upload failed:", error);
        }
    };
    document.addEventListener("paste", handlePasteImage, true);

    const renderCard = (shot, index, globalNo, globalActive) => {
        const main = index === 0;
        const card = el("div", "lkgrp-card" + (shot.expanded ? "" : " lkgrp-collapsed"));
        // 粘贴目标追踪：点击/编辑某卡时它成为粘贴目标
        card.addEventListener("pointerdown", () => {
            activeCardIndex = index;
            lkgrpActiveToken = myToken;
            lkgrpActiveTs = Date.now();
        }, true);
        const head = el("div", "lkgrp-head");
        const badge = el("span", "lkgrp-badge",
            globalActive
                ? (globalNo == null ? t("— (empty, not queued)") : `${t("Shot")} ${globalNo}`)
                : (globalNo == null ? t("— (empty, not queued)") : `${t("Shot")} ${globalNo}${t(" (unwired)")}`));
        if (!globalActive || globalNo == null) badge.style.color = "#8298a9";
        badge.draggable = true;
        badge.title = t("Drag the badge onto another shot card to swap order");
        if (main) {
            const tag = el("span", "lkgrp-main-tag", t("Main"));
            badge.appendChild(tag);
        }
        // 卡序拖拽：徽章拖起，落到目标卡上换序（shots 数组 splice）
        badge.addEventListener("dragstart", ev => {
            dragInProgress = true;
            ev.dataTransfer.setData("text/lkgrp-shot", JSON.stringify({ idx: index, nodeId: node.id }));
            ev.dataTransfer.effectAllowed = "move";
        });
        badge.addEventListener("dragend", () => { dragInProgress = false; });
        card.addEventListener("dragover", ev => {
            if ([...ev.dataTransfer.types].includes("text/lkgrp-shot")) {
                ev.preventDefault();
                ev.stopPropagation();
                card.classList.add("lkgrp-drop-target");
            }
        });
        card.addEventListener("dragleave", () => card.classList.remove("lkgrp-drop-target"));
        card.addEventListener("drop", ev => {
            ev.preventDefault(); ev.stopPropagation();
            card.classList.remove("lkgrp-drop-target");
            let src = null;
            try { src = JSON.parse(ev.dataTransfer.getData("text/lkgrp-shot") || "null"); } catch { src = null; }
            if (!src) return;
            if (src.nodeId !== node.id) return; // 跨节点拖拽：忽略（各自组内排序）
            if (src.idx === index) return;
            const moved = shots.splice(src.idx, 1)[0];
            if (!moved) return;
            shots.splice(index, 0, moved);
            scheduleSync(); render();
        });
        head.appendChild(badge);
        const duration = el("input");
        duration.type = "number"; duration.min = "1"; duration.max = "15"; duration.step = "1";
        duration.value = shot.duration;
        duration.title = t("Duration (seconds)");
        duration.addEventListener("change", () => {
            shot.duration = Math.max(1, Math.min(15, Math.round(Number(duration.value) || 5)));
            duration.value = shot.duration;
            scheduleSync();
        });
        head.appendChild(duration);
        duration.style.display = "none";
        // 步进器（沿用旧操作台 number 控件的结构）：◀ 值 ▶
        const durWrap = el("div", "lkgrp-number");
        durWrap.title = t("Duration (seconds)");
        const durInput = el("input");
        durInput.type = "number"; durInput.min = "1"; durInput.max = "15";
        durInput.value = shot.duration;
        const setDuration = value => {
            shot.duration = Math.max(1, Math.min(15, Math.round(Number(value)) || 5));
            durInput.value = Number.isInteger(shot.duration) ? shot.duration : shot.duration.toFixed(2);
            scheduleSync();
        };
        const leftB = el("button", undefined, "\u25C0");
        leftB.addEventListener("click", () => setDuration(Number(durInput.value || 2) - 1));
        const rightB = el("button", undefined, "\u25B6");
        rightB.addEventListener("click", () => setDuration(Number(durInput.value || 2) + 1));
        durInput.addEventListener("change", () => setDuration(durInput.value));
        durWrap.append(leftB, durInput, rightB);
        head.insertBefore(durWrap, head.querySelector("select"));
        const audioSel = el("select");
        for (const [key, text] of GROUP_AUDIO_MODES) {
            const opt = el("option", undefined, t(text)); opt.value = key;
            audioSel.appendChild(opt);
        }
        audioSel.value = shot.audio_mode || "";
        audioSel.title = t("Audio reference mode: how this shot's generated audio treats the reference audio (Follow composer = use the composer node's global setting)");
        head.appendChild(el("span", "lkgrp-label", t("Audio reference mode")));
        audioSel.addEventListener("change", () => { shot.audio_mode = audioSel.value; scheduleSync(); });
        head.appendChild(audioSel);
        head.appendChild(el("span", "lkgrp-spacer"));
        if (!main) {
            const inheritSel = el("select");
            for (const [value, text] of [["inherit", t("Inherit main shot")], ["own", t("Standalone")]]) {
                const opt = el("option", undefined, text); opt.value = value;
                inheritSel.appendChild(opt);
            }
            inheritSel.value = shot.inherit_refs ? "inherit" : "own";
            inheritSel.title = t("Reference media: whether this shot's ref images/videos/audio follow the main shot (Inherit main shot) or use the standalone references uploaded via buttons (Standalone)");
            head.appendChild(el("span", "lkgrp-label", t("Reference media")));
            inheritSel.addEventListener("change", () => {
                shot.inherit_refs = inheritSel.value === "inherit";
                scheduleSync();
            });
            head.appendChild(inheritSel);
        }
        const toggle = el("button", "lkgrp-toggle", shot.expanded ? "▲" : "▼");
        toggle.addEventListener("click", () => {
            shot.expanded = !shot.expanded;
            if (shot.expanded && !main) shot.enabled = true;
            syncGroupJson();
            render();
        });
        head.appendChild(toggle);
        card.appendChild(head);

        if (shot.expanded) {
            const body = el("div", "lkgrp-body");
            const prompt = el("textarea", "lkgrp-prompt");
            prompt.placeholder = t("Segment prompt (appended after the film-wide prompt)…");
            prompt.value = shot.prompt;
            prompt.addEventListener("focus", () => {
                activeCardIndex = index;
                lkgrpActiveToken = myToken;
                lkgrpActiveTs = Date.now();
            });
            prompt.addEventListener("input", () => { shot.prompt = prompt.value; scheduleSync(); });
            body.appendChild(prompt);

            const loraBox = el("div", "lkgrp-chips");
            shot.loras.forEach((lora, li) => {
                const row = el("div", "lkgrp-row");
                row.appendChild(el("span", "lkgrp-label", `LoRA${li + 1}`));
                const sel = el("select");
                for (const name of (loras.length ? loras : [lora.name])) {
                    const opt = el("option", undefined, name); opt.value = name;
                    sel.appendChild(opt);
                }
                sel.value = lora.name;
                sel.addEventListener("change", () => { lora.name = sel.value; scheduleSync(); });
                row.appendChild(sel);
                const strength = el("input");
                strength.type = "number"; strength.min = "-10"; strength.max = "10"; strength.step = "0.05";
                strength.value = lora.strength_model; strength.title = t("strength");
                strength.addEventListener("change", () => {
                    lora.strength_model = Math.max(-10, Math.min(10, Number(strength.value) || 0));
                    scheduleSync();
                });
                row.appendChild(strength);
                const x = el("button", "lkgrp-x", "×"); x.title = t("Remove");
                x.addEventListener("click", () => { shot.loras.splice(li, 1); scheduleSync(); render(); });
                row.appendChild(x);
                loraBox.appendChild(row);
            });
            if (shot.loras.length < GROUP_MAX_LORAS) {
                const addLora = el("button", "lkgrp-chip", t("+ LoRA"));
                addLora.addEventListener("click", () => {
                    shot.loras.push({ name: loras[0] || "", strength_model: 1.0 });
                    scheduleSync(); render();
                });
                loraBox.appendChild(addLora);
            }
            body.appendChild(loraBox);

            {
                // 媒体上传区（沿用旧操作台的按钮驱动方式）：所有镜都可按钮上传
                const mediaBox = el("div", "lkgrp-chips");
                const mediaChips = el("div", "lkgrp-chips");
                const chipRemove = (chip, list, idx) => {
                    chip.className = "lkgrp-chip";
                    chip.style.color = "#ffb0b0";
                    chip.textContent = "× " + chip.textContent;
                    chip.addEventListener("click", ev => {
                        ev.stopPropagation();
                        list.splice(idx, 1);
                        scheduleSync(); render();
                    });
                };
                const wireMediaDrag = (chip, kind, idx) => {
                    chip.draggable = true;
                    chip.classList.add("lkgrp-mchip");
                    chip.addEventListener("dragstart", ev => {
                        dragInProgress = true;
                        ev.dataTransfer.setData("text/lkgrp-media", JSON.stringify({ kind, idx, nodeId: node.id }));
                        ev.dataTransfer.effectAllowed = "move";
                    });
                    chip.addEventListener("dragend", () => { dragInProgress = false; });
                    chip.addEventListener("dragover", ev => {
                        if ([...ev.dataTransfer.types].includes("text/lkgrp-media")) {
                            ev.preventDefault();
                            ev.stopPropagation();
                            chip.classList.add("lkgrp-drop-target");
                        }
                    });
                    chip.addEventListener("dragleave", () => chip.classList.remove("lkgrp-drop-target"));
                    chip.addEventListener("drop", ev => {
                        ev.preventDefault(); ev.stopPropagation();
                        chip.classList.remove("lkgrp-drop-target");
                        let src = null;
                        try { src = JSON.parse(ev.dataTransfer.getData("text/lkgrp-media") || "null"); } catch { src = null; }
                        if (!src || src.nodeId !== node.id) return; // 跨组拖拽：忽略
                        if (src.kind !== kind || src.idx === idx) return;
                        const list = shot[kind];
                        const moved = list.splice(src.idx, 1)[0];
                        if (!moved) return;
                        list.splice(idx, 0, moved);
                        scheduleSync(); render();
                    });
                };
                shot.images.forEach((name, idx) => {
                    const chip = el("button", "lkgrp-chip lkgrp-mchip", "🖼 " + name.split("/").pop());
                    chip.title = t("Drag to reorder, click × to remove");
                    chipRemove(chip, shot.images, idx);
                    wireMediaDrag(chip, "images", idx);
                    mediaChips.appendChild(chip);
                });
                shot.videos.forEach((name, idx) => {
                    const chip = el("button", "lkgrp-chip lkgrp-mchip", "🎬 " + name.split("/").pop());
                    chip.title = t("Drag to reorder, click × to remove");
                    chipRemove(chip, shot.videos, idx);
                    wireMediaDrag(chip, "videos", idx);
                    mediaChips.appendChild(chip);
                });
                shot.audios.forEach((name, idx) => {
                    const chip = el("button", "lkgrp-chip lkgrp-mchip", "🔊 " + name.split("/").pop());
                    chip.title = t("Drag to reorder, click × to remove");
                    chipRemove(chip, shot.audios, idx);
                    wireMediaDrag(chip, "audios", idx);
                    mediaChips.appendChild(chip);
                });
                if (shot.first_frame) {
                    const chip = el("button", "lkgrp-chip", t("First frame") + " " + shot.first_frame.split("/").pop());
                    chip.style.color = "#ffb0b0";
                    chip.addEventListener("click", ev => {
                        ev.stopPropagation();
                        shot.first_frame = "";
                        scheduleSync(); render();
                    });
                    mediaChips.appendChild(chip);
                }
                if (shot.last_frame) {
                    const chip = el("button", "lkgrp-chip", t("Last frame") + " " + shot.last_frame.split("/").pop());
                    chip.addEventListener("click", ev => {
                        ev.stopPropagation();
                        shot.last_frame = "";
                        scheduleSync(); render();
                    });
                    chip.style.color = "#ffb0b0";
                    mediaChips.appendChild(chip);
                }
                if (mediaChips.childElementCount) body.appendChild(mediaChips);
                const pickers = [
                    [t("+ Picture"), "image/*", "images"],
                    [t("+ Video"), "video/*", "videos"],
                    [t("+ Audio"), "audio/*", "audios"],
                    [t("+ First frame"), "image/*", "first"],
                    [t("+ Last frame"), "image/*", "last"],
                ];
                const pickerRow = el("div", "lkgrp-chips");
                for (const [label, accept, target] of pickers) {
                    const btn = el("button", "lkgrp-chip", label);
                    btn.addEventListener("click", () => {
                        lkmtxPickFile(accept, async (file) => {
                            try {
                                const name = await uploadFile(file);
                                if (target === "first") shot.first_frame = name;
                                else if (target === "last") shot.last_frame = name;
                                else shot[target].push(name);
                                scheduleSync(); render();
                            } catch (error) {
                                console.warn("[MiniMax H3 Integration] Upload failed:", error);
                            }
                        });
                    });
                    pickerRow.appendChild(btn);
                }
                mediaBox.appendChild(pickerRow);
                body.appendChild(mediaBox);
                body.appendChild(el("div", "lkgrp-hint", main
                    ? t("Refs: follow the upstream chain context (default). Click a card then press Ctrl+V on empty space to paste a screenshot into refs (pasting inside the prompt box = text). Standalone refs take priority over inheritance.")
                    : t("Refs: inherit from the main shot (same as main). Click a card then press Ctrl+V on empty space to paste a screenshot into refs (pasting inside the prompt box = text). Standalone refs take priority over inheritance.")));
            }
            card.appendChild(body);
        }
        return card;
    };

    const render = () => {
        if (!rootEl) return;
        rootEl.replaceChildren();
        // 全局序号：上游参与镜数 + 本组内前序参与镜数；未参与卡不占号。
        // 本组未挂 Composer 主链（激活外）→ globalActive=false → 组内号。
        const globalActive = lkgrpNumbering.activeNodes.has(node.id);
        // 非激活链也有回填的上游计数（编号引擎第二遍）——上游接分镜时编号跟进
        const upstreamShots = lkgrpNumbering.baseByNode.get(node.id) ?? 0;
        let run = upstreamShots;
        const numbers = shots.map((shot, i) => {
            const content = String(shot.prompt || "").trim() || (shot.images || []).length ||
                (shot.videos || []).length || (shot.audios || []).length ||
                shot.first_frame || shot.last_frame;
            const part = i === 0 ? !!content : (shot.enabled || !!content);
            if (part) { run += 1; return run; }
            return null;
        });
        shots.forEach((shot, index) => rootEl.appendChild(renderCard(
            shot, index,
            // 空行 numbers=null → 显式「不参与」，回落 index+1 会与后续真实
            // 镜重号且对不上队列日志（与矩阵分镜台同规）。
            globalActive ? (numbers[index] ?? null) : (numbers[index] ?? index + 1 + upstreamShots),
            globalActive,
        )));
        const nextDisabled = shots.findIndex((shot, i) => i > 0 && !shot.enabled);
        if (nextDisabled > 0) {
            const add = el("button", "lkgrp-add", t("+ Add shot"));
            add.addEventListener("click", () => {
                const shot = shots[nextDisabled];
                shot.enabled = true;
                shot.expanded = true;
                syncGroupJson();
                render();
            });
            rootEl.appendChild(add);
        } else {
            rootEl.appendChild(el("div", "lkgrp-hint", t("3-shot limit reached (a shot group holds at most 3 shots per project bundle; for more, drop another shot group and butt the ranges together).")));
        }
        measure();
    };

    const PANEL_WIDGET_NAME = "Shot group panel";
    const ensureWidget = () => {
        // widget-store 重建会产生同名副本/拆下根节点：按名复用 + 清理副本。
        const byName = (node.widgets || []).filter(w => w.name === PANEL_WIDGET_NAME);
        for (let i = byName.length - 1; i >= 1; i--) {
            const idx = node.widgets.indexOf(byName[i]);
            if (idx >= 0) node.widgets.splice(idx, 1);
        }
        const existing = byName.find(w => w._lkgrpRoot);
        // 重建壳（同名但无 _lkgrpRoot）一律移除，避免每次 store 同步累积副本
        for (const shell of byName) {
            if (shell !== existing) {
                const idx = node.widgets.indexOf(shell);
                if (idx >= 0) node.widgets.splice(idx, 1);
            }
        }
        if (existing && existing._lkgrpRoot) {
            panelWidget = existing;
            rootEl = existing._lkgrpRoot;
            if (!rootEl.isConnected) {
                const container = existing.inputEl?.parentElement
                    || existing.domElement?.parentElement
                    || existing.element?.parentElement;
                if (container) container.appendChild(rootEl);
            }
            return;
        }
        rootEl = document.createElement("div");
        rootEl.className = "lkgrp-root";
        // 显式像素宽度：DOM-widget 容器在恢复期会瞬时报窄/归零（旧操作台同款
        // 坑），显式 px 宽度保证面板不被压塌。
        rootEl.style.width = "448px";
        rootEl.style.minWidth = "448px";
        panelWidget = node.addDOMWidget(PANEL_WIDGET_NAME, "lkgrp_panel", rootEl,
            { serialize: false, hideOnZoom: false });
        // 操作台结构：容器高度交给管理器（getHeight 100%），节点高度
        // 由面板自行 setSize 管理；computeSize 只固定宽度。
        panelWidget.options = panelWidget.options || {};
        panelWidget.options.serialize = false;
        // 实例级 serialize 同步关（workflow 持久化查实例属性，漏设会污染
        // widgets_values）——矩阵面板审查发现，顺手同规。
        panelWidget.serialize = false;
        panelWidget.options.getMinHeight = () => 150;
        panelWidget.options.getHeight = () => "100%";
        panelWidget.options.minNodeSize = [GROUP_PANEL_WIDTH, 0];
        panelWidget._ghh3Group = true;
        panelWidget._lkgrpRoot = rootEl;

        render();
    };
    ensureWidget();

    // 队列时刻强制 flush（防抖窗口内的编辑必须落进本次 payload）；widget-store
    // 重建后由 watchdog 幂等重挂。保存路径的 freshness 由 onSerialize 的
    // properties 镜像兜底（serializeValue 只被队列路径调用）。
    const installGroupFlushHook = () => {
        const w = (node.widgets || []).find(w2 => w2.name === "group_json");
        if (!w || w._lkgrpFlushHook) return;
        w._lkgrpFlushHook = true;
        w.serializeValue = () => { if (!restoring) syncGroupJson(); return w.value; };
    };
    installGroupFlushHook();

    const refreshLibraries = async () => {
        loras = await fetchGroupLoras();
        render();
    };

    const tryRestore = (attempt = 0) => {
        if (restoreEpoch !== epochAtRestoreStart) return; // 更新的恢复已接管
        if (parseGroupState(true)) {
            // 归一化结果回写 properties 镜像：手改外来状态会让编号引擎读
            // properties 与面板活数组分叉——立即收敛（矩阵面板同规）。
            node.properties = node.properties || {};
            node.properties[stateKey] = snapshot();
        }
        render();
        if (attempt >= 3) {
            restoring = false;
            refreshLibraries();
            return;
        }
        setTimeout(() => {
            if (!restoring || restoreEpoch !== epochAtRestoreStart) return;
            tryRestore(attempt + 1);
        }, 300);
    };

    const baseComputeSize = node.computeSize.bind(node);
    node.computeSize = function(out) {
        const measured = baseComputeSize(out);
        measured[0] = GROUP_PANEL_WIDTH;
        return measured;
    };
    parseGroupState(false);
    render();
    // 生成瞬间同步定宽（前端会先写一个 270 宽的默认尺寸，绕过 setSize；
    // 高度随卡片展开由 fit 持续修正）。
    node.size = [GROUP_PANEL_WIDTH, estimateHeight() + 8];
    refreshLibraries();

    const watchdog = setInterval(() => {
        if (restoring) return;
        // 判活必须验根节点在位（widget-store 重建会留下同名无根壳/拆下
        // rootEl，按名 some() 恒真 → 永不自愈）——与矩阵面板同规。
        const widgetAlive = (node.widgets || []).some(w => w.name === "Shot group panel"
            && w._lkgrpRoot && w._lkgrpRoot.isConnected);
        if (!widgetAlive) ensureWidget();
        // 重建后的 group_json 是新对象：幂等重挂 flush 钩子（自愈 tick 也不跳过，
        // 与矩阵面板同构）
        installGroupFlushHook();
        // 宽度再断言：前端恢复/同步可能把节点宽度重置回窄值，这里自愈
        if (node.size && node.size[0] < GROUP_PANEL_WIDTH) {
            node.setSize?.([GROUP_PANEL_WIDTH, Math.max(node.size[1], estimateHeight() + 8)]);
        }
        // 编号引擎刷新（Composer 侧正向遍历）→ 本组激活态或基准号漂移
        // → 刷新徽章（连线/断线/分支/上游增删镜都在此通道生效）
        lkgrpRefreshNumbering();
        const upstreamShots = countShotsBefore();
        if (upstreamShots !== lastUpstreamShots) {
            lastUpstreamShots = upstreamShots;
            render();
        }
    }, 2500);

    return {
        onAdded() {
            // 入图后补一次布局（创建阶段 graph 为 null 时 fit 被跳过）。
            setTimeout(() => { ensureWidget(); fit(); }, 0);
        },
        onConfigure() {
            restoring = true;
            restoreEpoch += 1;
            epochAtRestoreStart = restoreEpoch;
            setTimeout(() => tryRestore(), 0);
        },
        onGraphConfigured() {
            restoring = true;
            restoreEpoch += 1;
            epochAtRestoreStart = restoreEpoch;
            setTimeout(() => tryRestore(), 0);
        },
        onRemoved() {
            clearInterval(watchdog);
            if (syncTimer) clearTimeout(syncTimer);
            document.removeEventListener("paste", handlePasteImage, true);
        },
        onSerialize(serializedNode) {
            syncGroupJson();
            if (restoring) return; // 恢复窗口保存：不把半初始化状态写进文件
            serializedNode.properties = serializedNode.properties || {};
            serializedNode.properties[stateKey] = snapshot();
        },
    };
}


// ── 矩阵分镜台面板 v1（LKH3ShotMatrix）────────────────────────────────────
// 整片分镜一块面板：网格 tile（contact sheet）+ DOM 弹窗编辑器 + 静音软删。
// 状态双镜像（properties + matrix_json），分镜组面板同款基建。
// 缓存铁律：tile 顺序 = 数组顺序 = 时间轴槽位——静音镜绝不重排；真删才动
// 位置（其后镜号前移 → media_hashes 按位查表错位 → 其后带媒体的镜全部重采）。

const MATRIX_STATE_KEY = "gh_h3_matrix_state";
const MATRIX_PANEL_WIDTH = 460;
const MATRIX_TILE_COLS = 4;   // 初始列数（460 宽节点）
const MATRIX_TILE_W = 104;    // 卡固定像素宽（节点宽高按「列×卡」整数吸附）
const MATRIX_TILE_H = 114; // thumb 50 + 镜号行 17 + 两行段落预览 28 + 信息行 14 + 余量
const MATRIX_MAX_LORAS = 4;
const MATRIX_DELETE_WARN = "Deleting changes the film identity (shot count changes -> new cache bundle), the whole film resamples. To keep the cache, mute instead.";
const matrixDeleteConfirm = (label) => `${t(MATRIX_DELETE_WARN)}\n\n${t("Delete")} ${label}?`;
const MATRIX_MUTE_HINT = "Muted: queued as a 1-second empty shot (original content kept, restored on unmute). With anchor continuation other shots' caches are unaffected; with chained continuation later shots cascade-resample. If the muted shot was sampled before, its empty-shot tail is pinned as an anchor — to get a real continuation after unmuting, delete the matching segN_anchor.safetensors in the project bundle.";

// 首帧缩略图 URL（按文件名缓存；URL 构造复用共享的 fileUrl——含 (none)
// 哨兵与空段过滤，避免自造解析漏掉双斜杠等防御）。
const lkmtxThumbCache = new Map();
function lkmtxThumbUrl(name) {
    if (!name) return "";
    if (lkmtxThumbCache.has(name)) return lkmtxThumbCache.get(name);
    const url = fileUrl(name);
    lkmtxThumbCache.set(name, url);
    return url;
}

let lkmtxStyleInstalled = false;
// 弹窗单例注册：任意面板开新弹窗前先关掉其它面板的旧弹窗（多矩阵节点
// 同屏时防 id/Esc 连坐——一次 Esc 只关当前唯一弹窗）。
let lkmtxActiveEditorClose = null;

// ── 弹窗滚轮分层（2026-11-22 无障碍定案）───────────────────────────────────
// 弹窗（fixed 覆盖层，挂在 body 下、不在画布容器内）今天完全吃掉滚轮：画布
// 缩放在弹窗打开期间失效。分层规则让滚轮各归各位——
//   ctrl+滚轮 / 横向主导（触控板横扫）→ 画布缩放；
//   编辑框纵向滚 → 原生滚动（内容有溢出，到边也不缩放）；内容装满无溢出 → 缩放；
//   可滚动容器（面板 overflow:auto）纵向滚 → 原生滚动，到边 → 链入缩放；
//   其余（暗背景/按钮/标题条）→ 画布缩放。
// 分层语义 = 前端 bindMultilineTextareaWidget 的官方同款（肌肉记忆一致），
// 一处有意分歧：官方的 TrackpadGestures 小增量分支未复刻（触控板微滚在编辑
// 框上仍走原生滚动，行为更好）——缩放最终都汇入 processMouseWheel，手势
// 设置照常生效；缩放走 app.canvas.processMouseWheel(e) 官方通路——其内部
// adjustMouseEvent 从 e.clientX/Y 现算画布坐标，光标处缩放，不依赖画布被
// 弹窗挡住后的陈旧鼠标踪迹。
const lkmtxOverlayWheelLayer = (overlay) => {
    overlay.addEventListener("wheel", (ev) => {
        const canvas = app.canvas;
        if (!canvas?.processMouseWheel || !canvas.graph) return;
        const zoom = () => { ev.preventDefault(); canvas.processMouseWheel(ev); };
        if (ev.ctrlKey) { zoom(); return; }
        if (Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) { zoom(); return; }
        let n = ev.target;
        while (n && n !== overlay) {
            if (n.nodeType === 1) {
                const editable = n.matches?.("textarea, input, select, [contenteditable='true']");
                const canScroll = n.scrollHeight > n.clientHeight;
                if (editable) {
                    if (canScroll) { ev.stopPropagation(); return; }
                    zoom(); return;
                }
                if (canScroll && /(auto|scroll)/.test(getComputedStyle(n).overflowY)) {
                    const atTop = n.scrollTop <= 0;
                    const atBottom = n.scrollTop + n.clientHeight >= n.scrollHeight - 1;
                    if (!((ev.deltaY < 0 && atTop) || (ev.deltaY > 0 && atBottom))) {
                        ev.stopPropagation(); return; // 容器可滚且未到边 = 原生滚动
                    }
                    break; // 容器到边 → 链入缩放
                }
            }
            n = n.parentElement;
        }
        zoom();
    }, { passive: false });
};
// 节点对象 → 面板受控 API（getShots/setShots/isRestoring）：文档导入分镜面板
// 对矩阵台的唯一写通道——复用面板自己的 normalizeRow + 双镜像收敛路径。
// 实体面板创建时覆盖注册，onRemoved 注销。**按节点对象身份键控（WeakMap）**：
// onNodeCreated 时节点尚未入图、node.id 还是 -1（graph.add 才分配真 id）——
// 实机冒烟抓到的实锤：id 键控下 set(-1) 与 get("2") 永远错开，面板 API 必然
// 失效退到 widget 直写（闭包/widget 分叉 → 下次面板编辑静默丢导入数据）。
const lkmtxPanelApi = new WeakMap();
function ensureMatrixPanelStyle() {
    if (lkmtxStyleInstalled || typeof document === "undefined") return;
    const style = document.createElement("style");
    style.textContent = `
      .lkmtx-root{display:flex;flex-direction:column;gap:6px;padding:2px 2px 6px;font:12px/1.4 Arial,sans-serif;color:#e1e9ef;box-sizing:border-box;width:100%}
      .lkmtx-head{display:flex;align-items:center;gap:8px;padding:5px 8px;border:1px solid #2e6f86;border-radius:8px;background:#1a2938}
      .lkmtx-title{font-size:12px;font-weight:bold;color:#7fe3ef;white-space:nowrap}
      .lkmtx-stats{font-size:10px;color:#7f93a4;white-space:nowrap}
      .lkmtx-add{border:1px dashed #35526a;border-radius:6px;background:transparent;color:#9fc6d4;padding:2px 8px;cursor:pointer;font-size:11px;white-space:nowrap}
      .lkmtx-spacer{flex:1}
      .lkmtx-add:hover{border-color:#18bdd3;color:#dff4f7}
      .lkmtx-grid{display:grid;grid-template-columns:repeat(var(--lkmtx-cols,4),1fr);gap:6px}
      .lkmtx-tile{position:relative;height:${MATRIX_TILE_H}px;border:1px solid #2e6f86;border-radius:7px;background:#16222d;cursor:pointer;box-shadow:0 0 0 1px rgba(24,189,211,.1)}
      .lkmtx-tile:hover{border-color:#18bdd3;z-index:40}
      .lkmtx-thumb{height:50px;background:linear-gradient(135deg,#1d2f3f,#142230);display:flex;align-items:center;justify-content:center;color:#3f586b;font-size:16px;position:relative}
      .lkmtx-thumb img{width:100%;height:100%;object-fit:cover;display:block}
      .lkmtx-mimg{position:absolute;left:0;top:0;width:100%;height:100%;border-radius:6px 6px 0 0;overflow:hidden;background:#1d2f3f}
      .lkmtx-mimg img{width:100%;height:100%;object-fit:cover;display:block}
      .lkmtx-mimg:not(.lkmtx-mtop){opacity:.8}
      .lkmtx-line1{display:flex;align-items:center;gap:5px;padding:2px 6px 0}
      .lkmtx-no{position:absolute;top:1px;left:2px;z-index:6;font-size:12px;font-weight:bold;color:#7fe3ef;background:rgba(10,20,28,.78);border-radius:4px;padding:1px 6px;line-height:14px;white-space:nowrap}
      .lkmtx-no.lkmtx-no-ghost{color:#8298a9}
      .lkmtx-tile.lkmtx-droptarget{border-color:#18bdd3;box-shadow:0 0 0 2px rgba(24,189,211,.35) inset}
      .lkmtx-durwrap{display:inline-flex;align-items:center;gap:1px;flex:0 0 auto;margin-left:auto}
      .lkmtx-durb{border:1px solid #3a5363;border-radius:4px;background:#12202c;color:#cfe0ea;font-size:8px;cursor:pointer;padding:0 2px;line-height:12px}
      .lkmtx-durb:hover{border-color:#18bdd3;color:#fff}
      .lkmtx-durb:disabled{opacity:.35;cursor:default}
      .lkmtx-dur{font-size:10px;color:#9fc6d4;border:1px solid #35526a;border-radius:4px;padding:0 4px;white-space:nowrap}
      .lkmtx-tprompt{padding:1px 6px 0;font-size:10px;color:#c6d4de;line-height:1.35;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;word-break:break-word;min-height:27px}
      .lkmtx-pwrap{position:relative}
      .lkmtx-bubble{display:none;position:absolute;top:calc(100% + 6px);left:0;width:280px;max-height:200px;overflow:auto;box-sizing:border-box;background:#0f1a24;border:1px solid #18bdd3;border-radius:6px;color:#e1e9ef;font-size:11px;line-height:1.5;padding:7px 9px;z-index:60;box-shadow:0 4px 14px rgba(0,0,0,.55);white-space:pre-wrap;word-break:break-word;cursor:text}
      .lkmtx-tile:hover .lkmtx-bubble{display:block}
      .lkmtx-bubble-x{left:auto;right:0}
      .lkmtx-bubble-up{top:auto;bottom:calc(100% + 6px)}
      .lkmtx-strip{display:flex;align-items:center;gap:5px;padding:1px 6px 0;min-height:16px}
      .lkmtx-pg{position:absolute;top:50%;transform:translateY(-50%);border:1px solid #3a5363;border-radius:4px;background:rgba(18,32,44,.85);color:#cfe0ea;font-size:9px;cursor:pointer;padding:0 3px;z-index:5;display:none;line-height:14px}
      .lkmtx-thumb:hover .lkmtx-pg{display:block}
      .lkmtx-pg-l{left:1px}
      .lkmtx-pg-r{right:1px}
      .lkmtx-stacktag{position:absolute;right:1px;bottom:1px;font-size:8px;color:#dff4f7;background:rgba(14,17,20,.7);border-radius:3px;padding:0 3px;z-index:4}
      .lkmtx-stripmeta{font-size:10px;color:#7f93a4;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
      .lkmtx-tile.lkmtx-muted{border-color:#5a5f66;box-shadow:none}
      .lkmtx-tile.lkmtx-muted .lkmtx-thumb img{filter:grayscale(1)}
      .lkmtx-tile.lkmtx-muted .lkmtx-thumb{opacity:.55}
      .lkmtx-tile.lkmtx-muted .lkmtx-no{color:#9aa4ad}
      .lkmtx-tile.lkmtx-muted .lkmtx-tprompt,.lkmtx-tile.lkmtx-muted .lkmtx-stripmeta{opacity:.55}
      .lkmtx-tile.lkmtx-edited{border-color:#d98e2b;box-shadow:0 0 0 1px rgba(217,142,43,.45)}
      .lkmtx-tile.lkmtx-edited .lkmtx-no{color:#ffd75e}
      .lkmtx-muted-badge{position:absolute;top:37px;left:2px;font-size:9px;color:#0e1114;background:#c9a227;border-radius:4px;padding:0 4px;font-weight:bold;pointer-events:none}
      .lkmtx-corner{position:absolute;top:3px;right:3px;display:none;gap:3px}
      .lkmtx-tile:hover .lkmtx-corner{display:flex}
      .lkmtx-corner button{border:1px solid #3a5363;border-radius:4px;background:#12202c;color:#cfe0ea;font-size:10px;cursor:pointer;padding:1px 5px}
      .lkmtx-corner button:hover{border-color:#18bdd3;color:#fff}
      .lkmtx-corner .lkmtx-del:hover{border-color:#ff8f8f;color:#ff8f8f}
      .lkmtx-empty-note{font-size:10px;color:#e1e9ef;line-height:1.3;padding:0 2px}
      .lkmtx-edt{position:fixed;inset:0;z-index:100000;background:rgba(0,0,0,.55);display:flex;align-items:center;justify-content:center}
      .lkmtx-edt-panel{background:#1a2938;color:#e1e9ef;border:1px solid #2e6f86;border-radius:10px;padding:12px 14px;width:680px;max-width:92vw;max-height:84vh;overflow:auto;box-shadow:0 0 0 1px rgba(24,189,211,.15);font:12px/1.4 Arial,sans-serif}
      .lkmtx-edt-head{display:flex;align-items:center;gap:8px;margin-bottom:8px}
      .lkmtx-edt-title{font-size:14px;font-weight:bold;color:#7fe3ef;white-space:nowrap}
      .lkmtx-edt .lkmtx-muted-badge{position:static}
      .lkmtx-nav{border:1px solid #3a5363;border-radius:5px;background:#1d2b36;color:#cfe0ea;cursor:pointer;font-size:12px;padding:2px 9px}
      .lkmtx-nav:hover{border-color:#18bdd3;color:#fff}
      .lkmtx-nav:disabled{opacity:.35;cursor:default}
      .lkmtx-pos{font-size:10px;color:#7f93a4;white-space:nowrap}
      .lkmtx-ctx{border:1px dashed #35526a;border-radius:6px;background:#142230;color:#7f93a4;font-size:10px;padding:5px 8px;margin:4px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
      .lkmtx-ctx b{color:#9fc6d4;font-weight:normal}
      .lkmtx-edt-body{display:flex;flex-direction:column;gap:6px}
      .lkmtx-row{display:flex;align-items:center;gap:5px}
      .lkmtx-label{font-size:10px;color:#7f93a4;white-space:nowrap}
      .lkmtx-number{display:flex;align-items:center;border:1px solid #354b5d;border-radius:4px;overflow:hidden;background:#12202c;height:24px}
      .lkmtx-number button{border:0;background:#1d2b36;color:#cfe0ea;width:20px;height:100%;cursor:pointer;font-size:10px;padding:0}
      .lkmtx-number button:hover{background:#294955;color:#fff}
      .lkmtx-number input{width:44px;height:100%;border:0;background:#12202c;color:#dbe8f1;font:11px Arial,sans-serif;text-align:center;padding:0 2px;outline:none}
      .lkmtx-select{background:#12202c;color:#dbe8f1;border:1px solid #354b5d;border-radius:4px;font:11px Arial,sans-serif;padding:2px 4px;height:24px;-webkit-appearance:none;appearance:none;background-image:linear-gradient(45deg,transparent 50%,#7f93a4 50%),linear-gradient(135deg,#7f93a4 50%,transparent 50%);background-position:calc(100% - 12px) 10px,calc(100% - 7px) 10px;background-size:5px 5px;background-repeat:no-repeat;padding-right:18px}
      .lkmtx-prompt{width:100%;min-height:110px;resize:vertical;overflow:auto;overflow-x:hidden;box-sizing:border-box;border:1px solid #2c4356;border-radius:6px;background:#1d2731;color:#e1e9ef;padding:7px;font:12px/1.4 Arial,sans-serif;outline:none;scrollbar-width:thin;scrollbar-color:#1f3540 transparent;white-space:pre-wrap;word-break:break-word;overflow-wrap:anywhere}
      .lkmtx-prompt::placeholder{color:#52616d}
      .lkmtx-prompt:focus{border-color:#18bdd3}
      .lkmtx-prompt[readonly]{color:#8a9aa8;background:#16222d}
      .lkmtx-chip{border:1px dashed #35526a;border-radius:5px;background:#16242f;color:#9fc6d4;padding:2px 8px;cursor:pointer;font-size:10px}
      .lkmtx-chip:hover{border-color:#18bdd3;color:#dff4f7}
      .lkmtx-chips{display:flex;gap:5px;flex-wrap:wrap}
      .lkmtx-foot{display:flex;align-items:center;gap:8px;margin-top:10px}
      .lkmtx-restore{border:1px solid #c9a227;border-radius:6px;background:#2c2a16;color:#ffd75e;font-size:12px;font-weight:bold;padding:5px 14px;cursor:pointer}
      .lkmtx-restore:hover{background:#3d3a1e}
      .lkmtx-done{border:1px solid #18bdd3;border-radius:6px;background:#12282f;color:#7fe3ef;font-size:12px;padding:5px 14px;cursor:pointer;margin-left:auto}
      .lkmtx-done:hover{background:#17323c}
      .lkmtx-hint{font-size:10px;color:#52616d;line-height:1.3}
      .lkmtx-banner{border:1px solid #c9a227;border-radius:6px;background:#2c2a16;color:#ffd75e;font-size:11px;padding:6px 9px}
    `;
    document.head.appendChild(style);
    lkmtxStyleInstalled = true;
}

// 「跟随就近」上游声明解析：沿 group_in 连线递归读上游面板状态。返回
// {images:[文件名]} / {images:[]}（声明成立但文件名不可见——散点链接张量，
// 兼作屏障止住更早声明）/ null（上游无任何声明）。组/矩阵行按「就近」取
// 行级声明（与组主镜优先语义的分歧仅在组内首行空参考且次行声明的罕见
// 场景，预览用途可接受；权威解析始终在后端）。
// 媒体预览浮层（单例）：视频/音频/图片按 kind 渲染对应播放器。上传后
// 点 chip 即可确认内容是否正确；Esc/点外/关闭按钮三者皆可退出，退出即停播。
let lkmtxPreviewEl = null;
let lkmtxPreviewEsc = null;
function lkmtxClosePreview() {
    if (lkmtxPreviewEsc) {
        document.removeEventListener("keydown", lkmtxPreviewEsc, true);
        lkmtxPreviewEsc = null;
    }
    if (lkmtxPreviewEl) { lkmtxPreviewEl.remove(); lkmtxPreviewEl = null; }
}
function lkmtxOpenPreview(name, kind) {
    lkmtxClosePreview();
    lkmtxPreviewEl = document.createElement("div");
    lkmtxPreviewEl.className = "lkmtx-pv";
    lkmtxOverlayWheelLayer(lkmtxPreviewEl); // 预览浮层同享滚轮分层（R1-JS F-5：否则浮层上滚轮全死）
    const box = document.createElement("div");
    box.className = "lkmtx-pvbox";
    const head = document.createElement("div");
    head.className = "lkmtx-pvhead";
    head.textContent = `${kind === "video" ? "🎬 " + t("Video") : kind === "audio" ? "🔊 " + t("Audio") : "🖼 " + t("Picture")} · ${name.split("/").pop()}`;
    head.title = name;
    const closeB = document.createElement("button");
    closeB.className = "lkdoc-btn";
    closeB.textContent = "✕";
    closeB.addEventListener("click", lkmtxClosePreview);
    head.appendChild(closeB);
    box.appendChild(head);
    const url = fileUrl(name);
    let media = null;
    if (kind === "video") {
        media = document.createElement("video");
        media.controls = true; media.autoplay = true; media.src = url;
    } else if (kind === "audio") {
        media = document.createElement("audio");
        media.controls = true; media.autoplay = true; media.src = url;
    } else {
        media = document.createElement("img");
        media.src = url;
        media.alt = name;
    }
    media.addEventListener("error", () => { media.replaceWith(Object.assign(document.createElement("div"), { className: "lkdoc-note", textContent: t("Preview failed to load: ") + name })); });
    box.appendChild(media);
    lkmtxPreviewEl.appendChild(box);
    lkmtxPreviewEl.addEventListener("pointerdown", ev => {
        if (ev.target === lkmtxPreviewEl) lkmtxClosePreview();
    });
    lkmtxPreviewEsc = ev => {
        if (ev.key === "Escape") { ev.stopPropagation(); lkmtxClosePreview(); }
    };
    document.addEventListener("keydown", lkmtxPreviewEsc, true);
    document.body.appendChild(lkmtxPreviewEl);
}

// 连线源节点的文件名提取：上传类加载节点（LoadImage/LoadImageOutput/VHS
// 路径加载器/Upload 音视频）的「像文件名的字符串 widget」即输入目录名——
// 判据 = 非空字符串且含 "."（模式 combo 如 "fixed" 无点天然排除）；文本类
// widget（prompt/JSON 状态串）按名排除，防提示词句点/JSON 内容假阳性。
// 提不出名字的张量源（VAEDecode 等）返回 null——上游保持 unnamed 屏障。
function lkmtxSourceFileName(node) {
    const deny = new Set(["prompt", "shot_json", "group_json", "matrix_json",
        "segments_json", "import_state", "text"]);
    for (const w of (node.widgets || [])) {
        if (deny.has(w.name)) continue;
        const v = w.value;
        if (typeof v === "string" && v.length > 0 && v.includes(".")) return v;
    }
    return null;
}

function lkmtxUpstreamDeclared(node, depth, visited) {
    depth = depth || 0;
    visited = visited || new Set();
    if (depth > 32 || visited.has(node.id)) return null;
    visited.add(node.id);
    const linkId = (node.inputs || []).find(i => i.name === "group_in")?.link;
    if (linkId == null) return null;
    const links = app.graph.links;
    const link = typeof links.get === "function" ? links.get(linkId) : links[linkId];
    const up = link ? app.graph.getNodeById(link.origin_id) : null;
    if (!up) return null;
    const upstreamOfUp = lkmtxUpstreamDeclared(up, depth + 1, visited);
    let ownDecl = null;
    if (up.type === "LKH3ShotGroup") {
        const rows = up.properties?.["gh_h3_group_state"]?.shots || [];
        for (let j = rows.length - 1; j >= 0; j--) {
            if ((rows[j].images || []).length || (rows[j].videos || []).length || (rows[j].audios || []).length) {
                ownDecl = { images: (rows[j].images || []).slice(),
                            videos: (rows[j].videos || []).slice(),
                            audios: (rows[j].audios || []).slice() };
                break;
            }
        }
    } else if (up.type === "LKH3ShotMatrix") {
        const rows = up.properties?.["gh_h3_matrix_state"]?.shots || [];
        for (let j = rows.length - 1; j >= 0; j--) {
            if ((rows[j].images || []).length || (rows[j].videos || []).length || (rows[j].audios || []).length) {
                ownDecl = { images: (rows[j].images || []).slice(),
                            videos: (rows[j].videos || []).slice(),
                            audios: (rows[j].audios || []).slice() };
                break;
            }
        }
    } else if (up.type === "LKH3Shot") {
        // 散点参考是连线张量：后端继承照常生效（链上 dict 携带张量，矩阵
        // main/prev 两模式都会拿到）。显示/接管需要文件名——沿 ref_* 连线
        // 向上追源节点：LoadImage 类上传节点的 widget 值就是输入目录文件名
        // （与矩阵按名加载同命名空间，预览可见且可接管/⇄）；提不出名字的
        // 张量源（VAEDecode 等）保持 unnamed 屏障（继承生效但不可接管）。
        // 同名去重（Set，按类型各自去重）：同一文件接多个 ref 座 / 前端
        // socket 重复条目时显示只出一次——队列张量仍按全部接线继承（后端
        // 语义不变），显示口径 = 「有哪些参考」而非「占了几路」。
        const seen = { image: new Set(), video: new Set(), audio: new Set() };
        const images = [], videos = [], audios = [];
        let anyUnnamed = false;
        let wired = false;
        for (const inp of (up.inputs || [])) {
            const iname = inp.name || "";
            if (!iname.startsWith("ref_")) continue;
            if (inp.link == null) continue;
            wired = true;
            const lk = typeof links.get === "function" ? links.get(inp.link) : links[inp.link];
            const srcNode = lk ? app.graph.getNodeById(lk.origin_id) : null;
            const fileName = srcNode ? lkmtxSourceFileName(srcNode) : null;
            if (!fileName) { anyUnnamed = true; continue; }
            if (iname.startsWith("ref_image_")) {
                if (!seen.image.has(fileName)) { seen.image.add(fileName); images.push(fileName); }
            } else if (iname.startsWith("ref_video_")) {
                if (!seen.video.has(fileName)) { seen.video.add(fileName); videos.push(fileName); }
            } else if (iname.startsWith("ref_audio_")) {
                if (!seen.audio.has(fileName)) { seen.audio.add(fileName); audios.push(fileName); }
            }
        }
        if (images.length || videos.length || audios.length) {
            ownDecl = { images, videos, audios, unnamed: anyUnnamed };
        } else if (wired) {
            ownDecl = { images: [], videos: [], audios: [], unnamed: true };
        }
    }
    return ownDecl || upstreamOfUp;
}

function createMatrixPanel(node) {
    ensureMatrixPanelStyle();
    // widget-store 同步会按 schema 重建 node.widgets——顶格缓存 widget 引用会
    // 孤儿化（后续编辑全写进死对象），一律按名现取；序列化钩子由 watchdog
    // 周期重挂（幂等标记 _lkmtxFlushHook）。
    const findJsonWidget = () => (node.widgets || []).find(w => w.name === "matrix_json");
    const installFlushHook = () => {
        const w = findJsonWidget();
        if (!w || w._lkmtxFlushHook) return;
        w._lkmtxFlushHook = true;
        // 队列时刻强制 flush：250ms 防抖窗口内的编辑必须落进本次 payload。
        // （保存路径不调用 serializeValue——freshness 由 onSerialize 写的
        // properties 镜像 + 恢复期 properties 优先兜底，链路已闭环。）
        w.serializeValue = () => { if (!restoring) syncMatrixJson(); return w.value; };
    };
    const defaultShot = () => ({
        duration: 5, prompt: "", audio_mode: "", loras: [],
        images: [], videos: [], audios: [], first_frame: "", last_frame: "",
        muted: false, refs_mode: "main", // 跟随主镜（2026-12-07：main/prev/own 三态）
    });
    let shots = [defaultShot()];
    let upstreamDeclared = null;   // 上游链最近声明（render 时递归解析）
    // 容器自适应列数：列数由节点实际宽度推导（初始 460 = 4 列；拖宽到
    // 660 = 6 列；拖窄回落 3/2）。行数、高度、浮窗翻转全部跟随 curCols。
    let curCols = MATRIX_TILE_COLS;
    // chrome 实测（残差法）：节点尺寸 − DOM 实际占位 = 标题/插槽/边距开销。
    // 不拍常数——前端版本差异自动校准；首帧前的常量只是兜底初值。
    let chromeW = 20;
    let chromeH = 46;
    const computeCols = (nodeWidth) => {
        const avail = Math.max(200, nodeWidth - chromeW - 4); // root padding 4
        return Math.max(2, Math.min(8, Math.floor((avail + 6) / (MATRIX_TILE_W + 6))));
    };
    const applyCols = (cols) => {
        curCols = cols;
        rootEl?.style.setProperty("--lkmtx-cols", String(cols));
    };
    // 本轮基线：每行 JSON 串数组。renderTile 逐位对比 → 不一致 = 本轮被改过
    // （含拖拽换序/新增行）；工作流成功跑完一轮（execution_success）即重置。
    let roundBaseline = null;
    const setRoundBaseline = () => { roundBaseline = shots.map(s => JSON.stringify(s)); };
    let restoring = false;
    let restoreEpoch = 0;
    let epochAtRestoreStart = 0;
    let syncTimer = null;
    let loras = [];
    let rootEl = null;
    let panelWidget = null;
    let editorEl = null; // 弹窗 overlay（打开中才有）；restore 时强制关闭

    // snapshot 在 payload 边界统一注入旧字段 shadow（见函数内注释）；
    // 活数组行对象只存 refs_mode 单一事实源。
    const snapshot = () => JSON.parse(JSON.stringify({
        shots: shots.map(row => ({
            ...row,
            // 旧字段 shadow（向后兼容通道）：refs_mode 是唯一事实源，payload
            // 边界统一派生 inherit_refs——陈旧 JS/旧 py 读到时按最近似旧语义
            // 行为（main/prev→跟随，own→独立）。活数组内不存该字段，双源零漂移。
            inherit_refs: (row.refs_mode || "main") !== "own" ? true : undefined,
        })),
    }));

    // clamp/normalizeRow 提升到面板闭包层（原在 parseMatrixState 内）：文档导入
    // 面板的受控写入口 setShots 复用同一收敛路径——面板外写入与面板内编辑
    // 走同一条 normalizeRow + 双镜像，语义零分叉。
    const clamp = (value, low, high, fallback) => {
        const numeric = Math.round(Number(value));
        return Number.isFinite(numeric) ? Math.max(low, Math.min(high, numeric)) : fallback;
    };
    // normalizeRow：逐字段类型收敛 + 钳制（分镜组同款），手改 matrix_json
    // 也不会让面板出现坏值。矩阵行无 enabled/expand/继承——muted 是唯一
    // 行级开关。
    const normalizeRow = (raw) => {
        const row = raw && typeof raw === "object" ? raw : {};
        const audio = typeof row.audio_mode === "string" ? row.audio_mode.trim().toLowerCase() : "";
        const durRaw = Math.round(Number(row.duration));
        if (Number.isFinite(durRaw) && (durRaw < 1 || durRaw > 15)) {
            // 旧画布 16-30s 镜载入即钳 15（R1 深审：静默变更用户已存数据——
            // 至少留痕；钳后值回写，此后不再告警）
            console.warn(`[MiniMax H3 Integration] Duration ${durRaw}s out of new range 1-15s, clamped (this shot's spec changes -> one resample generation)`);
        }
        return {
            duration: clamp(row.duration, 1, 15, 5),
            prompt: String(row.prompt || ""),
            audio_mode: ["lock_source", "reference_only", "native"].includes(audio) ? audio : "",
            loras: (Array.isArray(row.loras) ? row.loras : [])
                .map(item => typeof item === "string"
                    ? { name: item, strength_model: 1 }
                    : { name: String(item?.name || ""),
                        strength_model: Math.max(-10, Math.min(10, (() => {
                            const s = Number(item?.strength_model);
                            return Number.isFinite(s) ? s : 1;
                        })())) })
                .filter(item => item.name).slice(0, MATRIX_MAX_LORAS),
            images: (Array.isArray(row.images) ? row.images : [])
                .map(item => String(item || "").trim()).filter(Boolean),
            videos: (Array.isArray(row.videos) ? row.videos : [])
                .map(item => String(item || "").trim()).filter(Boolean),
            audios: (Array.isArray(row.audios) ? row.audios : [])
                .map(item => String(item || "").trim()).filter(Boolean),
            first_frame: String(row.first_frame || "").trim(),
            last_frame: String(row.last_frame || "").trim(),
            muted: !!row.muted,
            // 参考模式（2026-12-07）：main=跟随主镜（台上首个带参考行）/
            // prev=跟随上一镜（向前最近带参考行）/own=独立。迁移（py golden
            // 同款映射，双保险纵深）：refs_mode 缺席/非法时按旧 inherit_refs
            // 映射——true→prev（旧「跟随就近」逐位等价）、缺席/false→own。
            // 升级零重采；inherit_refs 旧字段不再入活数组（snapshot 在
            // payload 边界统一派生 shadow，见上）。
            refs_mode: ["main", "prev", "own"].includes(row.refs_mode)
                ? row.refs_mode
                : (row.inherit_refs === true ? "prev" : "own"),
        };
    };
    const parseMatrixState = (strict) => {
        let raw = node.properties?.[MATRIX_STATE_KEY];
        const jsonWidget = findJsonWidget();
        if ((!raw || !strict) && jsonWidget?.value) {
            try { raw = JSON.parse(jsonWidget.value); } catch { raw = null; }
        }
        let parsed = null;
        try { parsed = typeof raw === "string" ? JSON.parse(raw) : raw; } catch { parsed = null; }
        const rows = parsed?.shots;
        if (!Array.isArray(rows)) {
            if (!strict) shots = [defaultShot()];
            return false;
        }
        shots = rows.map(normalizeRow);
        if (!shots.length) shots = [defaultShot()];
        return true;
    };

    const syncMatrixJson = () => {
        if (restoring) return;
        const payload = JSON.stringify(snapshot());
        const w = findJsonWidget();
        if (w) w.value = payload;
        node.properties = node.properties || {};
        node.properties[MATRIX_STATE_KEY] = JSON.parse(payload);
    };
    // 文档导入面板的受控读写口：getShots = 活数组深拷贝（比 widget 值新鲜——
    // 250ms 防抖窗口内的编辑也在内）；setShots = normalizeRow 收敛 + 双镜像 +
    // 重渲染，等价面板自己的写路径。矩阵台语义零改动，只是把既有收敛路径
    // 导出给外部导入器（onRemoved 注销）。
    lkmtxPanelApi.set(node, {
        getShots: () => snapshot().shots,
        setShots: (rows) => {
            if (restoring) return false;
            shots = (Array.isArray(rows) ? rows : []).map(normalizeRow);
            if (!shots.length) shots = [defaultShot()];
            syncMatrixJson();
            render();
            fit(); // 行数变化 → 节点高度必须重算（漏 fit = 面板溢出节点）
            return true;
        },
        isRestoring: () => restoring,
    });
    const scheduleSync = () => {
        if (restoring) return;
        if (syncTimer) clearTimeout(syncTimer);
        // 防抖窗口内顺带 render：tile 提示词预览等跟随更新（编辑路径不再
        // 逐键全网格重建——大图卡顿面），即时反馈类调用仍可自己先 render。
        syncTimer = setTimeout(() => { syncMatrixJson(); render(); }, 250);
    };

    const el = (tag, cls, text) => {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text !== undefined) e.textContent = text;
        return e;
    };

    // 参与口径 = 后端 execute 逐字对应：有内容即参与（静音镜以 stub 占位），
    // 空行透明——静音与否不改变参与判定。
    const rowHasContent = (shot) => Boolean(
        String(shot.prompt || "").trim() || (shot.images || []).length ||
        (shot.videos || []).length || (shot.audios || []).length ||
        shot.first_frame || shot.last_frame,
    );

    // 参考模式派生口径（与后端 refs_mode 解析逐字对应）：own 参考优先于
    // 一切模式（auto-独立），refs_mode 是「无自有参考时的兜底偏好」。
    const shotOwnRefs = (s) => Boolean((s.images || []).length
        || (s.videos || []).length || (s.audios || []).length);
    const shotMode = (s) => (s.refs_mode === "prev" || s.refs_mode === "own") ? s.refs_mode : "main";
    // 显示口径：有自有参考 → 独立（上传即翻）；own 偏好行无参考 → 也是独立。
    const shotStandalone = (s) => shotOwnRefs(s) || shotMode(s) === "own";
    // 继承能力 = 无自有参考且偏好跟随（空行 + main/prev 才会拿到继承集）。
    const shotFollowCapable = (s) => !shotOwnRefs(s) && shotMode(s) !== "own";

    // 参考源解析（tile 预览与编辑弹窗共用，与后端 main/prev 两分支逐字对应）：
    // main = 台上首个带参考的行（含静音行——声明保留；台上没有 → 上游链回落）；
    // prev = 向前最近带参考的行（跳过无参考行——隔着空行直取声明者；没有 → 上游链回落）。
    // 上游散点声明张量名前端不可见 → {unnamed:true} 哨兵：继承生效但接管不可用。
    // 返回 {images, videos, audios, from, via} 或 null（无名上游时 from="upstream"）。
    const resolveRefSource = (index, excludeSelf) => {
        const mode = shotMode(shots[index]);
        const hasRefs = (s) => (s.images || []).length || (s.videos || []).length || (s.audios || []).length;
        if (mode === "main") {
            for (let j = 0; j < shots.length; j++) {
                if (j === index && excludeSelf) continue;
                const s = shots[j];
                if (hasRefs(s)) {
                    return { images: s.images || [], videos: s.videos || [], audios: s.audios || [],
                             from: j + 1, via: "main" };
                }
            }
        } else if (mode === "prev") {
            for (let j = index - 1; j >= 0; j--) {
                const s = shots[j];
                if (hasRefs(s)) {
                    return { images: s.images || [], videos: s.videos || [], audios: s.audios || [],
                             from: j + 1, via: "prev" };
                }
            }
        }
        if (upstreamDeclared && (upstreamDeclared.images.length
            || upstreamDeclared.videos.length || upstreamDeclared.audios.length)) {
            return { images: upstreamDeclared.images, videos: upstreamDeclared.videos,
                     audios: upstreamDeclared.audios, from: "upstream", via: mode,
                     unnamed: upstreamDeclared.unnamed === true };
        }
        if (upstreamDeclared && upstreamDeclared.unnamed) return { unnamedOnly: true, via: mode };
        return null;
    };

    // 节点高度 = chrome 实测 + 固定行(说明 20/头 30/间隙 12) + rows×卡高
    // （卡高/列宽均为固定像素,节点尺寸吸附到「列×行」整数网格）。
    let fitScheduled = false;
    const fit = () => {
        if (!node.graph || fitScheduled) return;
        fitScheduled = true;
        requestAnimationFrame(() => {
            fitScheduled = false;
            if (!node.graph) return;
            try {
                // chrome 实测（残差法，先于改列数——当前 DOM 占位是已知的）
                if (rootEl.offsetWidth > 40) {
                    chromeW = Math.max(12, (node.size?.[0] ?? 0) - rootEl.offsetWidth);
                }
                if (rootEl.offsetHeight > 80) {
                    chromeH = Math.max(40, (node.size?.[1] ?? 0) - rootEl.offsetHeight);
                }
                // 列数由拖拽宽度推导 → 节点宽高吸附到「列×卡」整数网格
                // （修正用户拖放：落点永远落在合法网格尺寸上，无亚像素错位）。
                applyCols(computeCols(node.size?.[0] ?? MATRIX_PANEL_WIDTH));
                const rows = Math.max(1, Math.ceil(shots.length / curCols));
                const rootW = 4 + curCols * (MATRIX_TILE_W + 6) - 6;
                const rootH = 8 + 20 + 30 + 12 + rows * (MATRIX_TILE_H + 6) - 6;
                node.setSize?.([Math.max(MATRIX_PANEL_WIDTH, rootW + chromeW),
                    Math.max(150, rootH + chromeH)]);
                app.graph.setDirtyCanvas?.(true, true);
            } catch { /* 未入图阶段静默 */ }
        });
    };
    const measure = () => { if (rootEl) fit(); };

    // 粘贴仲裁与分镜组面板共用一套 token（一次粘贴只由最近活跃面板响应）。
    let activeShotIndex = 0;
    const myToken = Symbol();
    const handlePasteImage = async (ev) => {
        if (restoring) return;
        const target = ev.target;
        const inTextEntry = target instanceof HTMLTextAreaElement
            || target instanceof HTMLInputElement
            || (target && target.isContentEditable);
        if (inTextEntry) return;
        const items = ev.clipboardData?.items;
        if (!items) return;
        const imageItem = [...items].find(it => it.kind === "file" && it.type.startsWith("image/"));
        if (!imageItem) return;
        if (lkgrpActiveToken !== myToken) return;
        if (Date.now() - lkgrpActiveTs > 10000) return;
        const shot = shots[activeShotIndex];
        if (!shot || shot.muted) return; // 静音行冻结：不拦截不上传（先恢复再贴）
        ev.preventDefault(); ev.stopPropagation();
        const file = imageItem.getAsFile();
        if (!file) return;
        try {
            const name = await uploadFile(file, "LK_paste");
            shot.images.push(name);
            scheduleSync(); render();
            if (editorEl) renderEditor();
        } catch (error) {
            console.warn("[MiniMax H3 Integration] Paste upload failed:", error);
        }
    };
    document.addEventListener("paste", handlePasteImage, true);

    let escHandler = null; // 弹窗 Esc 捕获监听（closeEditor 统一摘除，防泄漏）
    const closeEditor = () => {
        if (escHandler) {
            document.removeEventListener("keydown", escHandler, true);
            escHandler = null;
        }
        if (lkmtxActiveEditorClose === closeEditor) lkmtxActiveEditorClose = null;
        if (!editorEl) return;
        editorEl.remove();
        editorEl = null;
    };

    // ── 弹窗编辑器 ─────────────────────────────────────────────────────────
    let editorIndex = -1;
    const buildMediaPreview = (shot, index) => {
        // 统一媒体预览位（原首帧槽，🎬 影片图标只是无功能占位）：首帧 > 独立
        // 参考图/视频（层叠 + ‹› 翻页 + N/M 角标）> 跟随模式行显示继承参考 >
        // 🎞 占位。参考缩略自底部条上移至此，多张一眼可见。
        const items = [];
        if (shot.first_frame) items.push({ name: shot.first_frame, tag: t("First frame"), kind: "image" });
        if ((shot.images || []).length) {
            (shot.images || []).forEach(name => items.push({ name, tag: t("Reference"), kind: "image" }));
        }
        if ((shot.videos || []).length) {
            (shot.videos || []).forEach(name => items.push({ name, tag: t("Ref · video"), kind: "video" }));
        }
        // 跟随模式行（无自有图片且无自有视频——自有媒体已上墙）：按模式解析
        // 参考源（main=主镜 / prev=向前最近声明行），把继承到的参考图/视频直接
        // 上墙（静音声明行也在源里——与后端声明保留一致）。首帧不阻塞继承
        // （首尾帧不参与继承，后端同口径）。无名上游（散点）与找不到声明者
        // 时保持 🎞 占位。
        if (!(shot.images || []).length && !(shot.videos || []).length
            && !shot.muted && shotFollowCapable(shot)) {
            const inh = resolveRefSource(index);
            if (inh && !inh.unnamedOnly) {
                inh.images.forEach(name => items.push({
                    name, kind: "image",
                    tag: `${t("Inherited from")} ${inh.from}` }));
                inh.videos.forEach(name => items.push({
                    name, kind: "video",
                    tag: `${t("Inherited from")} ${inh.from}` }));
            }
        }
        const box = el("div", "lkmtx-thumb lkmtx-mview");
        if (!items.length) {
            box.textContent = "🎞";
            return box;
        }
        let offset = 0;
        const paint = () => {
            box.replaceChildren();
            const layers = Math.min(3, items.length - offset);
            for (let li = layers - 1; li >= 0; li--) {
                const layer = el("div", "lkmtx-mimg" + (li === 0 ? " lkmtx-mtop" : ""));
                layer.style.transform = `translateX(${li * 5}px)`;
                layer.title = `${items[offset + li].tag} ${items[offset + li].name.split("/").pop()}`
                    + (items.length > 1 ? ` (${offset + li + 1}/${items.length})` : "");
                if (items[offset + li].kind === "video") {
                    const vid = document.createElement("video");
                    vid.src = lkmtxThumbUrl(items[offset + li].name);
                    vid.preload = "metadata"; vid.muted = true;
                    vid.addEventListener("error", () => { layer.textContent = "🎬✕"; });
                    layer.appendChild(vid);
                } else {
                    const img = document.createElement("img");
                    img.src = lkmtxThumbUrl(items[offset + li].name);
                    img.addEventListener("error", () => { layer.textContent = "🖼✕"; });
                    layer.appendChild(img);
                }
                box.appendChild(layer);
            }
            if (items.length > 1) {
                const left = el("button", "lkmtx-pg lkmtx-pg-l", "‹");
                left.title = t("Previous image");
                left.addEventListener("click", ev => {
                    ev.stopPropagation();
                    offset = Math.max(0, offset - 1);
                    paint();
                });
                const right = el("button", "lkmtx-pg lkmtx-pg-r", "›");
                right.title = t("Next image");
                right.addEventListener("click", ev => {
                    ev.stopPropagation();
                    offset = Math.min(items.length - 1, offset + 1);
                    paint();
                });
                box.append(left, right);
                box.appendChild(el("span", "lkmtx-stacktag", `${offset + 1}/${items.length}`));
            }
        };
        paint();
        return box;
    };

    const renderEditor = () => {
        if (!editorEl) return;
        const idx = editorIndex;
        const shot = shots[idx];
        if (!shot) { closeEditor(); return; }
        const muted = shot.muted;
        // 粘贴目标跟随当前查看的镜（翻镜/重渲染即刷新——面板 capture 级
        // pointerdown 会把目标钉在旧镜，这里以 editorIndex 为准重置）。
        activeShotIndex = idx;
        lkgrpActiveToken = myToken;
        lkgrpActiveTs = Date.now();
        editorEl.replaceChildren();
        const panel = el("div", "lkmtx-edt-panel");
        panel.addEventListener("pointerdown", () => {
            activeShotIndex = idx;
            lkgrpActiveToken = myToken;
            lkgrpActiveTs = Date.now();
        }, true);

        const head = el("div", "lkmtx-edt-head");
        // 「本台分镜」= 台内序（idx+1）；tile 徽章在接编排时显示全片全局号，
        // 两套口径并存——弹窗标题注明台内，避免与队列日志的全局号混淆。
        head.appendChild(el("span", "lkmtx-edt-title", `${t("Shot in this board")} ${idx + 1}`));
        if (muted) head.appendChild(el("span", "lkmtx-muted-badge", t("Muted")));
        head.appendChild(el("span", "lkmtx-pos", `${idx + 1} / ${shots.length}`));
        const prevB = el("button", "lkmtx-nav", `‹ ${t("Previous shot")}`);
        prevB.disabled = idx <= 0;
        prevB.addEventListener("click", () => { editorIndex = Math.max(0, idx - 1); renderEditor(); });
        const nextB = el("button", "lkmtx-nav", `${t("Next shot")} ›`);
        nextB.disabled = idx >= shots.length - 1;
        nextB.addEventListener("click", () => { editorIndex = Math.min(shots.length - 1, idx + 1); renderEditor(); });
        const closeB = el("button", "lkmtx-nav", "✕");
        closeB.title = t("Close (Esc)");
        closeB.addEventListener("click", closeEditor);
        head.append(prevB, nextB, closeB);
        panel.appendChild(head);

        // 静音邻镜显示 stub 实际时长 1s（=后端 MIN_DURATION，与头部 stats、
        // 队列行为同口径；旧值 2s 是时长下限收紧前的残留）。
        const tail = (s, n) => {
            const text = String(s.prompt || "").trim() || t("(no prompt)");
            const clip = text.length > 66 ? "…" + text.slice(-64) : text;
            return `${t("Previous shot")} ${n} (${s.muted ? 1 : s.duration}s${s.muted ? t("·muted") : ""}): ${clip}`;
        };
        const headOf = (s, n) => {
            const text = String(s.prompt || "").trim() || t("(no prompt)");
            const clip = text.length > 66 ? text.slice(0, 64) + "…" : text;
            return `${t("Next shot")} ${n} (${s.muted ? 1 : s.duration}s${s.muted ? t("·muted") : ""}): ${clip}`;
        };
        if (idx > 0) panel.appendChild(el("div", "lkmtx-ctx", tail(shots[idx - 1], idx)));
        if (idx < shots.length - 1) panel.appendChild(el("div", "lkmtx-ctx", headOf(shots[idx + 1], idx + 2)));

        const body = el("div", "lkmtx-edt-body");
        if (muted) panel.appendChild(el("div", "lkmtx-banner", t(MATRIX_MUTE_HINT)));

        const knobs = el("div", "lkmtx-row");
        const durWrap = el("div", "lkmtx-number");
        durWrap.title = t("Duration (seconds, 1-15)");
        const durInput = el("input");
        durInput.type = "number"; durInput.min = "1"; durInput.max = "15";
        durInput.value = shot.duration;
        durInput.readOnly = muted;
        const setDuration = value => {
            shot.duration = Math.max(1, Math.min(15, Math.round(Number(value)) || 5));
            durInput.value = shot.duration;
            scheduleSync(); render();
        };
        const leftB = el("button", undefined, "\u25C0");
        leftB.disabled = muted;
        leftB.addEventListener("click", () => setDuration(Number(durInput.value || 2) - 1));
        const rightB = el("button", undefined, "\u25B6");
        rightB.disabled = muted;
        rightB.addEventListener("click", () => setDuration(Number(durInput.value || 2) + 1));
        durInput.addEventListener("change", () => setDuration(durInput.value));
        durWrap.append(leftB, durInput, rightB);
        knobs.appendChild(durWrap);
        const audioSel = el("select", "lkmtx-select");
        for (const [key, text] of GROUP_AUDIO_MODES) {
            const opt = el("option", undefined, t(text)); opt.value = key;
            audioSel.appendChild(opt);
        }
        audioSel.value = shot.audio_mode || "";
        audioSel.title = t("Audio reference mode (Follow composer = use the composer node's global setting)");
        audioSel.disabled = muted;
        audioSel.addEventListener("change", () => { shot.audio_mode = audioSel.value; scheduleSync(); });
        knobs.appendChild(el("span", "lkmtx-label", t("Audio reference mode")));
        knobs.appendChild(audioSel);
        // 参考模式三态（2026-12-07）：mode=无自有参考时的兜底偏好；显示派生
        // ——有自有参考（或 own 偏好）恒显示「独立」并锁定（上传即翻独立，
        // 删光自有参考后自动回落到原偏好）。main=跟随主镜（台上首个带参考
        // 的镜，strip/弹窗明示当前主镜是谁）；prev=跟随上一镜（向前最近带
        // 参考的镜，跳过无参考行——单行重锚直达任意前置声明者）。
        const ownRefsNow = shotOwnRefs(shot);
        const refSel = el("select", "lkmtx-select");
        for (const [value, text] of [["main", t("Follow main shot")], ["prev", t("Follow previous shot")], ["own", t("Standalone")]]) {
            const opt = el("option", undefined, text); opt.value = value;
            refSel.appendChild(opt);
        }
        refSel.value = ownRefsNow ? "own" : shotMode(shot);
        refSel.title = ownRefsNow
            ? t("This shot has its own refs — standalone (own refs always win). Delete all of them to bring back the follow mode.")
            : t("Reference mode: Follow main shot = reuse the board's first shot that declares refs (shown on tiles and here). Follow previous shot = reuse the nearest preceding shot that declares refs (skips refless shots — relink one row straight to any earlier declarer). Standalone = only this shot's own uploads. Old canvases: \u201cfollow nearest\u201d rows map to Follow previous shot bit-for-bit (upgrade resamples nothing); new shots default to Follow main shot.");
        refSel.disabled = muted || ownRefsNow;
        refSel.addEventListener("change", () => {
            shot.refs_mode = ["main", "prev", "own"].includes(refSel.value) ? refSel.value : "main";
            scheduleSync(); render();
        });
        knobs.appendChild(el("span", "lkmtx-label", t("Reference mode")));
        knobs.appendChild(refSel);
        body.appendChild(knobs);

        const prompt = el("textarea", "lkmtx-prompt");
        prompt.placeholder = t("This shot's prompt (appended after the film-wide prompt)…");
        prompt.wrap = "soft"; // 显式软换行：段落式阅读（配合 CSS pre-wrap/anywhere）
        prompt.value = shot.prompt;
        prompt.readOnly = muted;
        prompt.addEventListener("focus", () => {
            activeShotIndex = idx;
            lkgrpActiveToken = myToken;
            lkgrpActiveTs = Date.now();
        });
        prompt.addEventListener("input", () => { shot.prompt = prompt.value; scheduleSync(); });
        body.appendChild(prompt);

        if (!muted) {
            const loraBox = el("div", "lkmtx-chips");
            shot.loras.forEach((lora, li) => {
                const row = el("div", "lkmtx-row");
                row.appendChild(el("span", "lkmtx-label", `LoRA${li + 1}`));
                const sel = el("select", "lkmtx-select");
                for (const name of (loras.length ? loras : [lora.name])) {
                    const opt = el("option", undefined, name); opt.value = name;
                    sel.appendChild(opt);
                }
                sel.value = lora.name;
                sel.addEventListener("change", () => { lora.name = sel.value; scheduleSync(); });
                row.appendChild(sel);
                const strength = el("input");
                strength.type = "number"; strength.min = "-10"; strength.max = "10"; strength.step = "0.05";
                strength.value = lora.strength_model; strength.title = t("strength");
                strength.addEventListener("change", () => {
                    lora.strength_model = Math.max(-10, Math.min(10, Number(strength.value) || 0));
                    scheduleSync();
                });
                row.appendChild(strength);
                const x = el("button", "lkmtx-chip", "×"); x.title = t("Remove");
                x.addEventListener("click", () => { shot.loras.splice(li, 1); scheduleSync(); renderEditor(); render(); });
                row.appendChild(x);
                loraBox.appendChild(row);
            });
            if (shot.loras.length < MATRIX_MAX_LORAS) {
                const addLora = el("button", "lkmtx-chip", t("+ LoRA"));
                if (!loras.length) addLora.title = t("LoRA list not loaded yet (becomes available automatically)");
                addLora.addEventListener("click", () => {
                    if (!loras.length) return; // 空库新增 = 死行，拦下
                    shot.loras.push({ name: loras[0], strength_model: 1.0 });
                    scheduleSync(); renderEditor(); render();
                });
                loraBox.appendChild(addLora);
            }
            if (shot.loras.length || loras.length) body.appendChild(loraBox);

            // 继承明细区（2026-12-07）：跟随模式的继承集首次在弹窗可见——
            // 只读 chips（点击预览）+ 逐项「⇄ 换此图」（先选文件，成功后整集
            // 拷入本行并原位替换该项——一次点击换一张，其余零重传）+「接管全部」
            // （整集拷入，行随即按显示口径翻独立）。own 参考优先于一切模式，
            // 所以接管后模式收在底下不动，删光自有参考自动回落原偏好。
            // own-refs 行不显示本区（重接管路径 = 删光自有参考让继承区复现）；
            // 无名上游（散点张量）提示继承生效但接管不可用。
            if (shotFollowCapable(shot)) {
                const src = resolveRefSource(idx, true);
                const inhBox = el("div", "lkmtx-chips");
                if (src && !src.unnamedOnly) {
                    const viaText = (src.via === "main"
                        ? `${t("Follow main shot")} · ${t("Inherited from")} ${src.from}`
                        : src.from === "upstream"
                            ? `${t("Follow previous shot")} · ${t("inherited from the upstream chain")}`
                            : `${t("Follow previous shot")} · ${t("Inherited from")} ${src.from}`)
                        + (src.unnamed ? ` · ${t("Some wired sources are tensor-only (their names are invisible here) — the queue inherits them too; they are not shown in this list.")}` : "");
                    inhBox.appendChild(el("div", "lkmtx-hint", viaText));
                    const mkInhChip = (name, kind, k) => {
                        const chip = el("span", "lkmtx-chip lkmtx-mchip");
                        if (kind === "image" || kind === "video") {
                            // 内嵌缩略图（用户要求编辑弹窗内直接可见，不用只靠
                            // 点名字弹大图）：图 = 首帧 img；视频 = metadata 静音
                            // 首帧 video（tile 缩略堆同款加载口径）。加载失败回
                            // 落类型图标（上游无名源同款 🖼✕ 兜底）。
                            const thumb = kind === "video" ? document.createElement("video")
                                : document.createElement("img");
                            thumb.className = "lkmtx-chipimg";
                            thumb.src = lkmtxThumbUrl(name);
                            if (kind === "video") { thumb.preload = "metadata"; thumb.muted = true; }
                            thumb.addEventListener("click", ev => {
                                ev.stopPropagation();
                                lkmtxOpenPreview(name, kind);
                            });
                            thumb.addEventListener("error", () => {
                                const fb = el("span", "lkmtx-chipname", kind === "video" ? "🎬✕" : "🖼✕");
                                thumb.replaceWith(fb);
                            });
                            chip.appendChild(thumb);
                        } else {
                            chip.appendChild(el("span", "lkmtx-chipname", "🔊"));
                        }
                        const play = el("span", "lkmtx-chipname", name.split("/").pop());
                        play.title = t("Click to preview") + (kind === "video" ? t(" (plays)") : kind === "audio" ? t(" (plays)") : "");
                        play.addEventListener("click", ev => {
                            ev.stopPropagation();
                            lkmtxOpenPreview(name, kind);
                        });
                        const swap = el("button", "lkmtx-x2", "⇄");
                        swap.title = t("Replace this inherited item: pick a file — the whole inherited set is adopted into this shot with just this item swapped (no re-upload of the rest; the shot then reads standalone, shots following the main shot are untouched)");
                        swap.addEventListener("click", ev => {
                            ev.stopPropagation();
                            lkmtxPickFile(kind === "video" ? "video/*" : kind === "audio" ? "audio/*" : "image/*", async (file) => {
                                try {
                                    const name2 = await uploadFile(file);
                                    const src2 = resolveRefSource(idx); // 选档期间源可能已漂移：完成时重解析
                                    if (!src2 || src2.unnamedOnly) return;
                                    shot.images = (src2.images || []).slice();
                                    shot.videos = (src2.videos || []).slice();
                                    shot.audios = (src2.audios || []).slice();
                                    const list = kind === "video" ? shot.videos : kind === "audio" ? shot.audios : shot.images;
                                    if (k < list.length) list[k] = name2; else list.push(name2);
                                    scheduleSync(); renderEditor(); render();
                                } catch (error) {
                                    console.warn("[MiniMax H3 Integration] Upload failed:", error);
                                }
                            });
                        });
                        chip.append(play, swap);
                        return chip;
                    };
                    src.images.forEach((name, k) => inhBox.appendChild(mkInhChip(name, "image", k)));
                    src.videos.forEach((name, k) => inhBox.appendChild(mkInhChip(name, "video", k)));
                    src.audios.forEach((name, k) => inhBox.appendChild(mkInhChip(name, "audio", k)));
                    const adopt = el("button", "lkmtx-chip", t("Adopt all as this shot's refs"));
                    adopt.title = t("Copy the whole inherited set into this shot's own refs (file names only — nothing re-uploads). The shot then reads standalone; shots following the main shot are untouched.");
                    adopt.addEventListener("click", () => {
                        const src2 = resolveRefSource(idx);
                        if (!src2 || src2.unnamedOnly) return;
                        shot.images = (src2.images || []).slice();
                        shot.videos = (src2.videos || []).slice();
                        shot.audios = (src2.audios || []).slice();
                        scheduleSync(); renderEditor(); render();
                    });
                    inhBox.appendChild(adopt);
                    body.appendChild(inhBox);
                } else {
                    inhBox.appendChild(el("div", "lkmtx-hint", src && src.unnamedOnly
                        ? t("Upstream wired shot declares refs (tensor names invisible to the panel) — inheritance is live at queue time, per-item adopt is unavailable here.")
                        : t("No ref source found on the board or the upstream chain — this shot queues with no refs.")));
                    body.appendChild(inhBox);
                }
            }

            // 媒体区：chip=「名字(点击预览) + ×(移除)」+ 上传按钮行。预览让
            // 用户上传后即可确认内容是否正确（视频播放器/音频播放器/大图）。
            const mediaChips = el("div", "lkmtx-chips");
            const mkMediaChip = (name, kind, prefix, onRemove) => {
                const chip = el("span", "lkmtx-chip lkmtx-mchip");
                const play = el("span", "lkmtx-chipname", prefix + " " + name.split("/").pop());
                play.title = t("Click to preview") + (kind === "video" ? t(" (plays)") : kind === "audio" ? t(" (plays)") : "");
                play.addEventListener("click", ev => {
                    ev.stopPropagation();
                    lkmtxOpenPreview(name, kind);
                });
                const x = el("button", "lkmtx-x2", "×");
                x.title = t("Remove");
                x.addEventListener("click", ev => {
                    ev.stopPropagation();
                    onRemove();
                    scheduleSync(); renderEditor(); render();
                });
                chip.append(play, x);
                return chip;
            };
            shot.images.forEach((name, idx2) => mediaChips.appendChild(mkMediaChip(name, "image", "🖼", () => { shot.images.splice(idx2, 1); })));
            shot.videos.forEach((name, idx2) => mediaChips.appendChild(mkMediaChip(name, "video", "🎬", () => { shot.videos.splice(idx2, 1); })));
            shot.audios.forEach((name, idx2) => mediaChips.appendChild(mkMediaChip(name, "audio", "🔊", () => { shot.audios.splice(idx2, 1); })));
            if (shot.first_frame) mediaChips.appendChild(mkMediaChip(shot.first_frame, "image", t("First frame"), () => { shot.first_frame = ""; }));
            if (shot.last_frame) mediaChips.appendChild(mkMediaChip(shot.last_frame, "image", t("Last frame"), () => { shot.last_frame = ""; }));
            if (mediaChips.childElementCount) body.appendChild(mediaChips);
            const pickers = [
                [t("+ Picture"), "image/*", "images"],
                [t("+ Video"), "video/*", "videos"],
                [t("+ Audio"), "audio/*", "audios"],
                [t("+ First frame"), "image/*", "first"],
                [t("+ Last frame"), "image/*", "last"],
            ];
            const pickerRow = el("div", "lkmtx-chips");
            for (const [label, accept, target] of pickers) {
                const btn = el("button", "lkmtx-chip", label);
                btn.addEventListener("click", () => {
                    lkmtxPickFile(accept, async (file) => {
                        try {
                            const name = await uploadFile(file);
                            if (target === "first") shot.first_frame = name;
                            else if (target === "last") shot.last_frame = name;
                            else shot[target].push(name);
                            scheduleSync(); renderEditor(); render();
                        } catch (error) {
                            console.warn("[MiniMax H3 Integration] Upload failed:", error);
                        }
                    });
                });
                pickerRow.appendChild(btn);
            }
            body.appendChild(pickerRow);
            // 换场重锚（2026-12-07）：结构定位语义下，中段新场景上传后 main
            // 模式的后续镜**不会**自动改跟——此按钮把后续连续的无参考镜批量
            // 切为「跟随上一镜」，到下一个带参考的镜为止（含静音声明行——其
            // 保留名同样参与解析；更后面的 main 行不受波及）。已是 prev 的行
            // 跳过（零改动零重采）。显式动作买回指针时代的换场自动化。
            if (shotOwnRefs(shot)) {
                const reanchor = el("button", "lkmtx-chip", t("Make following shots follow this one"));
                reanchor.title = t("Scene re-anchor: following shots that have no refs of their own (up to the next shot with refs) switch to Follow previous shot, so they follow this shot's refs. Explicit action by design — main-shot followers are never auto-captured. Each switched shot resamples once; rows after the next declarer are untouched.");
                reanchor.addEventListener("click", () => {
                    let changed = 0;
                    for (let j = idx + 1; j < shots.length; j++) {
                        const s = shots[j];
                        if (shotOwnRefs(s)) break; // 到下一声明源为止（静音声明行同）
                        if (shotMode(s) !== "prev") changed++;
                    }
                    if (!changed) return;
                    if (!window.confirm(`${t("Switch")} ${changed} `
                        + `${t("following refless shot(s) to Follow previous shot? Each switched shot resamples once; shots after the next shot with refs stay on their mode.")}`)) return;
                    for (let j = idx + 1; j < shots.length; j++) {
                        const s = shots[j];
                        if (shotOwnRefs(s)) break;
                        s.refs_mode = "prev";
                    }
                    scheduleSync(); renderEditor(); render();
                });
                body.appendChild(reanchor);
            }
            body.appendChild(el("div", "lkmtx-hint",
                t("Click anywhere outside a tile to finish editing (changes apply immediately). Press Ctrl+V on empty space to paste a screenshot into refs (pasting inside the prompt box = text).")
                + t(" Wheel layers: scrolling inside an edit box scrolls its content, anywhere else (incl. panel edges) zooms the canvas, Ctrl+wheel forces zoom.")));
        } else {
            body.appendChild(el("div", "lkmtx-hint", t("Muted rows are read-only. Unmuting restores the original prompt/media/LoRAs as they were.")));
        }
        panel.appendChild(body);

        const foot = el("div", "lkmtx-foot");
        if (muted) {
            const restore = el("button", "lkmtx-restore", t("Restore this shot"));
            restore.title = t("Unmute: this shot regains its original content (this shot resamples once; with anchor continuation other shots' caches are untouched)");
            restore.addEventListener("click", () => {
                shot.muted = false;
                scheduleSync(); render(); renderEditor();
            });
            foot.appendChild(restore);
        }
        const done = el("button", "lkmtx-done", t("Done"));
        done.addEventListener("click", closeEditor);
        foot.appendChild(done);
        panel.appendChild(foot);

        editorEl.appendChild(panel);
    };

    const openEditor = (index) => {
        if (restoring) return; // 恢复窗口内弹窗会被 tryRestore 强关，直接不弹
        closeEditor();
        if (lkmtxActiveEditorClose && lkmtxActiveEditorClose !== closeEditor) {
            lkmtxActiveEditorClose(); // 其它面板的弹窗还开着：先关（单例）
        }
        editorIndex = Math.max(0, Math.min(shots.length - 1, index));
        activeShotIndex = editorIndex;
        lkgrpActiveToken = myToken;
        lkgrpActiveTs = Date.now();
        editorEl = el("div", "lkmtx-edt");
        lkmtxOverlayWheelLayer(editorEl); // 滚轮分层：编辑框原生滚动，其余画布缩放
        editorEl.addEventListener("pointerdown", ev => {
            if (ev.target === editorEl) closeEditor(); // 点面板外空白 = 完成
        });
        const esc = ev => {
            if (ev.key === "Escape") { ev.stopPropagation(); closeEditor(); }
        };
        escHandler = esc;
        document.addEventListener("keydown", esc, true);
        lkmtxActiveEditorClose = closeEditor;
        document.body.appendChild(editorEl);
        renderEditor();
    };

    // ── 网格 tile ─────────────────────────────────────────────────────────
    const renderTile = (shot, index, globalNo, globalActive) => {
        // 本轮修改高亮：与基线逐位对比（内容级——改回原样自动熄灭；位置
        // 变化也算改过）。新增行（基线无此位）恒亮。
        const editedThisRound = roundBaseline != null
            && (roundBaseline[index] === undefined || roundBaseline[index] !== JSON.stringify(shot));
        const tile = el("div", "lkmtx-tile"
            + (shot.muted ? " lkmtx-muted" : "")
            + (editedThisRound ? " lkmtx-edited" : ""));
        tile.title = t("Click to open the edit modal · drag a card onto another to swap order (relocated shots resample)");
        tile.draggable = true; // 整卡拖动换序（拖徽章/卡体都行）
        tile.addEventListener("pointerdown", () => {
            activeShotIndex = index;
            lkgrpActiveToken = myToken;
            lkgrpActiveTs = Date.now();
        }, true);
        tile.addEventListener("dragstart", ev => {
            ev.dataTransfer.setData("text/lkmtx-shot", JSON.stringify({ idx: index, nodeId: node.id }));
            ev.dataTransfer.effectAllowed = "move";
        });
        // 拖拽落点：其它 tile 拖入时高亮并接收换序（跨节点拖拽忽略）
        tile.addEventListener("dragover", ev => {
            if ([...ev.dataTransfer.types].includes("text/lkmtx-shot")) {
                ev.preventDefault();
                ev.stopPropagation();
                tile.classList.add("lkmtx-droptarget");
            }
        });
        tile.addEventListener("dragleave", () => tile.classList.remove("lkmtx-droptarget"));
        tile.addEventListener("drop", ev => {
            ev.preventDefault(); ev.stopPropagation();
            tile.classList.remove("lkmtx-droptarget");
            let src = null;
            try { src = JSON.parse(ev.dataTransfer.getData("text/lkmtx-shot") || "null"); } catch { src = null; }
            if (!src || src.nodeId !== node.id) return; // 跨节点拖拽：忽略
            if (src.idx === index) return;
            const moved = shots.splice(src.idx, 1)[0];
            if (!moved) return;
            shots.splice(index, 0, moved);
            scheduleSync(); render();
        });
        tile.appendChild(buildMediaPreview(shot, index));
        // 序号角标（2026-11-26 用户定案）：叠缩略图左上、脱离行布局挤压——
        // 旧行内序号 flex-shrink 最先被牺牲，两位数起省略号吞掉数字（定位
        // 序列的唯一锚点）。角标只放数字，长状态文案（未接编排/空行）降级
        // 为置灰类 + title；拖拽换序走整卡 draggable（角标是普通元素，
        // 事件冒泡归属 tile，不可加 pointer-events:none——会杀掉 title）。
        const noSpan = el("span", "lkmtx-no",
            globalActive
                ? (globalNo == null ? "—" : String(globalNo))
                : String(globalNo ?? index + 1));
        noSpan.title = globalActive
            ? (globalNo == null ? t("Empty row, not queued") : `${t("Shot")} ${globalNo} (${t("drag the card onto another to swap order")})`)
            : `${t("Shot")} ${globalNo ?? index + 1} (${t("unwired — numbering is local order")})`;
        noSpan.classList.toggle("lkmtx-no-ghost", !globalActive || globalNo == null);
        tile.appendChild(noSpan);
        const line1 = el("div", "lkmtx-line1");
        // 时长步进器（弹窗步进同款上墙）：不进弹窗直接调时长 = 本镜重采一次。
        const durWrap = el("span", "lkmtx-durwrap");
        const durBadge = el("span", "lkmtx-dur", `${shot.duration}s`);
        durBadge.title = shot.muted ? t("Muted rows queue as a 1s stub; this shows the restored duration") : t("Duration (seconds, adjust with ◀ ▶)");
        const setTileDuration = value => {
            shot.duration = Math.max(1, Math.min(15, Math.round(Number(value)) || 5));
            durBadge.textContent = `${shot.duration}s`;
            scheduleSync();
            render();
        };
        const decB = el("button", "lkmtx-durb", "\u25C0");
        decB.title = shot.muted ? t("Muted row duration locked (adjustable after restore)") : t("Duration -1s (this shot resamples once)");
        decB.disabled = !!shot.muted;
        decB.addEventListener("click", ev => {
            ev.stopPropagation();
            setTileDuration(Number(shot.duration) - 1);
        });
        const incB = el("button", "lkmtx-durb", "\u25B6");
        incB.title = shot.muted ? t("Muted row duration locked (adjustable after restore)") : t("Duration +1s (this shot resamples once)");
        incB.disabled = !!shot.muted;
        incB.addEventListener("click", ev => {
            ev.stopPropagation();
            setTileDuration(Number(shot.duration) + 1);
        });
        durWrap.append(decB, durBadge, incB);
        line1.appendChild(durWrap);
        tile.appendChild(line1);
        const promptText = String(shot.prompt || "").trim();
        const pwrap = el("div", "lkmtx-pwrap");
        pwrap.appendChild(el("div", "lkmtx-tprompt",
            promptText || t("(empty shot — fill a prompt or upload refs to join the queue)")));
        tile.appendChild(pwrap);
        if (promptText) {
            // 悬停浮窗全文（内容寻镜）：挂在 tile 底边之下（tile:hover 显隐，
            // 纯 CSS 无监听器生命周期）——悬停中的卡片完整可点；光标停在
            // tile 或浮窗上浮窗都保持，移出两者才收起（浮窗盖住下方邻列时
            // 需先横向移出）。中/末列右开（280px 含边距，三列几何均收容于面板内）、末行上开。
            const bubble = el("div", "lkmtx-bubble", shot.prompt || promptText);
            bubble.draggable = false; // 卡体可拖后,显式豁免浮窗内的文字选择
            // 浮窗翻转按动态列数对半分（各列几何均收容于面板内）
            if (index % curCols >= Math.ceil(curCols / 2)) bubble.classList.add("lkmtx-bubble-x");
            if (Math.floor(index / curCols) === Math.ceil(shots.length / curCols) - 1) {
                bubble.classList.add("lkmtx-bubble-up");
            }
            // 浮窗内可选中复制：不冒泡触发 tile 的「打开弹窗」
            bubble.addEventListener("pointerdown", ev => ev.stopPropagation());
            bubble.addEventListener("click", ev => ev.stopPropagation());
            tile.appendChild(bubble);
        }
        // 媒体信息行（参考图缩略已上移至顶部统一预览位）：模式位 + 视频/音频/
        // 尾帧/LoRA 计数。独立（自有参考或 own 偏好）标「Standalone」；跟随
        // 模式标「⤴源行号」（上游链显示 ↑；title 带模式与来源明细，main 时
        // 注明当前主镜行号——主镜=台上首个带参考行，透明口径）。静音 stub
        // 队列时零参考、不消费继承——不标 ⤴（显示诚实性）。
        const followCapable = !shot.muted && shotFollowCapable(shot);
        const inh = followCapable ? resolveRefSource(index) : null;
        const strip = el("div", "lkmtx-strip");
        const metaBits = [];
        if (shotStandalone(shot)) metaBits.push(t("Standalone"));
        else if (inh && !inh.unnamedOnly) metaBits.push(`⤴${inh.from === "upstream" ? "↑" : inh.from}`);
        else if (inh && inh.unnamedOnly) metaBits.push("⤴↑");
        if ((shot.videos || []).length) metaBits.push(`🎬${shot.videos.length}`);
        if ((shot.audios || []).length) metaBits.push(`🔊${shot.audios.length}`);
        if (shot.last_frame) metaBits.push(t("Last frame"));
        if (shot.loras.length) metaBits.push(`L${shot.loras.length}`);
        let stripTitle = "";
        if (followCapable) {
            if (inh && !inh.unnamedOnly) {
                stripTitle = inh.via === "main"
                    ? `${t("Follow main shot")} · ${t("Inherited from")} ${inh.from}`
                    : inh.from === "upstream"
                        ? `${t("Follow previous shot")} · ${t("inherited from the upstream chain")}`
                        : `${t("Follow previous shot")} · ${t("Inherited from")} ${inh.from}`;
                if (inh.via === "main") stripTitle += `\n${t("Main shot")} = ${t("Shot")} ${inh.from}`;
                if (inh.unnamed) stripTitle += `\n${t("Some wired sources are tensor-only (their names are invisible here) — the queue inherits them too; they are not shown in this list.")}`;
            } else if (inh && inh.unnamedOnly) {
                stripTitle = t("Upstream wired shot declares refs (tensor names invisible to the panel) — inheritance is live at queue time, per-item adopt is unavailable here.");
            } else {
                stripTitle = t("No ref source found on the board or the upstream chain — this shot queues with no refs.");
            }
        }
        const hasPreview = Boolean(shot.first_frame) || (shot.images || []).length;
        const stripMeta = el("div", "lkmtx-stripmeta",
            metaBits.join(" ") || (hasPreview ? "" : t("(no reference media)")));
        if (stripTitle) stripMeta.title = stripTitle;
        strip.appendChild(stripMeta);
        tile.appendChild(strip);
        if (shot.muted) tile.appendChild(el("span", "lkmtx-muted-badge", t("Muted")));

        const corner = el("div", "lkmtx-corner");
        const muteBtn = el("button", undefined, shot.muted ? "🔈" : "🔇");
        muteBtn.title = shot.muted
            ? t("Unmute: this shot regains its original content (this shot resamples once; with anchor continuation other shots' caches are untouched)")
            : t("Mute (soft delete): queued as a 1-second empty shot, original content kept. With anchor continuation only this shot's cache changes; with chained continuation later shots cascade-resample");
        muteBtn.addEventListener("click", ev => {
            ev.stopPropagation();
            shot.muted = !shot.muted;
            scheduleSync(); render();
        });
        corner.appendChild(muteBtn);
        const delBtn = el("button", "lkmtx-del", "×");
        delBtn.title = t(MATRIX_DELETE_WARN);
        delBtn.addEventListener("click", ev => {
            ev.stopPropagation();
            if (!window.confirm(matrixDeleteConfirm(`${t("Shot")} ${index + 1}`))) return;
            shots.splice(index, 1);
            if (!shots.length) shots = [defaultShot()];
            // 粘贴目标跟随收敛（R1 深审）：删行后 activeShotIndex 仍指原位，
            // 随后的截图粘贴会贴进错行（openEditor 路径已有同款收敛）。
            if (activeShotIndex >= index) {
                activeShotIndex = Math.max(0, activeShotIndex - 1);
                if (activeShotIndex >= shots.length) activeShotIndex = shots.length - 1;
            }
            scheduleSync(); render();
        });
        corner.appendChild(delBtn);
        tile.appendChild(corner);
        tile.addEventListener("click", () => openEditor(index));
        return tile;
    };

    // 上游链参与统计（头部 statsText 用）：沿 group_in 递归汇总
    // lkgrpParticipatingStats（数量/时长/静音三件套；防环 seen）。
    const upstreamChainStats = () => {
        const seen = new Set([node.id]);
        let count = 0, duration = 0, muted = 0;
        let cur = node;
        while (cur) {
            const inName = cur.type === "LKH3Composer" ? "shot_group_chain" : "group_in";
            const linkId = (cur.inputs || []).find(i => i.name === inName)?.link;
            if (linkId == null) break;
            const links = app.graph.links;
            const link = typeof links.get === "function" ? links.get(linkId) : links[linkId];
            const up = link ? app.graph.getNodeById(link.origin_id) : null;
            if (!up || seen.has(up.id)) break;
            seen.add(up.id);
            const st = lkgrpParticipatingStats(up);
            count += st.count; duration += st.duration; muted += st.muted;
            cur = up;
        }
        return { count, duration, muted };
    };

    const render = () => {
        if (!rootEl) return;
        rootEl.replaceChildren();
        applyCols(computeCols(node.size?.[0] ?? MATRIX_PANEL_WIDTH)); // 列数跟随节点宽
        upstreamDeclared = lkmtxUpstreamDeclared(node); // 上游声明漂移（组卡编辑/连线变化）随渲染收敛
        // 说明条放面板最顶（DOM 面板紧贴「前序分镜」插槽下方——用户指定位置）。
        const note = el("div", "lkmtx-empty-note",
            t("Click a tile to edit · hover for the full prompt · top-right 🔇 mute (cache-safe) / × delete (whole film re-bundles)"));
        note.title = t("Inside the modal ‹› moves between shots with previous-shot-tail / next-shot-head context strips. Mute = soft delete: 1-second empty shot placeholder, original content kept, cache-safe under anchor continuation, restorable; delete = the whole film re-bundles and resamples.");
        rootEl.appendChild(note);
        // 全局序号：Composer 权威编号引擎（与分镜组共用），参与口径与后端一致。
        const globalActive = lkgrpNumbering.activeNodes.has(node.id);
        // 非 Composer 链也有回填的上游计数（编号引擎第二遍）——上游接分镜时
        // 编号跟进。R1 深审：旧实现把回填门在 globalActive 上、tile 又只用
        // index+1，「矩阵台之前接分镜」的实机问题原样存在（组面板同规对齐）。
        const upstreamShots = lkgrpNumbering.baseByNode.get(node.id) ?? 0;
        let run = upstreamShots;
        const numbers = shots.map(shot => {
            if (rowHasContent(shot)) { run += 1; return run; }
            return null;
        });
        const head = el("div", "lkmtx-head");
        head.appendChild(el("span", "lkmtx-title", t("Matrix storyboard")));
        // 头部统计（2026-12-07 用户报障：之前接分镜/组时只统计本台行数）：
        // 有上游时沿 group_in 链汇总上游参与统计（lkgrpParticipatingStats
        // 单一事实源——数量与编号引擎 baseByNode 同规则同链，口径天然一致），
        // 显示全片总数+上游数；时长/静音同步并入。无上游保持原显示不变。
        // 链路统计走 upstreamChainStats()（闭包 helper，watchdog 用同签名
        // 比对驱动重渲——上游时长编辑数量不变时头部也要跟进）。
        const upstreamStats = upstreamChainStats();
        const mutedCount = shots.filter(s => s.muted && rowHasContent(s)).length;
        const totalDur = shots.reduce((acc, s) => acc + (rowHasContent(s) ? (s.muted ? 1 : s.duration) : 0), 0);
        const statsText = upstreamStats.count
            ? `${upstreamStats.count + numbers.filter(n => n != null).length} ${t("shots")}`
                + ` · ${upstreamStats.count} ${t("from upstream")}`
                + (mutedCount + upstreamStats.muted ? ` · ${mutedCount + upstreamStats.muted} ${t("muted")}` : "")
                + ` · ~${Math.round(totalDur + upstreamStats.duration)}s`
            : `${shots.length} ${t("shots")}${mutedCount ? ` · ${mutedCount} ${t("muted")}` : ""} · ~${Math.round(totalDur)}s`;
        head.appendChild(el("span", "lkmtx-stats", statsText));
        head.appendChild(el("span", "lkmtx-spacer")); // 添加按钮贴容器右缘
        const add = el("button", "lkmtx-add", t("+ Add shot"));
        add.addEventListener("click", () => {
            shots.push(defaultShot());
            scheduleSync(); render();
        });
        head.appendChild(add);
        rootEl.appendChild(head);
        const grid = el("div", "lkmtx-grid");
        grid.style.gridTemplateColumns = `repeat(${curCols}, ${MATRIX_TILE_W}px)`;
        shots.forEach((shot, index) => grid.appendChild(renderTile(
            shot, index,
            // 空行 numbers=null → 显式「不参与」，绝不回落 index+1（会与
            // 后续真实镜的编号重号，且对不上队列日志）。
            // 空（无内容）行两分支都不发位次号（R1-D：回落 index+1 会与后续
            // 真实镜重号、且对不上队列日志）——角标显式「—」置灰；非激活链
            // 的有内容行仍带上游偏移号（numbers 引擎第二遍回填）。
            numbers[index] ?? null,
            globalActive,
        )));
        rootEl.appendChild(grid);
        measure();
    };

    const PANEL_WIDGET_NAME = "Matrix storyboard panel";
    const ensureWidget = () => {
        // widget-store 重建会产生同名副本/拆下根节点：按名复用 + 清理副本。
        const byName = (node.widgets || []).filter(w => w.name === PANEL_WIDGET_NAME);
        for (let i = byName.length - 1; i >= 1; i--) {
            const idx = node.widgets.indexOf(byName[i]);
            if (idx >= 0) node.widgets.splice(idx, 1);
        }
        const existing = byName.find(w => w._lkmtxRoot);
        for (const shell of byName) {
            if (shell !== existing) {
                const idx = node.widgets.indexOf(shell);
                if (idx >= 0) node.widgets.splice(idx, 1);
            }
        }
        if (existing && existing._lkmtxRoot) {
            panelWidget = existing;
            rootEl = existing._lkmtxRoot;
            if (!rootEl.isConnected) {
                const container = existing.inputEl?.parentElement
                    || existing.domElement?.parentElement
                    || existing.element?.parentElement;
                if (container) container.appendChild(rootEl);
            }
            return;
        }
        rootEl = document.createElement("div");
        rootEl.className = "lkmtx-root";
        // 宽度跟随 DOM-widget 容器（width:100%）：容器实际内宽随前端版本/边距
        // 变化，写死像素会恒定溢出（实机实测）——恢复期瞬时报窄会自愈；
        // grid 1fr 列收缩地板是 min-content（≈137px，line1 的 nowrap 镜号文本所致，stack 仅 52px），
        // 归零窗口为瞬态溢出、首帧自愈，无 JS 读宽度逻辑。
        rootEl.style.width = "100%";
        rootEl.style.minWidth = "0"; // 不设上限：用户拖宽节点时面板跟随变宽
        panelWidget = node.addDOMWidget(PANEL_WIDGET_NAME, "lkmtx_panel", rootEl,
            { serialize: false, hideOnZoom: false });
        panelWidget.options = panelWidget.options || {};
        panelWidget.options.serialize = false;
        // 实例级 serialize 也必须关：options 管的是 prompt 载荷，workflow
        // 持久化（widgets_values）查的是实例 serialize——漏设会让每次保存
        // 追加一个空槽污染 widgets_values（ComfyUI 自家 textPreview 双设）。
        panelWidget.serialize = false;
        panelWidget.options.getMinHeight = () => 150;
        panelWidget.options.getHeight = () => "100%";
        panelWidget.options.minNodeSize = [MATRIX_PANEL_WIDTH, 0];
        panelWidget._ghh3Matrix = true;
        panelWidget._lkmtxRoot = rootEl;

        render();
    };
    ensureWidget();
    installFlushHook();

    const refreshLibraries = async () => {
        loras = await fetchGroupLoras();
        render();
    };

    const tryRestore = (attempt = 0) => {
        if (restoreEpoch !== epochAtRestoreStart) return;
        closeEditor(); // restore 会整组换 shots 对象：开着弹窗只会编辑到孤儿行
        if (parseMatrixState(true)) {
            // 归一化结果回写 properties 镜像：手改外来状态（未 strip 的媒体
            // 名等）会让编号引擎读 properties 与面板活数组分叉——立即收敛。
            node.properties = node.properties || {};
            node.properties[MATRIX_STATE_KEY] = snapshot();
        }
        render();
        if (attempt >= 3) {
            restoring = false;
            setRoundBaseline(); // 恢复完成 = 新一轮起点（本轮高亮清零）
            refreshLibraries();
            return;
        }
        setTimeout(() => {
            if (!restoring || restoreEpoch !== epochAtRestoreStart) return;
            tryRestore(attempt + 1);
        }, 300);
    };

    const baseComputeSize = node.computeSize.bind(node);
    node.computeSize = function(out) {
        const measured = baseComputeSize(out);
        measured[0] = MATRIX_PANEL_WIDTH;
        return measured;
    };
    parseMatrixState(false);
    upstreamDeclared = lkmtxUpstreamDeclared(node);
    applyCols(computeCols(node.size?.[0] ?? MATRIX_PANEL_WIDTH));
    render();
    setRoundBaseline(); // 创建即本轮起点
    {
        // 初始宽高按几何推导（chrome 兜底常量,首帧实测后自动校准）
        const cols0 = computeCols(MATRIX_PANEL_WIDTH);
        const rows0 = Math.max(1, Math.ceil(shots.length / cols0));
        node.size = [20 + 4 + cols0 * (MATRIX_TILE_W + 6) - 6 + chromeW,
            Math.max(150, chromeH + 62 + rows0 * (MATRIX_TILE_H + 6) - 6)];
    }
    refreshLibraries();

    let lastUpstreamShots = null;
    let lastUpstreamSig = ""; // 上游统计签名（count|duration|muted）——时长/静音编辑数量不变时头部也要跟进
    const watchdog = setInterval(() => {
        if (restoring) return;
        // 判活必须验根节点在位：widget-store 重建会留下「同名无根」壳或拆下
        // rootEl（按名 some() 恒真 → 永不自愈）。
        const widgetAlive = (node.widgets || []).some(w => w.name === "Matrix storyboard panel"
            && w._lkmtxRoot && w._lkmtxRoot.isConnected);
        if (!widgetAlive) ensureWidget();
        // 重建后的 matrix_json 是新对象：幂等重挂 flush 钩子（自愈 tick 也不跳过）
        installFlushHook();
        // 拖拽吸附自愈：节点尺寸偏离「列×卡」网格几何（用户拖拽/任何路径）
        // → 重推导列数并吸附修正——tile 永不悬到节点外，宽度无亚像素漂移。
        const newCols = computeCols(node.size?.[0] ?? MATRIX_PANEL_WIDTH);
        const rowsNow = Math.max(1, Math.ceil(shots.length / newCols));
        const wantW = chromeW + 4 + newCols * (MATRIX_TILE_W + 6) - 6;
        const wantH = chromeH + 62 + rowsNow * (MATRIX_TILE_H + 6) - 6;
        const colsChanged = newCols !== curCols;
        const sizeDrift = node.size
            && (Math.abs(node.size[0] - wantW) > 2 || Math.abs(node.size[1] - wantH) > 2);
        if (colsChanged || sizeDrift) {
            applyCols(newCols);
            node.setSize?.([wantW, wantH]);
            if (colsChanged) render();
        }
        lkgrpRefreshNumbering();
        // 上游声明漂移（上游组卡编辑参考/连线变化）：tile 继承缩略跟进
        const upNow = lkmtxUpstreamDeclared(node);
        const upChanged = JSON.stringify(upNow) !== JSON.stringify(upstreamDeclared);
        if (upChanged) upstreamDeclared = upNow;
        // 与 render 同口径去 activeNodes 门（R2 F-3：判据门控会把非激活链的
        // 回填计数折叠成 null → 上游增删镜不重渲染，编号陈旧到下次触碰）。
        const upstreamShots = lkgrpNumbering.baseByNode.get(node.id) ?? 0;
        const upStats = upstreamChainStats();
        const upSig = `${upStats.count}|${upStats.duration}|${upStats.muted}`;
        if (upstreamShots !== lastUpstreamShots || upChanged || upSig !== lastUpstreamSig) {
            lastUpstreamShots = upstreamShots;
            lastUpstreamSig = upSig;
            render();
        }
    }, 2500);

    // 本轮高亮重置：工作流成功跑完一轮 = 新一轮起点（基线重取 + 重渲染）。
    // 多面板各挂各的监听，各自重置自身基线；error/interrupt 不重置（本轮
    // 修改提示保留到真正成功为止）。
    const onRunSuccess = () => { setRoundBaseline(); render(); };
    api.addEventListener("execution_success", onRunSuccess);

    return {
        onAdded() {
            setTimeout(() => { ensureWidget(); fit(); }, 0);
        },
        onConfigure() {
            restoring = true;
            restoreEpoch += 1;
            epochAtRestoreStart = restoreEpoch;
            setTimeout(() => tryRestore(), 0);
        },
        onGraphConfigured() {
            restoring = true;
            restoreEpoch += 1;
            epochAtRestoreStart = restoreEpoch;
            setTimeout(() => tryRestore(), 0);
        },
        onRemoved() {
            clearInterval(watchdog);
            if (syncTimer) clearTimeout(syncTimer);
            closeEditor();
            lkmtxClosePreview(); // 预览单例的 Esc 捕获监听随节点移除一并清掉（R1 深审）
            lkmtxPanelApi.delete(node);
            document.removeEventListener("paste", handlePasteImage, true);
            api.removeEventListener("execution_success", onRunSuccess);
        },
        onSerialize(serializedNode) {
            syncMatrixJson();
            if (restoring) return; // 恢复窗口保存：不把半初始化状态写进文件
            serializedNode.properties = serializedNode.properties || {};
            serializedNode.properties[MATRIX_STATE_KEY] = snapshot();
        },
    };
}


// ── 文档导入分镜面板 v2（LKH3DocImport）────────────────────────────────────
// 格式性文档（md/txt/docx）→ 矩阵分镜台 rows + Composer 外壳。
// 队列永不写面板（execute 纯 passthrough）——一切写入都是显式点击。
// 导入语义（2026-11-23 用户定案）：**导入即结果**——文档为唯一权威，行数
// = 文档块数，prompt/时长/外壳以文档覆盖，台面现有行的媒体/LoRA/静音旗
// 随导入清除；安全装置 = 一句人话确认（行数变化/删除范围/资产清除/换束）。
// 原三态对账/主权账本机制退役；import_state 降级为「上次导入记录」（来源/
// 时间/目标绑定，供状态行显示与 execute 外壳透传）。

const DOC_STATE_KEY = "gh_h3_doc_import_state";
const DOC_PANEL_WIDTH = 460;
const DOC_PARSE_ROUTE = "/lk/minimax_h3/doc_import/parse";
const DOC_TEMPLATE_ROUTE = "/lk/minimax_h3/doc_import/template";
const DOC_TEMPLATE_FILENAME = "LK3_script_template.md";
const DOC_SKILL_ROUTE = "/lk/minimax_h3/doc_import/skill";
const DOC_SKILL_FILENAME = "lk3-script-doc.zip";
const DOC_MAX_BYTES = 8 * 1024 * 1024;
let lkdocStyleInstalled = false;

function ensureDocImportPanelStyle() {
    if (lkdocStyleInstalled || typeof document === "undefined") return;
    const style = document.createElement("style");
    style.textContent = `
      .lkdoc-root{display:flex;flex-direction:column;gap:6px;padding:2px 2px 6px;font:12px/1.4 Arial,sans-serif;color:#e1e9ef;box-sizing:border-box;width:100%}
      .lkdoc-head{display:flex;align-items:center;gap:8px;padding:5px 8px;border:1px solid #2e6f86;border-radius:8px;background:#1a2938}
      .lkdoc-title{font-size:12px;font-weight:bold;color:#7fe3ef;white-space:nowrap}
      .lkdoc-status{font-size:10px;color:#7f93a4;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
      .lkdoc-status.lkdoc-ok{color:#7fd8a0}
      .lkdoc-status.lkdoc-warn{color:#ffd75e}
      .lkdoc-status.lkdoc-err{color:#ff8f8f}
      .lkdoc-row{display:flex;align-items:center;gap:6px;flex-wrap:wrap;padding:0 2px}
      .lkdoc-btn{border:1px solid #35526a;border-radius:6px;background:#12202c;color:#9fc6d4;padding:3px 10px;cursor:pointer;font-size:11px;white-space:nowrap}
      .lkdoc-btn:hover{border-color:#18bdd3;color:#dff4f7}
      .lkdoc-btn:disabled{opacity:.4;cursor:default}
      .lkdoc-btn.lkdoc-primary{border-color:#18bdd3;background:#12282f;color:#7fe3ef;font-weight:bold}
      .lkdoc-btn.lkdoc-danger{border-color:#c9a227;background:#2c2a16;color:#ffd75e}
      .lkdoc-file{font-size:10px;color:#c6d4de;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:200px}
      .lkdoc-label{font-size:10px;color:#7f93a4;white-space:nowrap}
      .lkdoc-select{background:#12202c;color:#dbe8f1;border:1px solid #354b5d;border-radius:4px;font:11px Arial,sans-serif;padding:2px 4px;height:24px;flex:1 1 auto;min-width:0;-webkit-appearance:none;appearance:none}
      .lkmtx-mchip{display:inline-flex;align-items:center;gap:4px}
      .lkmtx-chipimg{width:40px;height:28px;object-fit:cover;border-radius:3px;display:block;cursor:pointer;border:1px solid #3a5363}
      .lkmtx-chipname{cursor:pointer;color:#c6d4de}
      .lkmtx-chipname:hover{color:#dff4f7}
      .lkmtx-x2{border:0;background:transparent;color:#ffb0b0;cursor:pointer;font-size:11px;padding:0 2px}
      .lkmtx-x2:hover{color:#ff6b6b}
      .lkmtx-pv{position:fixed;inset:0;z-index:100010;background:rgba(0,0,0,.7);display:flex;align-items:center;justify-content:center}
      .lkmtx-pvbox{background:#0f1a24;border:1px solid #18bdd3;border-radius:10px;padding:14px;max-width:82vw;max-height:86vh;display:flex;flex-direction:column;gap:10px;box-shadow:0 6px 22px rgba(0,0,0,.6)}
      .lkmtx-pvhead{display:flex;align-items:center;gap:10px;color:#7fe3ef;font-size:12px}
      .lkmtx-pvbox video,.lkmtx-pvbox img{max-width:76vw;max-height:70vh;border-radius:6px;background:#142230}
      .lkmtx-pvbox audio{width:520px;max-width:76vw}
      .lkdoc-diag{border:1px solid #35526a;border-radius:6px;background:#142230;font-size:10px;line-height:1.5;padding:5px 8px;max-height:96px;overflow:auto}
      .lkdoc-diag .lkdoc-err{color:#ff8f8f}
      .lkdoc-diag .lkdoc-warn{color:#ffd75e}
      .lkdoc-preview{border:1px solid #2c4356;border-radius:6px;background:#142230;font-size:10px;line-height:1.5;max-height:150px;overflow:auto;padding:4px 8px}
      .lkdoc-preview .lkdoc-prow{display:flex;gap:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
      .lkdoc-preview .lkdoc-pno{color:#7fe3ef;flex:0 0 34px}
      .lkdoc-preview .lkdoc-pdur{color:#9fc6d4;flex:0 0 30px}
      .lkdoc-preview .lkdoc-ptext{color:#c6d4de;overflow:hidden;text-overflow:ellipsis}
      .lkdoc-note{font-size:10px;color:#52616d;line-height:1.35;padding:0 2px}
    `;
    document.head.appendChild(style);
    lkdocStyleInstalled = true;
}

async function lkdocSha256Hex(buf) {
    try {
        if (typeof crypto !== "undefined" && crypto?.subtle) {
            const digest = await crypto.subtle.digest("SHA-256", buf);
            return [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, "0")).join("");
        }
    } catch { /* 非安全上下文回落 */ }
    // 回落：djb2 双滚（仅用于「来源是否变化」的相等比对，非安全用途）。
    const bytes = new Uint8Array(buf);
    let h1 = 5381, h2 = 52711;
    for (let i = 0; i < bytes.length; i++) {
        h1 = ((h1 * 33) + bytes[i]) >>> 0;
        h2 = ((h2 * 31) + bytes[i]) >>> 0;
    }
    return "djb2-" + h1.toString(16) + "-" + h2.toString(16);
}

// 文档字段组指纹（与后端 _row_fingerprint 同口径：round→钳 1..15→回落 5；
// 单一事实源 = long_video MIN/MAX_DURATION，后端 doc_import 已同步引用）。
const lkdocNormRow = (row) => ({
    prompt: String(row?.prompt || ""),
    duration: (() => {
        // 缺省/空串回落 5（R2：Number("")=0 曾被钳成 1，与后端 DUR_DEFAULT=5 分叉）
        const raw = row?.duration;
        const numeric = (raw === "" || raw == null) ? NaN : Math.round(Number(raw));
        return Number.isFinite(numeric) ? Math.max(1, Math.min(15, numeric)) : 5;
    })(),
});
// 透明行判定 = 后端参与门同口径（loras 不计）。
const lkdocHasContent = (shot) => Boolean(
    String(shot?.prompt || "").trim() || (shot?.images || []).length ||
    (shot?.videos || []).length || (shot?.audios || []).length ||
    shot?.first_frame || shot?.last_frame);

function createDocImportPanel(node, nodeData) {
    ensureDocImportPanelStyle();
    const findStateWidget = () => (node.widgets || []).find(w => w.name === "import_state");
    const findClearRefsWidget = () => (node.widgets || []).find(w => w.name === "clear_refs");

    let ledger = null;          // 上次导入记录 {version, source{name,sha}, target{matrix_id,composer_id}, row_count, baseline_shell, imported_at}
    let parsed = null;          // 最近一次解析的 canonical（含 diagnostics/shots/shell_text）
    let parsedSource = null;    // {name, sha}
    let status = t("Not imported");
    let statusTone = "idle";    // idle | ok | warn | err
    let targetMatrixId = null;
    let targetComposerId = null;
    let restoring = false;
    let rootEl = null;
    let panelWidget = null;

    const installFlushHook = () => {
        const w = findStateWidget();
        if (!w || w._lkdocFlushHook) return;
        w._lkdocFlushHook = true;
        // 队列时刻强制 flush（账本只在导入动作里变，这里是兜底闭环）。
        w.serializeValue = () => { syncLedger(); return w.value; };
    };

    const parseLedgerState = (strict) => {
        let raw = node.properties?.[DOC_STATE_KEY];
        const w = findStateWidget();
        if ((!raw || !strict) && w?.value) {
            try { raw = JSON.parse(w.value); } catch { raw = null; }
        }
        let obj = null;
        try { obj = typeof raw === "string" ? JSON.parse(raw) : raw; } catch { obj = null; }
        ledger = (obj && typeof obj === "object" && obj.version === 1 && obj.target) ? obj : null;
        return ledger != null;
    };
    const syncLedger = () => {
        const payload = ledger ? JSON.stringify(ledger) : "";
        const w = findStateWidget();
        if (w) w.value = payload;
        node.properties = node.properties || {};
        if (ledger) node.properties[DOC_STATE_KEY] = JSON.parse(payload);
        else delete node.properties[DOC_STATE_KEY];
    };

    const graphNodes = () => (app.graph && (app.graph._nodes || [])) || [];
    const findNodeById = (id) => graphNodes().find(n => String(n.id) === String(id)) || null;
    const matrixCandidates = () => graphNodes().filter(n => n.type === "LKH3ShotMatrix");
    const composerCandidates = () => graphNodes().filter(n => n.type === "LKH3Composer");

    // 绑定线目标：doc_bind 输出槽（可能多条连线）指向的矩阵台。线只在
    // 「导入」按下时解析——它是绑定声明，不是队列数据。
    const wiredMatrixIdFor = (owner) => {
        const slot = (owner.outputs || []).find(o => o.name === "doc_bind");
        if (!slot) return null;
        const linkIds = slot.link != null ? [slot.link] : (slot.links || []);
        for (const lid of linkIds) {
            const links = app.graph.links;
            const link = typeof links.get === "function" ? links.get(lid) : links[lid];
            const dst = link ? app.graph.getNodeById(link.target_id) : null;
            if (dst && dst.type === "LKH3ShotMatrix") return dst.id;
        }
        return null;
    };
    // 目标解析：绑定线优先，无连线回落下拉/账本值。
    const effMatrixId = () => wiredMatrixIdFor(node) ?? targetMatrixId;

    // 目标自愈（2026-11-22 实机）：node id 是画布局部身份——工作流复制到新画布
    // 后全部重排，账本/下拉记忆的旧 id 在新图上不存在；下拉显示自愈到唯一候选
    // （renderSelect 不选中时浏览器默认显示首项），动作解析却仍用旧 id →
    // 「目标矩阵分镜台已不存在」。规则：记忆 id 在当前图上活着 → 原样用；
    // 不存在/未记忆而画布恰有一台该类型节点 → 采纳并回写（与下拉显示自愈同
    // 一哲学：单候选无歧义；账本 target 一并重指——粘贴场景的账本对粘贴出的
    // 节点内容仍然成立，重指后的 target.matrix_id 还经 serialize flush 喂给
    // 后端队列的 doc_bind 绑定标记，跨画布粘贴后绑定保持真实）；多候选 →
    // null（不猜，要求在下拉显式重选）。
    // 纯探针（R2-N2）：与 resolveTargetId 同规则但不改任何状态——读上下文
    // （对手扫描/使能判定外的只读消费）一律用本函数，杜绝「扫描即改账本」的
    // 隐式状态通道。null 入参 → null（探针不凭空采纳）。
    const probeTargetId = (kind, storedId) => {
        if (storedId == null) return null;
        const candidates = kind === "matrix" ? matrixCandidates() : composerCandidates();
        if (candidates.some(n => String(n.id) === String(storedId))) return storedId;
        return candidates.length === 1 ? String(candidates[0].id) : null;
    };
    const resolveTargetId = (kind, storedId) => {
        const healed = probeTargetId(kind, storedId);
        if (healed == null || healed === String(storedId)) return healed;
        if (kind === "matrix") targetMatrixId = healed; else targetComposerId = healed;
        if (ledger?.target) {
            ledger.target[kind === "matrix" ? "matrix_id" : "composer_id"] = healed;
            syncLedger();
        }
        console.info(`[MiniMax H3 Integration] doc import: target healed (old canvas id ${storedId} -> current canvas #${healed}), ledger target re-pointed`);
        return healed;
    };

    const readMatrixRows = (matrixId) => {
        const target = findNodeById(matrixId);
        if (!target) return { rows: null, reason: t("Target matrix storyboard no longer exists (deleted from canvas?)") };
        const panelApi = lkmtxPanelApi.get(target);
        if (panelApi && typeof panelApi.getShots === "function") return { rows: panelApi.getShots() };
        const w = (target.widgets || []).find(x => x.name === "matrix_json");
        if (w && w.value) {
            try {
                const obj = JSON.parse(w.value);
                if (Array.isArray(obj?.shots)) return { rows: obj.shots };
            } catch { /* 落到失败 */ }
        }
        return { rows: null, reason: t("Matrix panel unreachable (node not rendered)") };
    };

    const writeMatrixRows = (matrixNode, rows) => {
        const panelApi = lkmtxPanelApi.get(matrixNode);
        if (panelApi && typeof panelApi.setShots === "function" && panelApi.setShots(rows)) return true;
        // 兜底（面板不可达时）：widget + properties 镜像直写，并**立即触发该节点
        // 的恢复路径采纳新状态**（onConfigure → 面板 tryRestore → parseMatrixState
        // 从 properties 归一化 + 重渲染）——没有这步，面板闭包会与 widget 分叉，
        // 下一次面板编辑会把导入数据静默覆盖回去（实机冒烟抓到的数据丢失面）。
        const w = (matrixNode.widgets || []).find(x => x.name === "matrix_json");
        if (!w) return false;
        w.value = JSON.stringify({ shots: rows });
        matrixNode.properties = matrixNode.properties || {};
        matrixNode.properties[MATRIX_STATE_KEY] = { shots: rows };
        console.warn("[MiniMax H3 Integration] doc import: matrix panel API unreachable, fell back to direct widget write and triggered panel restore adoption");
        try { matrixNode.onConfigure?.(matrixNode.serialize?.()); } catch { /* 恢复路径可选 */ }
        return true;
    };

    const setStatus = (text, tone = "idle") => { status = text; statusTone = tone; };

    const handleFile = async (file) => {
        if (!file) return;
        if (file.size > DOC_MAX_BYTES) {
            setStatus(`${t("Document exceeds the")} ${DOC_MAX_BYTES / 1024 / 1024}MB ${t("size limit")}`, "err");
            render();
            return;
        }
        setStatus(t("Parsing…"));
        render();
        try {
            const buf = await file.arrayBuffer();
            const bytes = new Uint8Array(buf);
            let bin = "";
            for (let i = 0; i < bytes.length; i += 0x8000) {
                bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
            }
            const sha = await lkdocSha256Hex(buf);
            const resp = await api.fetchApi(DOC_PARSE_ROUTE, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ name: file.name, b64: btoa(bin) }),
            });
            const data = await resp.json();
            if (!data?.ok) {
                parsed = null; parsedSource = null;
                setStatus(data?.error || t("Parse failed"), "err");
                render();
                return;
            }
            parsed = data.canonical;
            parsedSource = { name: file.name, sha };
            const errs = (parsed.diagnostics || []).filter(d => d.severity === "error").length;
            const warns = (parsed.diagnostics || []).filter(d => d.severity === "warning").length;
            setStatus(`${t("Parsed")} ${file.name}: ${parsed.shots.length} ${t("blocks")}`
                + (errs ? ` · ${errs} ${t("errors")}` : "") + (warns ? ` · ${warns} ${t("warnings")}` : errs + warns ? "" : ` · ${t("validation clean")}`),
                errs ? "err" : warns ? "warn" : "ok");
            render();
        } catch (err) {
            setStatus(t("Parse request failed: ") + err, "err");
            render();
        }
    };

    const verifyWritten = (matrixId, incomingRows, expectedShell, expectComposer) => {
        // 写后即自动审查：回读目标逐字核对（导入即结果 = 全部位置都是文档位）。
        // 对不上不落账——调用方回滚矩阵行，台面保持导入前状态。
        const read = readMatrixRows(matrixId);
        const rows = (read.rows || []).map(lkdocNormRow);
        const bad = [];
        if (rows.length !== incomingRows.length) bad.push(`${t("row count")} ${rows.length}≠${incomingRows.length}`);
        incomingRows.forEach((raw, i) => {
            // 来料也过同一把归一尺（R1 深审：raw 20s 被面板钳成 15 后，拿
            // 原值 20 比对读值 15 = 永久假失败）。
            const inc = lkdocNormRow(raw);
            const cur = rows[i];
            if (!cur || cur.prompt !== inc.prompt || cur.duration !== inc.duration) bad.push(i + 1);
        });
        let composerOk = true;
        if (expectComposer) {
            const cNode = findNodeById(targetComposerId);
            const w = cNode ? (cNode.widgets || []).find(x => x.name === "film_prompt") : null;
            composerOk = !!w && w.value === expectedShell;
        }
        return { ok: bad.length === 0 && composerOk, bad, composerOk };
    };

    // 导入记录（原主权账本降级）：只承载状态行显示、execute 外壳透传与
    // 目标绑定记忆——不再参与任何导入判定。
    const buildLedger = (matrixId, shellText) => ({
        version: 1,
        source: parsedSource,
        target: { matrix_id: matrixId, composer_id: targetComposerId },
        row_count: parsed.shots.length,
        baseline_shell: shellText,
        imported_at: new Date().toISOString(),
    });

    const composerPromptWidget = () => {
        if (targetComposerId == null) return null;
        const cNode = findNodeById(targetComposerId);
        return cNode ? ((cNode.widgets || []).find(x => x.name === "film_prompt") || null) : null;
    };

    const writeComposerShell = (shellText) => {
        const w = composerPromptWidget();
        if (!w) return false;
        w.value = shellText;
        try { w.callback?.(shellText); } catch { /* 回调可选 */ }
        return true;
    };

    let actionBusy = false;
    const runImport = async () => {
        if (!parsed) { setStatus(t("Select and parse a document first"), "warn"); render(); return; }
        const errs = (parsed.diagnostics || []).filter(d => d.severity === "error");
        if (errs.length) { setStatus(`${t("There are")} ${errs.length} ${t("error-level diagnostics (see the list below); fix the document before importing")}`, "err"); render(); return; }
        // 动作开始时定死目标：绑定线优先，无连线回落下拉/账本值——再过目标
        // 自愈（复制工作流到新画布后 id 全部重排，账本记忆的 id 多半已不存在）。
        let matrixId = effMatrixId();
        if (matrixId != null) matrixId = resolveTargetId("matrix", matrixId);
        if (matrixId == null) {
            setStatus(matrixCandidates().length > 1
                ? `${t("The remembered target board (#")}${effMatrixId() ?? "?"}${t(") no longer exists and the canvas has multiple matrix boards — re-pick in the dropdown below")}`
                : t("Bind a target matrix storyboard first: connect the \u201cbind matrix board\u201d wire, or pick in the dropdown below"), "warn");
            render();
            return;
        }
        if (targetComposerId != null) {
            targetComposerId = resolveTargetId("composer", targetComposerId) ?? targetComposerId;
        }
        const incomingRows = parsed.shots.map(s => ({ prompt: s.prompt, duration: s.duration }));
        if (!incomingRows.length) {
            // 0 块文档 = 确认框也无从警示的静默清场——直接拒。
            setStatus(t("Document has no valid shot blocks — import refused (to clear the board, delete rows manually)"), "err");
            render();
            return;
        }
        // 面板不可达 ≠ 空台：按空台走会跳过确认直接清场——必须中止。
        const curRead = readMatrixRows(matrixId);
        if (!curRead || curRead.rows == null) {
            setStatus(curRead?.reason || t("Matrix panel unreachable — import aborted"), "err");
            render();
            return;
        }
        const curRows = curRead.rows;
        const matrixNode = findNodeById(matrixId);
        if (!matrixNode) { setStatus(t("Target matrix storyboard no longer exists"), "err"); render(); return; }
        const shellText = parsed.shell_text || "";
        const composerWidget = composerPromptWidget();
        const composerGone = targetComposerId != null && !composerWidget
            && !findNodeById(targetComposerId);
        // 差异摘要（确认框给人看的汇总，不是主权判定——导入即结果，摘要
        // 只回答「我即将丢什么」）。
        const common = Math.min(curRows.length, incomingRows.length);
        let changed = 0;
        for (let i = 0; i < common; i++) {
            const a = lkdocNormRow(curRows[i]), b = lkdocNormRow(incomingRows[i]);
            if (a.prompt !== b.prompt || a.duration !== b.duration) changed += 1;
        }
        // 「清空分镜参考」开关（2026-11-23 用户追加）：是（默认）= 文档为准
        // 整台覆盖；否 = 同序号行保留参考资产（修订同一部片免重传参考）。
        // 全新脚本务必保持默认——否则旧片参考会错挂新片前 N 行污染条件化。
        const clearRefs = findClearRefsWidget()?.value !== false;
        const hasAsset = (r) => r && ((r.images || []).length || (r.videos || []).length
            || (r.audios || []).length || r.first_frame || r.last_frame
            || (Array.isArray(r.loras) && r.loras.length) || r.muted || r.audio_mode);
        const hasAssets = curRows.some(hasAsset);
        const carryCount = clearRefs ? 0 : curRows.slice(0, common).filter(hasAsset).length;
        // 外壳世代判定（2026-11-28 全 miss 定案）：外壳拼接进【每个镜头】的
        // 提示词并进缓存键——外壳一变 = 全片换代重采，与镜头级橙框高亮无关。
        // 导入确认必须把这个后果说到明处（用户曾被「个别镜橙框」误导）。
        const curShell = composerWidget != null ? String(composerWidget.value ?? "") : null;
        const shellChanged = curShell != null && curShell !== shellText; // 空壳也算变更（R1-C D1：空壳是最大的外壳变更——覆写为空串同样全片换代，必须给 ⚠⚠）
        const shellClip = (s) => (s.length > 60 ? s.slice(0, 60) + "…" : s);
        // 总时长补位（2026-12-02 定案：范本不再教总表，人看总长改由确认框给）。
        const totalDur = incomingRows.reduce((a, r) => a + (Math.round(Number(r.duration)) || 0), 0);
        const lines = [`${t("Will import: current")} ${curRows.length} ${t("shots -> document")} ${incomingRows.length} ${t("shots · total duration")} ${totalDur}s (${t("document wins")})`];
        if (shellChanged) {
            lines.push(`${t("⚠⚠ Shell changed — after import the WHOLE FILM resamples (the shell is spliced into every shot's prompt and into cache keys, ")
                + t("shots without an orange frame in the matrix resample too). To change only individual shots = change the document's shell section back to match the current one.")}`);
            lines.push(`   ${t("Current shell")} (${curShell.length} ${t("chars")}): ${shellClip(curShell)}`);
            lines.push(`   ${t("Document shell")} (${shellText.length} ${t("chars")}): ${shellClip(shellText)}`);
        }
        if (changed) lines.push(`${t("Of these")} ${changed} ${t("shots' content will update (orange frame highlight)")}`);
        if (curRows.length > incomingRows.length) lines.push(`${t("Shots")} ${incomingRows.length + 1}-${curRows.length} ${t("will be deleted")}`
            + (clearRefs ? "" : t(" (their refs go away with the rows)")));
        if (clearRefs) {
            if (hasAssets) lines.push(t("⚠ Existing rows' reference media / LoRAs / mute marks will be cleared too"));
        } else if (carryCount) {
            lines.push(`${t("Reference media / LoRAs / mute kept by same row number (")} ${carryCount} ${t("rows carry assets")})`);
        }
        if (composerWidget != null && String(composerWidget.value ?? "") !== shellText) {
            lines.push(t("Composer film-wide prompt will be replaced by the document shell") + (shellChanged ? t(" (see the warning above)") : ""));
        }
        if (!shellChanged && composerWidget != null && shellText) {
            lines.push(t("Shell matches current — cache generations unaffected by the shell"));
        }
        if (composerGone) lines.push(t("⚠ The wired composer node no longer exists — shell write skipped"));
        // 多导入节点同目标：后导入者直接覆盖前者的结果——显式提醒一句。
        // 对手的记忆 id 用【纯探针】解析（R2-N1/N2）：从未绑定的对手不是对手
        // （resolveTargetId(undefined) 曾采纳唯一候选 → 误报），有绑定的死 id
        // 探针同样自愈，但扫描零副作用。
        const rivals = graphNodes().filter(n => n.type === "LKH3DocImport" && String(n.id) !== String(node.id))
            .filter(n => {
                try {
                    const wire = wiredMatrixIdFor(n);
                    const raw = (n.properties || {})[DOC_STATE_KEY];
                    const obj = (raw && typeof raw === "object") ? raw : null;
                    const stored = wire ?? obj?.target?.matrix_id;
                    if (stored == null) return false; // 从未绑定：不是对手
                    const rid = probeTargetId("matrix", stored);
                    return rid != null && String(rid) === String(matrixId);
                } catch { return false; }
            });
        if (rivals.length) {
            lines.push(`${t("⚠ Another")} ${rivals.length} ${t("doc-import node(s) also bind this matrix board")} `
                + `(${rivals.map(r => "#" + r.id).join(", ")}) — ${t("the later import overwrites the earlier one")}`);
        }
        if (incomingRows.length !== curRows.length) {
            lines.push(`⚠ ${t("Shot row count")} ${curRows.length} → ${incomingRows.length}`
                + ` (${t("change -> segment_count changes -> the whole film re-bundles and fully resamples")})`);
        }
        // 台面有内容才确认；空台首导免确认（没有可失去的东西）。
        if (curRows.some(lkdocHasContent)) {
            if (!confirm(lines.join("\n") + `\n\n${t("Confirm import?")}`)) { render(); return; }
        }
        // 写前快照：写后核对失败回滚矩阵行（写先于核，失败不能留半提交态）。
        const rowsSnapshot = curRows.map(r => ({ ...r }));
        const rowsOut = incomingRows.map((r, i) => {
            const base = { prompt: r.prompt, duration: r.duration,
                refs_mode: "main" }; // 与面板「＋添加分镜」defaultShot 对齐（新行跟随主镜）
            if (!clearRefs && i < curRows.length) {
                const old = curRows[i];
                if (old) {
                    // 同序号保留资产：媒体/首尾帧/LoRA/音频模式/静音随身带走；
                    // 参考模式原样保持（不改用户的跟随结构）。
                    base.images = old.images || [];
                    base.videos = old.videos || [];
                    base.audios = old.audios || [];
                    base.first_frame = old.first_frame || "";
                    base.last_frame = old.last_frame || "";
                    base.loras = old.loras || [];
                    base.audio_mode = old.audio_mode || "";
                    base.muted = !!old.muted;
                    base.refs_mode = ["main", "prev", "own"].includes(old.refs_mode)
                        ? old.refs_mode
                        : (old.inherit_refs === true ? "prev" : "own");
                }
            }
            return base;
        });
        if (!writeMatrixRows(matrixNode, rowsOut)) {
            setStatus(t("Matrix board write failed"), "err");
            render();
            return;
        }
        // 外壳：导入即结果——绑定了编排就以文档外壳覆盖（导入前摘要已提示）。
        const shellWritten = (targetComposerId != null && composerWidget != null)
            && writeComposerShell(shellText);
        const expectedShell = shellWritten ? shellText : String(composerWidget?.value ?? "");
        const expectComposer = shellWritten && targetComposerId != null;
        const verify = verifyWritten(matrixId, incomingRows, expectedShell, expectComposer);
        if (!verify.ok) {
            try { writeMatrixRows(matrixNode, rowsSnapshot); } catch { /* 回滚尽力而为 */ }
            setStatus(`${t("Post-import verification mismatch (")}${verify.bad.join(", ")}${verify.composerOk ? "" : " · " + t("shell")}${t(") — matrix rows rolled back")}`, "err");
            render();
            return;
        }
        ledger = buildLedger(matrixId, shellText);
        syncLedger();
        setStatus(`${t("Imported:")} ${incomingRows.length} ${t("blocks verified verbatim")}`
            + (targetComposerId != null && !composerGone && !shellWritten ? " · " + t("shell not written") : ""), "ok");
        render();
    };

    const runAction = async () => {
        // busy 守卫：await 窗口内二次点击会叠加确认弹窗——直接拒绝重入。
        if (actionBusy) return;
        actionBusy = true;
        try {
            await runImport();
        } finally {
            actionBusy = false;
        }
    };
    const el = (tag, cls, text) => {
        const e = document.createElement(tag);
        if (cls) e.className = cls;
        if (text !== undefined) e.textContent = text;
        return e;
    };

    const diagForBlock = (index) => (parsed?.diagnostics || []).filter(d => d.block === index);

    const renderDiagnostics = (root) => {
        const diags = parsed?.diagnostics || [];
        if (!diags.length) return;
        const box = el("div", "lkdoc-diag");
        diags.forEach(d => {
            const row = el("div", "lkdoc-" + d.severity);
            row.textContent = (d.severity === "error" ? "✗ " : "⚠ ")
                + (d.block ? `${t("Shot block")} ${d.block}: ` : "") + d.message;
            box.appendChild(row);
        });
        root.appendChild(box);
    };

    const renderPreview = (root) => {
        if (!parsed?.shots?.length) return;
        const box = el("div", "lkdoc-preview");
        parsed.shots.forEach(s => {
            const row = el("div", "lkdoc-prow");
            row.appendChild(el("span", "lkdoc-pno", `${t("Block")} ${s.index}`));
            row.appendChild(el("span", "lkdoc-pdur", `${s.duration}s`));
            const diag = diagForBlock(s.index);
            const text = el("span", "lkdoc-ptext",
                (diag.some(d => d.severity === "error") ? "✗ " : diag.length ? "⚠ " : "")
                + String(s.prompt || "").split("\n")[0]);
            text.title = String(s.prompt || "");
            row.appendChild(text);
            box.appendChild(row);
        });
        root.appendChild(box);
    };

    const renderSelect = (root, label, candidates, selectedId, onPick) => {
        root.appendChild(el("span", "lkdoc-label", label));
        const select = document.createElement("select");
        select.className = "lkdoc-select";
        if (!candidates.length) {
            const opt = document.createElement("option");
            opt.textContent = t("(not on canvas)");
            opt.value = "";
            select.appendChild(opt);
            select.disabled = true;
        } else {
            const none = document.createElement("option");
            none.textContent = candidates.length === 1 ? "" : t("(please select)");
            none.value = "";
            if (selectedId == null) select.appendChild(none);
            candidates.forEach(c => {
                const opt = document.createElement("option");
                opt.value = String(c.id);
                opt.textContent = `#${c.id} ${String(c.title || "").slice(0, 16)}`;
                select.appendChild(opt);
            });
            if (selectedId != null && candidates.some(c => String(c.id) === String(selectedId))) {
                select.value = String(selectedId);
            } else if (candidates.length === 1) {
                select.value = String(candidates[0].id);
                // 自动选中也要收敛状态：无论旧目标是空还是死节点（R1 深审：
                // 旧实现 selectedId != null 时不收敛——select 显示 #X 而内部
                // id 仍指死节点），统一 onPick（死 id 自愈哲学同 resolveTargetId）。
                onPick(candidates[0].id);
            } else {
                select.insertBefore(none, select.firstChild);
                select.value = "";
                if (selectedId != null) onPick(null); // 旧目标失效 → 显式回空
            }
            select.addEventListener("change", () => {
                onPick(select.value === "" ? null : Number(select.value));
                render();
            });
        }
        root.appendChild(select);
        return select;
    };

    const estimateHeight = () => {
        // 节点外壳开销必须计入：标题 26 + 2 个输出插槽 40 ≈ 66（import_state
        // 是 hidden widget 不占高；重启后 parsed 为 null，固定块不得依赖它）。
        // DOM 固定内容 = 头 30 / 选文档 28 / 矩阵行 28 / 编排行 28 / 动作 30 /
        // 说明 40（两行）/ padding 8 / flex gaps 30。
        // 动态块封顶自身 max-height（诊断 96 / 预览 150）。
        let h = 66 + 30 + 28 + 28 + 28 + 30 + 40 + 8 + 30;
        if (parsed?.diagnostics?.length) h += Math.min(96, 24 + parsed.diagnostics.length * 15);
        if (parsed?.shots?.length) h += Math.min(150, 24 + Math.min(parsed.shots.length, 9) * 15);
        return Math.min(760, h + 12);
    };

    const fit = () => {
        if (!node.graph) return;
        requestAnimationFrame(() => {
            if (!node.graph) return;
            try {
                node.setSize?.([DOC_PANEL_WIDTH, estimateHeight() + 8]);
                app.graph.setDirtyCanvas?.(true, true);
            } catch { /* 未入图阶段静默 */ }
        });
    };

    const render = () => {
        if (!rootEl) return;
        rootEl.replaceChildren();

        const head = el("div", "lkdoc-head");
        head.appendChild(el("span", "lkdoc-title", t("Document import shots")));
        const statusEl = el("span", "lkdoc-status" + (statusTone !== "idle" ? ` lkdoc-${statusTone}` : ""), status);
        statusEl.title = status;
        head.appendChild(statusEl);
        rootEl.appendChild(head);

        const fileRow = el("div", "lkdoc-row");
        const fileInput = document.createElement("input");
        fileInput.type = "file";
        fileInput.accept = ".md,.markdown,.txt,.docx";
        fileInput.style.display = "none";
        fileInput.addEventListener("change", () => {
            const file = fileInput.files?.[0];
            fileInput.value = ""; // 允许重复选同一文件
            handleFile(file);
        });
        const pickBtn = el("button", "lkdoc-btn", parsedSource ? t("Change document") : t("Select document"));
        pickBtn.addEventListener("click", () => fileInput.click());
        fileRow.appendChild(pickBtn);
        fileRow.appendChild(fileInput);
        // 附件下载助手（范本/技能包共用）：后端每请求现读/现建，产物恒与源
        // 同步；blob 中转保证中文另存名不依赖 Content-Disposition 实现。
        const downloadAttachment = async (btn, route, filename, okMsg) => {
            btn.disabled = true;
            try {
                const resp = await api.fetchApi(route);
                if (!resp.ok) throw new Error("HTTP " + resp.status);
                const blob = await resp.blob();
                const url = URL.createObjectURL(blob);
                const a = document.createElement("a");
                a.href = url;
                a.download = filename;
                document.body.appendChild(a);
                a.click();
                a.remove();
                setTimeout(() => URL.revokeObjectURL(url), 5000);
                setStatus(okMsg, "ok");
            } catch (err) {
                setStatus(t("Download failed (restart ComfyUI so the backend is ready, then retry): ") + err, "err");
            } finally {
                btn.disabled = false;
                render();
            }
        };
        // 范本：本身就是一份零 error 可直接导入的文档，头部说明节教改法。
        const tplBtn = el("button", "lkdoc-btn", t("Template"));
        tplBtn.title = t("Download the script template: it is itself a zero-error document you can import directly; the header notes section teaches how to edit it (the notes section is ignored on import)");
        tplBtn.addEventListener("click", () => downloadAttachment(tplBtn,
            DOC_TEMPLATE_ROUTE, DOC_TEMPLATE_FILENAME,
            t("Template downloaded: replace the intro/shell/shot blocks and it's ready to import")));
        fileRow.appendChild(tplBtn);
        // 技能包：装进豆包/千问等 AI 助手，让它按范本规范写台本。
        const skillBtn = el("button", "lkdoc-btn", t("Skill pack"));
        skillBtn.title = t("Download the script skill pack (zip): install into Doubao/Qianwen-style AI assistants so they write scripts to spec; on platforms that can't install skills, paste the bundled SKILL.md text as the preamble");
        skillBtn.addEventListener("click", () => downloadAttachment(skillBtn,
            DOC_SKILL_ROUTE, DOC_SKILL_FILENAME,
            t("Skill pack downloaded: install it into a Doubao/Qianwen-style AI assistant to write scripts to spec")));
        fileRow.appendChild(skillBtn);
        if (parsedSource) {
            const src = el("span", "lkdoc-file", `${parsedSource.name} (${parsedSource.sha.slice(0, 8)})`);
            src.title = parsedSource.name;
            fileRow.appendChild(src);
        }
        rootEl.appendChild(fileRow);

        renderDiagnostics(rootEl);
        renderPreview(rootEl);

        const matrixRow = el("div", "lkdoc-row");
        const wiredId = wiredMatrixIdFor(node);
        if (wiredId != null) {
            // 绑定线接管矩阵台目标：下拉钉死为线所指节点（禁用）。
            matrixRow.appendChild(el("span", "lkdoc-label", t("Matrix board")));
            const sel = document.createElement("select");
            sel.className = "lkdoc-select";
            sel.disabled = true;
            sel.title = t("The target is decided by the \u201cbind matrix board\u201d wire (disconnect it to use the dropdown)");
            const opt = document.createElement("option");
            const wn = findNodeById(wiredId);
            opt.textContent = `#${wiredId} ${String(wn?.title || "").slice(0, 24)} (${t("wired")})`;
            sel.appendChild(opt);
            matrixRow.appendChild(sel);
        } else {
            renderSelect(matrixRow, t("Matrix board"), matrixCandidates(), targetMatrixId,
                // 自愈走 resolveTargetId（R2 F-2：裸 onPick 只写变量不重指账本，
                // 粘贴画布场景账本 target 恒指死 id → 目标记忆失效）
                id => { targetMatrixId = resolveTargetId("matrix", id) ?? id; });
        }
        rootEl.appendChild(matrixRow);

        const composerRow = el("div", "lkdoc-row");
        renderSelect(composerRow, t("Composer"), composerCandidates(), targetComposerId,
            id => { targetComposerId = resolveTargetId("composer", id) ?? id; });
        rootEl.appendChild(composerRow);

        const actionRow = el("div", "lkdoc-row");
        const btn = el("button", "lkdoc-btn lkdoc-primary", t("Import"));
        const hasErrors = (parsed?.diagnostics || []).some(d => d.severity === "error");
        if (!parsed) {
            btn.disabled = true;
            btn.title = t("First \u201cSelect document\u201d to parse it (parse state clears on restart — pick the file again)");
        } else if (!resolveTargetId("matrix", effMatrixId())) {
            // 使能判定也过自愈（R1-JS F-11）：死 id 是真值，跳过自愈会出现
            // 「下拉显示（画布上没有）、按钮却可点」的不一致（点了也能恢复，
            // 纯一致性）。
            btn.disabled = true;
            btn.title = t("Bind a target matrix board first: connect the \u201cbind matrix board\u201d wire, or pick in the dropdown below");
        } else if (hasErrors) {
            btn.disabled = true;
            btn.title = t("There are error-level diagnostics (see the error list); fix the document before importing");
        } else {
            btn.title = t("Import = result: the document overwrites the board as-is (a confirmation summary shows before writing)");
            btn.addEventListener("click", () => runAction());
        }
        actionRow.appendChild(btn);
        rootEl.appendChild(actionRow);

        rootEl.appendChild(el("div", "lkdoc-note",
            t("Import = result: the document overwrites the board — row count/prompts/durations/shell all follow the document")
            + t(" (a confirmation summary shows before writing). Existing rows' reference media/LoRAs/mute are cleared by default; ")
            + t("when revising the same film, switch the node's \u201cclear shot refs\u201d to No = rows keep their refs by matching number. ")
            + t("Queueing never writes the panel; every write is an explicit action here.")));
        fit();
    };

    const PANEL_WIDGET_NAME = "Document import panel";
    const ensureWidget = () => {
        const byName = (node.widgets || []).filter(w => w.name === PANEL_WIDGET_NAME);
        for (let i = byName.length - 1; i >= 1; i--) {
            const idx = node.widgets.indexOf(byName[i]);
            if (idx >= 0) node.widgets.splice(idx, 1);
        }
        const existing = byName.find(w => w._lkdocRoot);
        for (const shell of byName) {
            if (shell !== existing) {
                const idx = node.widgets.indexOf(shell);
                if (idx >= 0) node.widgets.splice(idx, 1);
            }
        }
        if (existing && existing._lkdocRoot) {
            panelWidget = existing;
            rootEl = existing._lkdocRoot;
            if (!rootEl.isConnected) {
                const container = existing.inputEl?.parentElement
                    || existing.domElement?.parentElement
                    || existing.element?.parentElement;
                if (container) container.appendChild(rootEl);
            }
            return;
        }
        rootEl = document.createElement("div");
        rootEl.className = "lkdoc-root";
        rootEl.style.width = "100%";
        rootEl.style.minWidth = "0";
        rootEl.style.maxWidth = "440px";
        panelWidget = node.addDOMWidget(PANEL_WIDGET_NAME, "lkdoc_panel", rootEl,
            { serialize: false, hideOnZoom: false });
        panelWidget.options = panelWidget.options || {};
        panelWidget.options.serialize = false;
        panelWidget.serialize = false;
        panelWidget.options.getMinHeight = () => 160;
        panelWidget.options.getHeight = () => "100%";
        panelWidget.options.minNodeSize = [DOC_PANEL_WIDTH, 0];
        panelWidget._lkdocRoot = rootEl;
        render();
    };
    ensureWidget();
    installFlushHook();

    const baseComputeSize = node.computeSize.bind(node);
    node.computeSize = function(out) {
        const measured = baseComputeSize(out);
        measured[0] = DOC_PANEL_WIDTH;
        return measured;
    };

    // 账本 → 面板态播种（R1-JS F-16：init 与 onConfigure 曾各抄一份，必漂移）。
    const seedFromLedger = () => {
        if (ledger) {
            targetMatrixId = ledger.target?.matrix_id ?? null;
            targetComposerId = ledger.target?.composer_id ?? null;
            status = `${t("Imported")} ${ledger.row_count ?? ledger.baseline_rows?.length ?? 0} ${t("blocks · source")} ${ledger.source?.name || "?"}`
                + ` (${String(ledger.source?.sha || "").slice(0, 8)}) · ${String(ledger.imported_at || "").slice(0, 10)}`;
            statusTone = "ok";
        } else {
            status = t("Not imported");
            statusTone = "idle";
        }
    };

    parseLedgerState(false);
    seedFromLedger();
    render();

    let lastTargetSig = null;
    const watchdog = setInterval(() => {
        if (restoring) return;
        const widgetAlive = (node.widgets || []).some(w => w.name === PANEL_WIDGET_NAME
            && w._lkdocRoot && w._lkdocRoot.isConnected);
        if (!widgetAlive) ensureWidget();
        installFlushHook();
        // 目标候选集变化（先加导入节点、后加矩阵台/编排的时序，或节点被删，
        // 或绑定线连上/断开）→ 重渲染：目标下拉不能停在「画布上没有」
        // ——那是选不了目标的死路；绑定线状态也要及时反映到钉死下拉。
        const sig = String(wiredMatrixIdFor(node)) + "#"
            + matrixCandidates().map(n => n.id).join(",") + "|"
            + composerCandidates().map(n => n.id).join(",");
        if (sig !== lastTargetSig) {
            lastTargetSig = sig;
            render();
        }
    }, 2500);

    return {
        onAdded() {
            setTimeout(() => { ensureWidget(); fit(); }, 0);
        },
        onConfigure() {
            restoring = true;
            setTimeout(() => {
                parseLedgerState(true);
                seedFromLedger();
                restoring = false;
                render();
            }, 0);
        },
        onRemoved() {
            clearInterval(watchdog);
        },
    };
}


// ── Schema widget 纠偏看门狗 ──────────────────────────────────────────
// 1.57.x widget-store 同步会按 schema 重建 node.widgets：重建后的 widget
// 渲染 schema 默认值，却不写回 widgets_values 数组——而数组才是队列/保存
// 时真正发往后台的值（实例：release_clip 显示 false、序列化 true，TE 热
// 重载退化就这样静默发生）。在配置/重建窗口内把 widget 显示值向序列化
// 数组对齐；窗口外绝不碰，避免对抗用户正在进行的编辑。每次纠偏都留痕。
function resyncSchemaWidgets(node, why) {
    const values = node.widgets_values;
    if (!Array.isArray(values)) return;
    let healed = 0;
    (node.widgets || []).forEach((widget, index) => {
        if (!widget || widget.serialize === false) return;
        if (widget._ghh3Shot || widget._ghh3Group || widget._ghh3Matrix) return; // 面板行由各自看门狗管理
        // 面板管理的隐藏状态 widget：值由面板双镜像实时维护，而 widgets_values
        // 数组只在 configure/save 时重算——resync 拿旧数组「纠偏」实时值会把
        // 用户刚编辑的分镜静默回退（队列发旧状态）。按名排除（group_json 此前
        // 仅靠 LKH3ShotGroup 不在 LK_TITLES 才侥幸安全）。
        if (widget.name === "matrix_json" || widget.name === "group_json"
            || widget.name === "shot_json" || widget.name === "segments_json"
            || widget.name === "import_state") return;
        // number widget 类型守卫（2026-11-20）：旧画布控件错位会把字符串残留
        // （如 model_tag 指纹 "auto-xxxxxxxx"）落进 FLOAT 槽——ComfyUI core
        // 校验直接拒队列（"无法转换为 FLOAT"），后端 _finite_clamp 兜不到。
        // 前端重置为可解析数值（NaN→0），后端把 0 钳回各控件的语义默认。
        if (widget.type === "number" && typeof widget.value !== "number") {
            const parsed = parseFloat(widget.value);
            const fixed = Number.isFinite(parsed) ? parsed : 0;
            console.warn(
                `[MiniMax H3 Integration] "${widget.name}" got a non-numeric value ${JSON.stringify(widget.value)}`
                + ` (stale widget drift from an old canvas, ${why}) — reset to ${fixed} (the backend clamps back to semantic defaults)`,
            );
            widget.value = fixed;
            healed += 1;
            return;
        }
        if (index >= values.length) return;
        const truth = values[index];
        if (truth === null || truth === undefined) return;
        if (typeof truth !== typeof widget.value) return; // 形状变更交给配置流程
        if (JSON.stringify(widget.value) === JSON.stringify(truth)) return;
        if (widget._lkSchemaResynced) return; // 单次纠偏：之后用户的合法编辑不再回退
        console.warn(
            `[MiniMax H3 Integration] "${widget.name}" display=${JSON.stringify(widget.value)} `
            + `!= serialized=${JSON.stringify(truth)} (${why}) — corrected toward the serialized value`,
        );
        widget.value = truth;
        widget._lkSchemaResynced = true;
        try { widget.callback?.(truth); } catch { /* 回调可选 */ }
        healed += 1;
    });
    if (healed) node.setDirtyCanvas?.(true, true);
}

function scheduleSchemaResync(node, why) {
    for (const delay of [0, 1000, 3000, 6000]) {
        setTimeout(() => {
            if (node.graph) resyncSchemaWidgets(node, why);
        }, delay);
    }
}

const LK_TITLES = {
    LKH3Shot: "MiniMaxH3分镜（LK）",
    LKH3ShotMatrix: "MiniMaxH3 矩阵分镜台（LK）",
    LKH3Composer: "MiniMaxH3 长视频编排（LK）",
    LKH3SegmentGuider: "MiniMax-H3 分段引导（LK）",
    LKH3RefineSegments: "MiniMax-H3 二跑分段精修（LK）",
    LKH3AVDecode: "MiniMax-H3 AV解码出片（LK）",
    LKH3DocImport: "MiniMaxH3 文档导入分镜（LK）",
};
app.registerExtension({
    name: "longvideo.titles",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!LK_TITLES[nodeData.name]) return;
        const previous = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function(...args) {
            const result = previous?.apply(this, args);
            // 中文标题仅中文环境施加（英文基线：英文环境走 schema 展示名）
            if (isChineseLocale()) this.title = LK_TITLES[nodeData.name];
            this.setDirtyCanvas?.(true, true);
            return result;
        };
        // Serialized canvases keep node titles saved under the stale legacy
        // branding; onConfigure restores that stored title AFTER onNodeCreated
        // applied the LK one, so re-apply here - but only when the stored
        // title still carries the stale branding, leaving genuine user
        // renames untouched. Chinese title for zh locales, schema display
        // name (English) otherwise - never reintroduce stale branding.
        const previousConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function(...args) {
            const result = previousConfigure?.apply(this, args);
            const retitle = () => {
                if (/lanxi/i.test(this.title || "")) {
                    this.title = isChineseLocale()
                        ? LK_TITLES[nodeData.name]
                        : (nodeData.display_name || nodeData.name);
                    this.setDirtyCanvas?.(true, true);
                }
            };
            retitle();
            requestAnimationFrame(retitle);
            setTimeout(retitle, 100);
            // Widget-store 重建风暴窗口：加载后多次纠偏，把重建造成的
            // "显示=schema默认 / 数组=用户真值" 脱钩压回去。
            scheduleSchemaResync(this, "workflow configure");
            return result;
        };
        const previousGraphConfigured = nodeType.prototype.onGraphConfigured;
        nodeType.prototype.onGraphConfigured = function(...args) {
            const result = previousGraphConfigured?.apply(this, args);
            scheduleSchemaResync(this, "canvas load");
            return result;
        };
    },
});


// ── 旧画布迁移（锐度锚：分段引导 → 编排独立开关）────────────────────────────
// 锐度锚已上移为 编排 的片级开关（与续接来源解耦——P2 台账规则后锚定⇒键匹配⇒命中不采样，
// 采样镜的续接永远取当前世代内容，锚点模式与锐度锚可同开，互斥前后端已删除）。
// 分段引导 schema 已删该控件：旧画布的 widgets_values 里遗留的布尔槽会把
// model_tag 读成错位值——载入时摘除该槽位（一次性；保存后画布即干净），
// 再交给既有的 resyncSchemaWidgets 按索引纠偏。识别判据从严：11 个值且第 10 个
// 是布尔（旧布局 steps…release_clip,free,sharpness,model_tag）。
app.registerExtension({
    name: "longvideo.minimax_h3_sharpness_migrate",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "LKH3SegmentGuider") return;
        const previousConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function(...args) {
            const result = previousConfigure?.apply(this, args);
            const wv = this.widgets_values;
            if (Array.isArray(wv) && wv.length === 11 && typeof wv[9] === "boolean") {
                wv.splice(9, 1);
                console.info(
                    "[LKH3] old-canvas migration: removed the sharpness-anchor slot from Segment Guider"
                    + " (the switch moved up to the Composer, default on)."
                );
                scheduleSchemaResync(this, "sharpness-anchor migration");
            }
            return result;
        };
    },
});

// ── 旧画布迁移（project_dir 控件退役：束目录恒自动）───────────────────────
// 手动/自动两套物理缓存来回切 = 静默换账本（缓存 miss 谜团头号来源，2026-11-18 实测事故）——
// 编排的 project_dir 控件已从 schema 删除（恒自动 output/LK_H3_projects/<片身份>，
// 换盘走 LK_BUNDLE_ROOT 环境变量）。旧画布的 widgets_values 里遗留的路径字符串
// 槽会把 carry_source 读成路径——载入时摘除该槽位（一次性），再交给既有的
// resyncSchemaWidgets 按索引纠偏。判据（深审 R1 修正）：长度 12-14 且 index 11
// 是字符串且【不是 carry_source 特征值】——project_dir 恒为路径/空串，而
// carry_source 时代的 13 值画布与新布局的 index 11 已是 carry_source（恒以
// chained（/anchor（ 开头），必须排除，否则会被误摘成 combo 坏值。
app.registerExtension({
    name: "longvideo.minimax_h3_project_dir_migrate",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "LKH3Composer") return;
        const previousConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function(...args) {
            const result = previousConfigure?.apply(this, args);
            const wv = this.widgets_values;
            // 判据兼容中英文括号：英文基线（662c453）后的 carry_source 是
            // 半角括号——只认全角会让新画布的 index 11 被 project_dir 迁移
            // 误摘（该迁移服务于 12-14 槽的旧布局，15 槽现画布本就够不到，
            // 这里只是把判据钉死到两种书写都认）。
            const isCarrySource = typeof wv?.[11] === "string"
                && /^(chained|anchor)[（(]/.test(wv[11]);
            if (Array.isArray(wv) && wv.length >= 12 && wv.length <= 14
                && typeof wv[11] === "string" && !isCarrySource) {
                wv.splice(11, 1);
                console.info(
                    "[LKH3] old-canvas migration: removed the Composer's project_dir slot"
                    + " (bundle dirs are fully automatic: output/LK_H3_projects/<film identity>)."
                );
                scheduleSchemaResync(this, "project_dir migration");
            }
            return result;
        };
    },
});

// ── 旧画布迁移（combo 值英文化：662c453 英文基线）─────────────────────────
// 编排 续接来源 / 单镜抽卡 模式 / AV解码 三控件的 options 已全量英文化——
// 旧画布 widgets_values 里的中文值会被 ComfyUI 核心 value_not_in_list 整单
// 拒收（py 端的执行期归一在拒单之后，永远到不了；662c453 深审 R1 抓获）。
// 载入时按值精确映射为英文正名（一次性；保存后画布即干净），与 py 端的
// LEGACY 表 / startswith 双识别互为纵深：API 直提旧值仍由后端兜底。
const LK_LEGACY_COMBO_VALUES = {
    "anchor（锚点库：只重采被改的镜）": "anchor (anchor store: only edited shots resample)",
    "chained（级联：改镜后续全部重采）": "chained (cascade: edited shot resamples all later shots)",
    "抽卡（每轮自动新 take）": "Reroll (new take every run)",
    "定格当前 take": "Freeze current take",
    "初稿（回到原版）": "Original take (revert)",
    "auto（默认：小片出帧，超长片自动落盘）": "Auto (short → frames, long → stream to mp4)",
    "张量（强制出帧）": "Tensor (force frames)",
    "落盘（强制 mp4 流式）": "Disk (force mp4 streaming)",
    "h264_nvenc（NVIDIA 硬编，速度优先）": "h264_nvenc (NVIDIA GPU, speed-first)",
    "libx264（CPU，画质优先）": "libx264 (CPU, quality-first)",
    "全片解码（默认）": "Full film (default)",
    "审片解码（仅本轮重跑镜）": "Review (rerolled shots only)",
};
const LK_LEGACY_COMBO_NODES = new Set(["LKH3Composer", "LKH3ShotRehash", "LKH3AVDecode"]);
app.registerExtension({
    name: "longvideo.minimax_h3_legacy_combo_migrate",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!LK_LEGACY_COMBO_NODES.has(nodeData?.name)) return;
        const previousConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function(...args) {
            const result = previousConfigure?.apply(this, args);
            const wv = this.widgets_values;
            if (!Array.isArray(wv)) return result;
            let hit = 0;
            for (let i = 0; i < wv.length; i++) {
                const mapped = LK_LEGACY_COMBO_VALUES[wv[i]];
                if (typeof wv[i] === "string" && mapped) {
                    wv[i] = mapped;
                    hit++;
                }
            }
            if (hit) {
                console.info("[LKH3] old-canvas migration: " + hit
                    + " Chinese combo value(s) mapped to their canonical English names (saving the canvas cleans it up).");
                scheduleSchemaResync(this, "combo English migration");
            }
            return result;
        };
    },
});

// ── 旧画布迁移（refine_schedule / refine_entry_sigma 控件退役：2026-12-04）───
// 重绘幅度精简为 base_steps/coarse_steps 唯一口径（native_tail 网格截尾，
// 全程落在蒸馏 LoRA 训练网格上；absolute_linear 线性爬坡离网格，蒸馏模型实
// 测劣化画质——用户实测裁决后删除）。旧画布 widgets_values 是 13 值布局：
// index 10 = refine_entry_sigma、index 12 = refine_schedule。新 schema 只有
// 11 个 widget：**index 10 的 0.30 会按位落进 carry_blend（number→number 同
// 型，类型守卫不拦、_finite_clamp 界内不拦）= hybrid 用户接缝混合比被静默
// 改成 30/70 的唯一有害错位**——必须在这里摘除。判据从严：恰 13 值 + index
// 10 是 number + index 12 是两个已知调度字符串之一。摘 index 10 后旧
// carry_blend 0.50 归位 index 10；index 12 的字符串落尾部垃圾位（pi_flow
// 尾插前不参与执行、无害——pi_flow 尾插后 schema 12 widget，该字符串会按位
// 落进 scheduler combo，迁移内第二段摘除）。
app.registerExtension({
    name: "longvideo.minimax_h3_refine_schedule_migrate",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "LKH3RefineSegments") return;
        const previousConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function(...args) {
            const result = previousConfigure?.apply(this, args);
            const wv = this.widgets_values;
            if (Array.isArray(wv) && wv.length === 13
                    && typeof wv[10] === "number"
                    && typeof wv[12] === "string"
                    && (wv[12] === "native_tail" || wv[12] === "absolute_linear")) {
                wv.splice(10, 1);
                // pi_flow 尾插（2026-12-08）：schema 现在 12 个 widget——摘 σ
                // 后残留在尾部的调度字符串（现 index 11）会按位落进新的
                // scheduler combo（"native_tail" 非法值；py 端守卫会响但不如
                // 载入期摘净）。同源摘除：两个字符串都是死值（调度族已冻结
                // native_tail），任何情况下不携带信息。
                if (wv.length === 12 && (wv[11] === "native_tail" || wv[11] === "absolute_linear")) {
                    wv.pop();
                }
                console.info(
                    "[LKH3] old-canvas migration: removed the Refine node's refine_schedule / refine-entry-sigma slots"
                    + " (redraw strength is now controlled solely by steps + coarse steps; absolute_linear removed —"
                    + " measured to degrade quality off the distillation grid)."
                );
                scheduleSchemaResync(this, "refine schedule migration");
            }
            return result;
        };
    },
});

// ---------------------------------------------------------------- 项目束管理（2026-11-20）
// 「改下游+静音上游」事故写入过「台账新鲜但内容混世代」的条目——任何指纹都
// 检不出，唯一清法是整束删除；而束目录自动哈希命名（output/LK_H3_projects/
// <film_key8>），用户根本找不到。编排节点上加一枚按钮：面板列出全部束
// （画布/镜数/缓存段数/大小/最近活动），逐束删除。后端只认索引在案且带
// manifest 的目录（gh.bundle.delete_bundle），film_key 仅作字典键查找——
// 路径不跨 API，无注入面。队列运行/排队时拒绝删除（运行中的束被删会炸本轮缓存）。
function lkFormatBundleSize(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
    if (bytes >= (1 << 30)) return (bytes / (1 << 30)).toFixed(2) + " GB";
    return (bytes / (1 << 20)).toFixed(0) + " MB";
}

// 面板勾选状态（每次刷新重置；所有删除路径统一走刷新）。
const lkBundleUi = { listEl: null, selBtn: null, countEl: null, selectAllCb: null, bundles: [] };
const lkBundleSelected = new Set();

function lkBundleUpdateToolbar() {
    if (!lkBundleUi.selBtn) return;
    const n = lkBundleSelected.size;
    let bytes = 0;
    for (const b of lkBundleUi.bundles) {
        if (lkBundleSelected.has(b.film_key)) bytes += b.size || 0;
    }
    lkBundleUi.selBtn.textContent = `${t("Delete selected")} (${n})`;
    lkBundleUi.selBtn.disabled = n === 0;
    lkBundleUi.countEl.textContent = n > 0
        ? `${t("Selected")} ${n} ${t("bundle(s)")} · ${lkFormatBundleSize(bytes)}` : "";
    const all = lkBundleUi.bundles.length;
    lkBundleUi.selectAllCb.checked = all > 0 && n === all;
    lkBundleUi.selectAllCb.indeterminate = n > 0 && n < all;
}

async function lkBundleGuardQueue() {
    let queue = null;
    try { queue = await (await fetch("/queue")).json(); } catch (e) { /* 查不到就不拦 */ }
    if (queue && ((queue.queue_running || []).length > 0 || (queue.queue_pending || []).length > 0)) {
        alert(t("The queue is running/pending — clear the queue before deleting bundles (deleting a running bundle wrecks this run's cache)."));
        return false;
    }
    return true;
}

async function lkBundleDeleteSelected() {
    const keys = [...lkBundleSelected];
    if (!keys.length || !(await lkBundleGuardQueue())) return;
    const chosen = lkBundleUi.bundles.filter(b => lkBundleSelected.has(b.film_key));
    const bytes = chosen.reduce((s, b) => s + (b.size || 0), 0);
    if (!confirm(`${t("Batch delete")} ${keys.length} ${t("bundle(s)")} (${lkFormatBundleSize(bytes)})?\n\n`
        + t("All sampling caches of these films will be wiped; next run resamples everything (irreversible)."))) return;
    const resp = await fetch("/lk/minimax_h3/bundles/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ film_keys: keys }),
    });
    const result = await resp.json().catch(() => ({}));
    const failed = (result.results || []).filter(r => !r.deleted);
    if (failed.length) {
        alert(`${t("Batch delete finished:")} ${t("succeeded")} ${result.deleted || 0} · ${t("failed")} ${failed.length}.\n`
            + failed.map(r => `${r.film_key}: ${r.reason || "HTTP " + resp.status}`).join("\n"));
    }
    lkBundlePanelRefresh();
}

function lkBundlePanelRefresh() {
    const listEl = lkBundleUi.listEl;
    listEl.textContent = t("Loading…");
    lkBundleSelected.clear();
    fetch("/lk/minimax_h3/bundles").then(r => r.json()).then(data => {
        if (data.error) { listEl.textContent = t("Failed to read: ") + data.error; return; }
        const bundles = data.bundles || [];
        lkBundleUi.bundles = bundles;
        listEl.textContent = "";
        lkBundleUpdateToolbar();
        if (!bundles.length) {
            listEl.textContent = t("No project bundles yet (they appear here after you run a film).");
            return;
        }
        for (const b of bundles) {
            const row = document.createElement("div");
            Object.assign(row.style, {
                display: "flex", alignItems: "center", gap: "10px",
                padding: "8px 6px", borderBottom: "1px solid #333",
            });
            const pick = document.createElement("input");
            pick.type = "checkbox";
            pick.style.flex = "none";
            pick.onchange = () => {
                if (pick.checked) lkBundleSelected.add(b.film_key);
                else lkBundleSelected.delete(b.film_key);
                lkBundleUpdateToolbar();
            };
            const info = document.createElement("div");
            info.style.flex = "1";
            info.style.minWidth = "0";
            info.innerHTML =
                `<div><b>${b.width}×${b.height}</b> · ${b.segments} ${t("shots")} · `
                + `${t("first-pass cache")} ${b.first} ${t("segments / refine")} ${b.second} ${t("segments")} · ${lkFormatBundleSize(b.size)}</div>`
                + `<div style="color:#888;font-size:11px;">${b.film_key} · ${t("last activity")} ${b.updated || "?"} · ${b.path}</div>`;
            const del = document.createElement("button");
            del.textContent = t("Delete whole bundle");
            Object.assign(del.style, { flex: "none" });
            del.onclick = async () => {
                if (!(await lkBundleGuardQueue())) return;
                const why = b.first + b.second > 0
                    ? `${t("This film has")} ${b.first + b.second} ${t("cached sampling segments; after deletion everything resamples")}`
                    : t("After deletion the next run starts from zero");
                if (!confirm(`${t("Delete the whole bundle (irreversible)?")}\n\n${b.path}\n\n`
                    + `${b.width}×${b.height} · ${b.segments} ${t("shots")} · ${lkFormatBundleSize(b.size)}\n${why}.`)) return;
                const resp = await fetch("/lk/minimax_h3/bundles/delete", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ film_key: b.film_key }),
                });
                const result = await resp.json().catch(() => ({}));
                if (!resp.ok || !result.deleted) {
                    alert(t("Delete failed: ") + (result.reason || `HTTP ${resp.status}`));
                    return;
                }
                lkBundlePanelRefresh();
            };
            row.appendChild(pick);
            row.appendChild(info);
            row.appendChild(del);
            listEl.appendChild(row);
        }
    }).catch(err => { listEl.textContent = t("Failed to read: ") + err; });
}

function lkOpenBundleManager() {
    const old = document.getElementById("lkh3-bundle-manager");
    if (old) old.remove();
    const overlay = document.createElement("div");
    overlay.id = "lkh3-bundle-manager";
    Object.assign(overlay.style, {
        position: "fixed", inset: 0, zIndex: 100000,
        background: "rgba(0,0,0,0.55)", display: "flex",
        alignItems: "center", justifyContent: "center",
    });
    overlay.onclick = (e) => { if (e.target === overlay) overlay.remove(); };
    const panel = document.createElement("div");
    Object.assign(panel.style, {
        background: "#1b1b1b", color: "#ddd", border: "1px solid #444",
        borderRadius: "8px", padding: "16px", minWidth: "620px", maxWidth: "880px",
        maxHeight: "82vh", overflow: "auto",
        fontFamily: "sans-serif", fontSize: "13px", lineHeight: "1.5",
    });
    panel.onclick = (e) => e.stopPropagation();
    const head = document.createElement("div");
    Object.assign(head.style, { display: "flex", alignItems: "baseline", gap: "12px", marginBottom: "8px" });
    head.innerHTML = `<b style='font-size:15px;'>${t("Project bundle manager")}</b>`
        + `<span style='color:#888;'>${t("A bundle = a film's segment cache directory; after deletion that film fully resamples on its next run.")
        + t(" When prompts changed but the head still carries old-film content, deleting the matching bundle cleans it up.")}</span>`;
    const close = document.createElement("button");
    close.textContent = t("Close");
    close.style.marginLeft = "auto";
    close.onclick = () => overlay.remove();
    head.appendChild(close);
    // 批量工具条：全选 + 已选计数/容量 + 批量删除（洁癖用户一键清空历史束）。
    const toolbar = document.createElement("div");
    Object.assign(toolbar.style, { display: "flex", alignItems: "center", gap: "10px", margin: "6px 0" });
    const selAllLabel = document.createElement("label");
    Object.assign(selAllLabel.style, { display: "flex", alignItems: "center", gap: "4px" });
    const selectAllCb = document.createElement("input");
    selectAllCb.type = "checkbox";
    selectAllCb.onchange = () => {
        lkBundleSelected.clear();
        if (selectAllCb.checked) {
            for (const b of lkBundleUi.bundles) lkBundleSelected.add(b.film_key);
        }
        for (const cb of listEl.querySelectorAll("input[type=checkbox]")) cb.checked = selectAllCb.checked;
        lkBundleUpdateToolbar();
    };
    selAllLabel.appendChild(selectAllCb);
    selAllLabel.appendChild(document.createTextNode(t("Select all")));
    const countEl = document.createElement("span");
    countEl.style.color = "#aaa";
    const selBtn = document.createElement("button");
    selBtn.disabled = true;
    selBtn.onclick = () => lkBundleDeleteSelected();
    toolbar.appendChild(selAllLabel);
    toolbar.appendChild(countEl);
    toolbar.appendChild(selBtn);
    const listEl = document.createElement("div");
    panel.appendChild(head);
    panel.appendChild(toolbar);
    panel.appendChild(listEl);
    overlay.appendChild(panel);
    document.body.appendChild(overlay);
    lkBundleUi.listEl = listEl;
    lkBundleUi.selBtn = selBtn;
    lkBundleUi.countEl = countEl;
    lkBundleUi.selectAllCb = selectAllCb;
    lkBundleUi.bundles = [];
    lkBundlePanelRefresh();
}

app.registerExtension({
    name: "longvideo.minimax_h3_bundle_manager",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "LKH3Composer") return;
        const previousCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function() {
            const result = previousCreated?.apply(this, arguments);
            // JS-only 按钮（serialize:false）：不进 widgets_values，不动槽位。
            const w = this.addWidget("button", t("🗂 Bundle manager…"), null, () => lkOpenBundleManager());
            w.serialize = false;
            w.options = { ...(w.options || {}), serialize: false };
            return result;
        };
    },
});

// ---------------------------------------------------------------- 单镜抽卡激活徽标（2026-11-22）
// 防呆定案（用户拍板）：默认模式已翻转为「定格当前」，抽卡成为显式选择；
// 徽标是第二道保险——抽卡激活且镜号表非空时，节点顶部常驻警告条，把
// 「每轮队列将重抽哪些镜」从静默状态变成看得见的状态。残留表在定格档
// 零成本零惊变；本块只画布 overlay，不加控件、不动 widgets_values。
function lkParseShotSelectionLoose(text) {
    // 与后端 _parse_shot_selection(strict=False) 同一套词法（R1 深审对齐：
    // 旧实现多容 ; ；— ～ 和 0 → 徽标过亮；不归一全角数字/+号 → 后端会重抽
    // 而徽标不亮=漏亮，抽卡档下静默重烧算力）。方向规则与后端逐条镜像：
    // 区间不换向（20-14 忽略）、n<1 忽略、非法项忽略。越界钳制由后端做，
    // 前端只钳巨区间防卡顿。
    const norm = String(text || "")
        .replace(/[０-９]/g, ch => String.fromCharCode(ch.charCodeAt(0) - 0xFF10 + 0x30))
        .replace(/[，；;]/g, ",")
        .replace(/[－–—~～]/g, "-");
    const out = new Set();
    for (const raw of norm.split(",")) {
        const part = raw.trim();
        if (!part) continue;
        const m = part.match(/^(\+?\d+)\s*-\s*(\+?\d+)$/);
        if (m) {
            const a = parseInt(m[1], 10);
            let b = parseInt(m[2], 10);   // let：巨区间钳制会重赋值（R2 F-1：const 曾使宽区间输入 TypeError→徽标整块失效）
            if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
            if (a < 1 || b < a) continue;   // 后端同款：非法区间整项忽略（不换向）
            if (b - a > 500) b = a + 500;
            for (let i = a; i <= b; i++) out.add(i);
        } else if (/^\+?\d+$/.test(part)) {
            const n = parseInt(part, 10);
            if (n >= 1) out.add(n);         // 后端同款：n<1 忽略（+7 合法）
        }
    }
    return [...out].sort((x, y) => x - y);
}

app.registerExtension({
    name: "longvideo.minimax_h3_rehash_badge",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "LKH3ShotRehash") return;
        const previousCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function() {
            const result = previousCreated?.apply(this, arguments);
            const node = this;
            const previousForeground = node.onDrawForeground;
            node.onDrawForeground = function(ctx) {
                const prevResult = previousForeground?.apply(this, arguments);
                try {
                    const widgets = node.widgets || [];
                    const modeW = widgets.find(w => w.name === "mode");
                    const selW = widgets.find(w => w.name === "shot_selection");
                    // 2026-12-04 combo 值英文化：新旧模式值双识别（存量画布=旧中文值）
                    const shots = (modeW && /抽卡|Reroll/.test(String(modeW.value || "")))
                        ? lkParseShotSelectionLoose(selW ? selW.value : "") : [];
                    if (shots.length) {
                        const zh = isChineseLocale();
                        const shown = shots.slice(0, 4).join(zh ? "、" : ", ")
                            + (shots.length > 4 ? (zh ? " 等" + shots.length + "镜" : " +" + shots.length + " shots") : "");
                        const label = zh
                            ? "⚠ 抽卡激活：每轮队列将重抽 镜" + shown + "（新 take）"
                            : "⚠ Reroll active: shots " + shown + " re-rolled every run (new take)";
                        const w = node.size[0];
                        ctx.save();
                        roundRectPath(ctx, 4, 2, w - 8, 18, 4);
                        ctx.fillStyle = "#6b3d10";
                        ctx.fill();
                        ctx.fillStyle = "#ffd9a0";
                        ctx.font = "11px sans-serif";
                        const maxW = w - 22;
                        let text = label;
                        if (ctx.measureText(text).width > maxW) {
                            while (text.length > 4 && ctx.measureText(text + "…").width > maxW) {
                                text = text.slice(0, -1);
                            }
                            text += "…";
                        }
                        ctx.fillText(text, 12, 15);
                        ctx.restore();
                    }
                } catch (e) { /* 画布装饰绝不干扰执行 */ }
                return prevResult;
            };
            return result;
        };
    },
});
