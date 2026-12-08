"""矩阵分镜台后端（LKH3ShotMatrix）golden 等价测试。

覆盖 19 个块：1-6 基础契约（golden 等价 / stub 语义与确定性 / 位置保持 /
透明门 / 透传 / 钳位容错）；7-12 缓存契约（build_plan 端到端 spec_hash
三不变量、静音容错、媒体逐槽容错、对象形与垃圾行、严格 muted、时长边界、
media_hashes 位不漂移、Infinity/NaN）；13-18 参考继承「跟随就近」（就近
覆盖 / 无声明回落 / 上游链声明 / 独立声明权 / 升级零成本=字段缺失关闭 /
静音透明零级联 + 静音链指针保持）。继承块用 monkeypatch 注入张量池
（try/finally 还原），其余块不带媒体名、不依赖 input 目录真实文件。
"""
import os, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import nodes as gh_nodes
from gh import long_video as gh_long_video

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond


def matrix_shots(rows, group_in=None):
    out = gh_nodes.MiniMaxH3ShotMatrixGH.execute(
        group_in=group_in, matrix_json=json.dumps({"shots": rows}))
    return out.args[0]


def group_shots(rows):
    payload = {"shots": [dict(row, enabled=True, inherit_refs=True, expanded=False)
                         for row in rows]}
    out = gh_nodes.MiniMaxH3ShotGroupGH.execute(
        group_in=None, group_json=json.dumps(payload))
    return out.args[0]


SHARED_KEYS = ("duration", "prompt", "first_frame", "last_frame",
               "images", "videos", "audios", "loras", "audio_mode")

CONTENT_A = {"duration": 6, "prompt": "黄昏公路，红色轿车驶向落日。",
             "audio_mode": "native",
             "loras": [{"name": "a.safetensors", "strength_model": 0.8}]}
CONTENT_B = {"duration": 4, "prompt": "雨夜霓虹街道，伞下的女人回头。",
             "audio_mode": "lock_source", "loras": []}

# 1) golden 等价：同一内容，矩阵未静音行 ≡ 分镜组活动行（共享键逐字段相等）
g = group_shots([CONTENT_A])
m = matrix_shots([CONTENT_A])
check("golden: 组/矩阵各产 1 镜", len(g) == 1 and len(m) == 1)
for key in SHARED_KEYS:
    check(f"golden: {key} 等价（{g[0].get(key)!r}）", m[0].get(key) == g[0].get(key))

# 2) 静音 stub：1 秒空镜、全清、muted 旗
stub_rows = [dict(CONTENT_A, muted=True)]
chain = matrix_shots(stub_rows)
stub = chain[0]
check("stub: duration == MIN_DURATION（1）", stub["duration"] == gh_long_video.MIN_DURATION == 1)
check("stub: prompt 空（继承全片提示词语义）", stub["prompt"] == "")
check("stub: 媒体/首尾帧全清", not stub["images"] and not stub["videos"] and not stub["audios"]
      and stub["first_frame"] is None and stub["last_frame"] is None)
check("stub: loras 清空 + audio_mode 清默认", stub["loras"] == [] and stub["audio_mode"] == "")
check("stub: muted 旗在案", stub.get("muted") is True)
# stub 键确定性：静音两次产出同一内容（同一 spec_hash）
chain2 = matrix_shots(stub_rows)
for key in ("duration", "prompt", "audio_mode"):
    check(f"stub 确定性: {key} 两次静音相等", chain2[0][key] == stub[key])

# 3) 位置保持：静音镜占位不塌缩
chain = matrix_shots([CONTENT_A, dict(CONTENT_B, muted=True), CONTENT_A])
check("位置: 链长 3（静音镜占位）", len(chain) == 3)
check("位置: 镜1 原内容", chain[0]["prompt"] == CONTENT_A["prompt"])
check("位置: 镜2 = stub", chain[1].get("muted") is True and chain[1]["duration"] == gh_long_video.MIN_DURATION)
check("位置: 镜3 原内容", chain[2]["prompt"] == CONTENT_A["prompt"])

# 4) 空行透明：静音与否都不占槽位
chain = matrix_shots([{"prompt": ""}, {"prompt": "", "muted": True}, CONTENT_B])
check("透明: 空行（含静音空行）不参与", len(chain) == 1 and chain[0]["prompt"] == CONTENT_B["prompt"])

# 5) group_in 链透传：上游 dict 原样在链头（同一对象）
upstream = {"duration": 3, "prompt": "上游组镜"}
chain = matrix_shots([CONTENT_A], group_in=[upstream])
check("透传: 链头=上游对象", chain[0] is upstream and len(chain) == 2)

# 6) 容错与钳位
chain = matrix_shots([dict(CONTENT_A, duration=99)])
check("钳位: 时长上限 15", chain[0]["duration"] == 15)
chain = matrix_shots([dict(CONTENT_A, duration="abc")])
check("钳位: 坏时长回落 5", chain[0]["duration"] == 5)
many_loras = [{"name": f"l{i}.safetensors", "strength_model": 1.0} for i in range(6)]
chain = matrix_shots([dict(CONTENT_A, loras=many_loras)])
check("钳位: LoRA 截到 4 条", len(chain[0]["loras"]) == 4)
chain = matrix_shots([dict(CONTENT_A, audio_mode="bogus")])
check("钳位: 非法音频模式清默认", chain[0]["audio_mode"] == "")
out = gh_nodes.MiniMaxH3ShotMatrixGH.execute(group_in=None, matrix_json="{bad json")
check("容错: 坏 JSON 空链不炸", out.args[0] == [])
out = gh_nodes.MiniMaxH3ShotMatrixGH.execute(group_in=[upstream], matrix_json="")
check("容错: 空 JSON 只透传上游", out.args[0] == [upstream])

# ---- R1 深审补充：缓存契约端到端 + 容错边界 ----
from gh import bundle as gh_bundle


def build_plan(rows):
    chain = matrix_shots(rows)
    return gh_long_video.build_plan_from_shot_nodes(
        shots=chain, range_start=1, range_end=len(chain), carry_source="chained")


# 7) build_plan 端到端：软删除的缓存承诺（spec_hash 三不变量）
PLAN_ROWS = [CONTENT_A, CONTENT_B, dict(CONTENT_A, prompt="第三个镜头。")]
plan1 = build_plan(PLAN_ROWS)
plan2 = build_plan([PLAN_ROWS[0], dict(PLAN_ROWS[1], muted=True), PLAN_ROWS[2]])
check("端到端: 两 plan 均 3 段（静音占位）",
      len(plan1["segments"]) == 3 and len(plan2["segments"]) == 3)
stub_seg = plan2["segments"][1]
check("端到端: stub 段 duration=MIN_DURATION(1)", stub_seg["duration"] == gh_long_video.MIN_DURATION)
check("端到端: segment dict 无 muted 键（不进 spec_hash）", "muted" not in stub_seg)
check("端到端: stub 段 prompt 空（空镜语义）", stub_seg["prompt"] == "")
spec = lambda plan, i: gh_bundle.spec_hash(plan, i, 123, {"probe": 1}, "first")
check("端到端: 未动镜 spec_hash 不变（镜1）", spec(plan1, 0) == spec(plan2, 0))
check("端到端: 未动镜 spec_hash 不变（镜3）", spec(plan1, 2) == spec(plan2, 2))
check("端到端: 被静音镜 spec_hash 变化（本镜重采）", spec(plan1, 1) != spec(plan2, 1))

# 8) 静音行带不存在媒体名：不炸 + stub 全空（crash-safety 契约；全清断言生效）
chain = matrix_shots([dict(CONTENT_A, muted=True,
                           images=["__不存在__.png"], videos=["__无__.mp4"],
                           audios=["__无__.wav"],
                           first_frame="__无__.png", last_frame="__无__.png")])
check("静音容错: 带坏媒体名不炸且全空", len(chain) == 1 and chain[0]["duration"] == gh_long_video.MIN_DURATION
      and chain[0]["prompt"] == "" and not chain[0]["images"] and not chain[0]["videos"]
      and not chain[0]["audios"] and chain[0]["first_frame"] is None
      and chain[0]["last_frame"] is None)

# 9) 未静音行坏媒体名：逐槽位跳过不炸（R1 容错加载修复后行为）
chain = matrix_shots([dict(CONTENT_A, images=["__不存在__.png"],
                           videos=["__无__.mp4"], audios=["__无__.wav"],
                           first_frame="__无__.png")])
check("媒体容错: 坏图/坏视频/坏音频跳过", len(chain) == 1
      and chain[0]["images"] == [] and chain[0]["videos"] == []
      and chain[0]["audios"] == [])
check("媒体容错: 坏首帧置 None", chain[0]["first_frame"] is None)

# 10) 对象形 shots / 垃圾行 / muted 非布尔 / duration 边界
out = gh_nodes.MiniMaxH3ShotMatrixGH.execute(
    group_in=None, matrix_json=json.dumps({"shots": {"a": dict(CONTENT_A)}}))
check("容错: shots 对象形 → 空链", out.args[0] == [])
chain = matrix_shots(["文本行", 42, None, dict(CONTENT_B), {}])
check("容错: 垃圾行跳过、有效行保留", len(chain) == 1
      and chain[0]["prompt"] == CONTENT_B["prompt"])
chain = matrix_shots([dict(CONTENT_A, muted="false")])
check("严格 muted: 字符串 \"false\" 不静音", len(chain) == 1
      and chain[0]["prompt"] == CONTENT_A["prompt"] and chain[0].get("muted") is None)
for raw, want in [(0, 1), (1, 1), (16, 15), (31, 15), ("", 5), (None, 5), (2.9, 2), (-5, 1)]:
    chain = matrix_shots([dict(CONTENT_A, duration=raw)])
    check(f"钳位: duration={raw!r} → {want}", chain[0]["duration"] == want)
try:
    gh_nodes.MiniMaxH3ShotMatrixGH.execute(group_in="bad", matrix_json="")
    check("容错: group_in 非 list 拒绝", False)
except ValueError:
    check("容错: group_in 非 list 拒绝", True)

# 11) media_hashes 内容哈希通道：静音占位不使未动镜的媒体摘要键位漂移
# （Composer 在 shot_media_digests 按位生成 {"1": digest,...}——位移即错位）。
# 直接构造后端 execute 的输出形态（面板行走 JSON 通道，张量只在加载后存在）。
import torch
_img = torch.zeros((8, 8, 3))


def _shot_dict(prompt, images=None, muted=False):
    if muted:
        return {"duration": gh_long_video.MIN_DURATION, "prompt": "", "first_frame": None,
                "last_frame": None, "images": [], "videos": [], "audios": [],
                "loras": [], "audio_mode": "", "muted": True}
    return {"duration": 6, "prompt": prompt, "first_frame": None, "last_frame": None,
            "images": list(images or []), "videos": [], "audios": [],
            "loras": [], "audio_mode": ""}


d1 = gh_bundle.shot_media_digests([_shot_dict("A", [_img]), _shot_dict("B"), _shot_dict("A", [_img])])
d2 = gh_bundle.shot_media_digests([_shot_dict("A", [_img]), _shot_dict("B", muted=True), _shot_dict("A", [_img])])
check("media_hashes: 未动镜位不漂移（位1）", d1.get("1") == d2.get("1") and bool(d1.get("1")))
check("media_hashes: 未动镜位不漂移（位3）", d1.get("3") == d2.get("3") and bool(d1.get("3")))
check("media_hashes: 无媒体行与 stub 摘要一致（空镜等价）", d1.get("2") == d2.get("2"))
# 带媒体镜静音 → 该位摘要变为 stub 的零媒体摘要（只有本镜变）
d3 = gh_bundle.shot_media_digests([_shot_dict("A", [_img]), _shot_dict("B", [_img]), _shot_dict("A", [_img])])
d4 = gh_bundle.shot_media_digests([_shot_dict("A", [_img]), _shot_dict("B", muted=True), _shot_dict("A", [_img])])
check("media_hashes: 带媒体镜静音后本位摘要变化", d3.get("2") != d4.get("2") and not d4.get("2"))

# 12) json 扩展常量 Infinity：int(float('inf')) 抛 OverflowError——必须钳回默认
out = gh_nodes.MiniMaxH3ShotMatrixGH.execute(
    group_in=None, matrix_json='{"shots": [{"prompt": "x", "duration": Infinity}]}')
check("容错: duration=Infinity 钳回默认 5 不炸", out.args[0][0]["duration"] == 5)
out = gh_nodes.MiniMaxH3ShotMatrixGH.execute(
    group_in=None, matrix_json='{"shots": [{"prompt": "x", "duration": NaN}]}')
check("容错: duration=NaN 钳回默认 5 不炸", out.args[0][0]["duration"] == 5)

# ---- 继承「跟随就近」golden(monkeypatch 加载器注入真张量) ----
_img_pool = {
    "a": torch.zeros((8, 8, 3)),
    "b": torch.ones((8, 8, 3)),
    "c": torch.full((8, 8, 3), 0.5),
}
_orig_load_image = gh_nodes._load_image_file
gh_nodes._load_image_file = lambda name: _img_pool.get(str(name)[:1])
try:
    # 13) 就近继承:A 声明 → B 跟随;C 独立空;D 声明 → E 拿最近的 D(非 A)
    chain = matrix_shots([
        dict(CONTENT_A, images=["a.png"]),
        dict(CONTENT_B, inherit_refs=True),                        # 跟随就近(显式)
        dict(CONTENT_A, prompt="独立镜。", inherit_refs=False),    # 独立、无参考
        dict(CONTENT_B, prompt="再声明。", images=["b.png"]),
        dict(CONTENT_A, prompt="末镜。", inherit_refs=True),       # 就近 → b
    ])
    check("继承: A 声明 own", chain[0].get("refs_source") == "own"
          and len(chain[0]["images"]) == 1 and chain[0]["images"][0] is _img_pool["a"])
    check("继承: B 跟随就近拿到 A 的张量(同对象)", chain[1].get("refs_source") == "inherit"
          and len(chain[1]["images"]) == 1 and chain[1]["images"][0] is _img_pool["a"])
    check("继承: C 独立无参考 → 空 + none", chain[2].get("refs_source") == "none"
          and chain[2]["images"] == [])
    check("继承: D 声明 own", chain[3].get("refs_source") == "own"
          and chain[3]["images"][0] is _img_pool["b"])
    check("继承: E 就近拿到 D(非更早的 A)", chain[4].get("refs_source") == "inherit"
          and chain[4]["images"][0] is _img_pool["b"])
    # 14) 无声明可跟 → 空 + inherit 标记(composer fill 安全网同语义)
    chain = matrix_shots([dict(CONTENT_B, inherit_refs=True), dict(CONTENT_A, images=["a.png"])])
    check("继承: 无声明可跟 → 空 + inherit", chain[0].get("refs_source") == "inherit"
          and chain[0]["images"] == [])
    # 15) 上游链声明:group_in dict 带参考 → 首个无参考矩阵行继承之
    up_refs = {"duration": 3, "prompt": "上游组镜", "images": [_img_pool["c"]]}
    chain = matrix_shots([dict(CONTENT_B, inherit_refs=True)], group_in=[up_refs])
    check("继承: 上游链声明被跟随", chain[1].get("refs_source") == "inherit"
          and len(chain[1]["images"]) == 1 and chain[1]["images"][0] is _img_pool["c"])
    # 16) 独立行仍保留声明权(独立只约束本行回退,不剥夺对下游的声明)
    chain = matrix_shots([
        dict(CONTENT_A, prompt="独立声明镜。", inherit_refs=False, images=["a.png"]),
        dict(CONTENT_B, inherit_refs=True),
    ])
    check("继承: 独立行 own 且声明下传", chain[0].get("refs_source") == "own"
          and chain[1].get("refs_source") == "inherit"
          and chain[1]["images"][0] is _img_pool["a"])
    # 18) 升级零成本:字段缺失=继承关闭——旧行不凭空继承,保持原条件化
    chain = matrix_shots([dict(CONTENT_A, images=["a.png"]), dict(CONTENT_B)])
    check("升级零成本: 字段缺失=继承关闭", chain[1].get("refs_source") == "none"
          and chain[1]["images"] == [])
    # 17) 静音透明零级联(核心承诺):静音声明行,继承下游的参考与未静音时
    #     逐对象相同 → 下游 spec_hash 不变;stub 本身保持零参考
    chain_live = matrix_shots([dict(CONTENT_A, images=["a.png"]),
                               dict(CONTENT_B, inherit_refs=True)])
    chain_muted = matrix_shots([dict(CONTENT_A, images=["a.png"], muted=True),
                                dict(CONTENT_B, inherit_refs=True)])
    check("静音透明: stub 本身零参考", chain_muted[0]["images"] == []
          and chain_muted[0].get("refs_source") is None)
    check("静音透明: 继承下游 refs_source 不变", chain_muted[1].get("refs_source") == "inherit"
          and chain_live[1].get("refs_source") == "inherit")
    check("静音透明: 下游拿到静音行原参考(同对象)", len(chain_muted[1]["images"]) == 1
          and chain_muted[1]["images"][0] is _img_pool["a"]
          and chain_live[1]["images"][0] is _img_pool["a"])
    check("静音透明: 下游 prompt/时长不受波及", chain_muted[1]["prompt"] == chain_live[1]["prompt"]
          and chain_muted[1]["duration"] == chain_live[1]["duration"])
    # 19) 静音链指针保持:静音(可加载) → 静音(全缺失) → 跟随行——全缺失
    #     静音行不得把指针擦成 None,下游仍拿可加载那份(R1 修复钉死)
    chain = matrix_shots([
        dict(CONTENT_A, images=["a.png"], muted=True),
        dict(CONTENT_B, images=["__gone__.png"], muted=True),
        dict(CONTENT_A, prompt="下游。", inherit_refs=True),
    ])
    check("静音链: 全缺失静音行不擦指针(下游仍拿 a)", chain[2].get("refs_source") == "inherit"
          and len(chain[2]["images"]) == 1 and chain[2]["images"][0] is _img_pool["a"])

    # ---- refs_mode 语义（2026-12-07：跟随主镜/跟随上一镜/独立）----
    # 30) main=跟随主镜：主镜=台上首个带参考行；主镜**之前**的 main 行也拿到
    #     它（循环前预扫+预载，顺序无关），张量与主镜行 own 同对象（只载一次）。
    _load_calls = []
    def _counting_load(name):
        _load_calls.append(str(name))
        return _img_pool.get(str(name)[:1])
    gh_nodes._load_image_file = _counting_load
    chain = matrix_shots([
        dict(CONTENT_B, refs_mode="main"),                         # 主镜之前的 main 行
        dict(CONTENT_A, images=["a.png"]),                         # 主镜（首个带参考）
        dict(CONTENT_B, prompt="主镜后。", refs_mode="main"),       # 主镜之后的 main 行
    ])
    check("main: 主镜前的行也拿到主镜参考", chain[0].get("refs_source") == "inherit"
          and chain[0]["images"][0] is _img_pool["a"])
    check("main: 主镜行自身 own(不从自己继承)", chain[1].get("refs_source") == "own"
          and chain[1]["images"][0] is _img_pool["a"])
    check("main: 主镜后同行拿到同一批张量", chain[2].get("refs_source") == "inherit"
          and chain[2]["images"][0] is chain[1]["images"][0])
    check("main: 主镜媒体只加载一次(预载复用)", _load_calls.count("a.png") == 1)
    # 31) main 行不被中段 own 声明截断（与 prev 的本质差异；主镜恒为首声明）
    chain = matrix_shots([
        dict(CONTENT_A, images=["a.png"]),
        dict(CONTENT_B, prompt="中段新场景。", images=["b.png"]),   # 中段声明：只服务 prev
        dict(CONTENT_A, prompt="main 行。", refs_mode="main"),
        dict(CONTENT_A, prompt="prev 行。", refs_mode="prev"),
    ])
    check("main: 中段声明不截断(仍拿主镜 a)", chain[2]["images"][0] is _img_pool["a"])
    check("prev: 中段声明被跟随(拿 b)", chain[3]["images"][0] is _img_pool["b"])
    # 32) 静音主镜：声明保留名参与主镜预扫，main 行拿到静音行原参考
    chain = matrix_shots([
        dict(CONTENT_A, images=["a.png"], muted=True),
        dict(CONTENT_B, refs_mode="main"),
    ])
    check("main: 静音主镜声明保留服务 main 行", chain[1].get("refs_source") == "inherit"
          and chain[1]["images"][0] is _img_pool["a"])
    # 33) 台上无声明者 → main 回落上游链指针（与 prev 同一上游）
    chain = matrix_shots([dict(CONTENT_B, refs_mode="main"),
                          dict(CONTENT_A, prompt="prev。", refs_mode="prev")],
                         group_in=[{"duration": 3, "prompt": "上游", "images": [_img_pool["c"]]}])
    check("main: 台上无声明者回落上游链", chain[0]["images"][0] is _img_pool["c"]
          and chain[1]["images"][0] is _img_pool["c"])
    # 34) 旧画布迁移（py 兜底）：refs_mode 缺席时 inherit_refs 映射
    #     true→prev（与显式 refs_mode="prev" 输出逐位一致）、false/缺席→own
    rows_legacy = [
        dict(CONTENT_A, images=["a.png"]),
        dict(CONTENT_B, inherit_refs=True),                      # 旧「跟随就近」行
        dict(CONTENT_A, prompt="旧独立。", inherit_refs=False),
    ]
    rows_explicit = [
        dict(CONTENT_A, images=["a.png"]),
        dict(CONTENT_B, refs_mode="prev"),
        dict(CONTENT_A, prompt="旧独立。", refs_mode="own"),
    ]
    legacy_chain = matrix_shots(rows_legacy)
    explicit_chain = matrix_shots(rows_explicit)
    check("迁移: 旧 true 行 ≡ 显式 prev（输出逐位一致）", legacy_chain == explicit_chain)
    check("迁移: 旧 false/缺席行 → own（独立零重采）",
          legacy_chain[2].get("refs_source") == "none" and legacy_chain[2]["images"] == [])
    # 35) 非法 refs_mode → 走 legacy 映射（不炸、不静默换语义）
    chain = matrix_shots([dict(CONTENT_A, images=["a.png"]),
                          dict(CONTENT_B, refs_mode="nearest", inherit_refs=True)])
    check("容错: 非法 refs_mode 按 legacy 映射为 prev", chain[1].get("refs_source") == "inherit"
          and chain[1]["images"][0] is _img_pool["a"])
    chain = matrix_shots([dict(CONTENT_A, images=["a.png"]),
                          dict(CONTENT_B, refs_mode=None, inherit_refs=False)])
    check("容错: refs_mode=None 按 legacy 映射为 own", chain[1].get("refs_source") == "none")
finally:
    gh_nodes._load_image_file = _orig_load_image

# 20) 绑定线 doc_bind：仅文档导入面板的绑定声明，队列收下即忽略——
#     带绑定输入的输出与不传逐位一致（分镜内容只来自 matrix_json）。
_ROWS = [{"prompt": "甲镜。", "duration": 5}, {"prompt": "乙镜。", "duration": 3}]
check("doc_bind: 带绑定输入输出与不传逐位一致",
      matrix_shots(_ROWS) == gh_nodes.MiniMaxH3ShotMatrixGH.execute(
          group_in=None, matrix_json=json.dumps({"shots": _ROWS}), doc_bind="12").args[0])
check("doc_bind: doc_bind=None 同样零影响",
      matrix_shots(_ROWS) == gh_nodes.MiniMaxH3ShotMatrixGH.execute(
          group_in=None, matrix_json=json.dumps({"shots": _ROWS}), doc_bind=None).args[0])

print("\n" + ("ALL PASS" if ok else "FAILED"))
sys.exit(0 if ok else 1)
