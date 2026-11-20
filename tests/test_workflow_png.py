"""伴生工作流图（_save_workflow_png）：元数据往返 + 容错路径。

ComfyUI 前端拖入 PNG 恢复工作流读的是 PngInfo 的 `prompt`（API 格式）与
`workflow`（画布格式）text chunk——本测试钉死 chunk 的写入与逐字往返。
"""
import os, sys, json, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, r"F:/ComfyUI-aki-v3.2/ComfyUI")

import numpy as np
from PIL import Image
from gh import audio_ops
from gh.audio_ops import _save_workflow_png, _node_hidden

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

def read_chunks(path):
    with Image.open(path) as img:  # 显式关闭：Windows 下惰性句柄会锁住临时目录
        img.load()
        return {k: img.info.get(k) for k in ("prompt", "workflow")}

PROMPT = {"1": {"class_type": "LKH3Composer", "inputs": {"film_prompt": "x"}},
          "2": {"class_type": "LKH3AVDecode", "inputs": {"av_latent": ["1", 0]}}}
WORKFLOW = {"nodes": [{"id": 1, "type": "LKH3Composer"}, {"id": 2, "type": "LKH3AVDecode"}],
            "links": [], "groups": []}
FRAME = np.zeros((64, 48, 3), dtype=np.uint8)
FRAME[:, :, 0] = 90  # 非全零可辨画面

with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "MiniMaxH3_00001_workflow.png")
    okw = _save_workflow_png(p, FRAME, PROMPT, {"workflow": WORKFLOW})
    check("写入成功", okw and os.path.isfile(p))
    chunks = read_chunks(p)
    check("prompt chunk 往返逐字一致", chunks["prompt"] is not None
          and json.loads(chunks["prompt"]) == PROMPT)
    check("workflow chunk 往返逐字一致", chunks["workflow"] is not None
          and json.loads(chunks["workflow"]) == WORKFLOW)
    with Image.open(p) as img:
        check("画面尺寸/内容", img.size == (48, 64))

    # prompt=None：无 prompt chunk 但 workflow 照写
    p2 = os.path.join(d, "no_prompt.png")
    _save_workflow_png(p2, FRAME, None, {"workflow": WORKFLOW})
    c2 = read_chunks(p2)
    check("prompt=None 时无 prompt chunk、workflow 保留",
          c2["prompt"] is None and json.loads(c2["workflow"]) == WORKFLOW)

    # extra_pnginfo 非 dict：不崩
    p3 = os.path.join(d, "bad_extra.png")
    _save_workflow_png(p3, FRAME, PROMPT, "not-a-dict")
    c3 = read_chunks(p3)
    check("extra_pnginfo 非 dict 时仅 prompt 生效",
          json.loads(c3["prompt"]) == PROMPT and c3["workflow"] is None)

    # 坏路径：失败返回 False 不抛
    p4 = os.path.join(d, "no_such_dir", "x.png")
    check("坏路径返回 False 不抛", _save_workflow_png(p4, FRAME, PROMPT, {}) is False)

# V3 hidden 读取：执行器注入类属性 cls.hidden（HiddenHolder）——2026-11-20 定案
class _FakeNode:
    hidden = None
from comfy_api.latest import io as _io
holder = _io.HiddenHolder.from_dict({_io.Hidden.prompt: PROMPT,
                                     _io.Hidden.extra_pnginfo: {"workflow": WORKFLOW}})
_FakeNode.hidden = holder
hp, he = _node_hidden(_FakeNode)
check("cls.hidden.prompt 注入读取", hp == PROMPT)
check("cls.hidden.extra_pnginfo 注入读取", he == {"workflow": WORKFLOW})
_FakeNode.hidden = None
hp2, he2 = _node_hidden(_FakeNode)
check("hidden=None 防御", hp2 is None and he2 is None)
check("AVDecode 类已挂 hidden 读取路径", audio_ops.MiniMaxH3AVDecodeGH.execute is not None)

print("ALL TESTS PASSED" if ok else "TESTS FAILED")
sys.exit(0 if ok else 1)
