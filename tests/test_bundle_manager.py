"""项目束管理后端原语（list_bundles / delete_bundle）。

安全门钉死（README「已知盲区与自救」的删束逃生舱现在有前端按钮了）：
- film_key 只作索引键查找——注入串/未知键查不到即拒绝，路径永不跨 API；
- 只删「索引在案 + manifest 在场」的目录（与 sweep 同一 is_bundle 门）；
- 删除连索引条目一并剔除，其他束条目不动；
- 非束目录（无 manifest）不删，只剔失效索引条目。
索引经 monkeypatch 指向内存 dict，全程不碰真实索引/真实束。
"""
import os, sys, json, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from gh import bundle as bundle_mod

ok = True
def check(name, cond):
    global ok
    print(("  ok  " if cond else "  FAIL") + " " + name)
    ok = ok and cond

TMP = tempfile.mkdtemp(prefix="lkh3_bmgr_")
os.environ["LK_BUNDLE_ROOT"] = TMP
FAKE_INDEX = {}
_orig_read, _orig_write = bundle_mod.read_index, bundle_mod.write_index
bundle_mod.read_index = lambda: FAKE_INDEX


def _fake_write(idx):
    snapshot = dict(idx)  # 先拷贝再清：真实实现写文件，与源 dict 无别名
    FAKE_INDEX.clear()
    FAKE_INDEX.update(snapshot)


bundle_mod.write_index = _fake_write


def make_bundle(key, *, with_manifest=True, updated="2026-11-20T09:00:00",
                width=768, height=1376, segs=7, first_n=2, second_n=1):
    path = os.path.join(TMP, key)
    os.makedirs(path, exist_ok=True)
    if with_manifest:
        manifest = {
            "version": 1, "film_key": key,
            "identity": {"clip_name": "c.safetensors", "video_vae_name": "v",
                         "audio_vae_name": "a", "width": width, "height": height,
                         "segment_count": segs},
            "created": "2026-11-20T08:00:00", "updated": updated,
            bundle_mod.PASS_FIRST: {str(i): {} for i in range(first_n)},
            bundle_mod.PASS_SECOND: {str(i): {} for i in range(second_n)},
        }
        with open(os.path.join(path, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False)
    with open(os.path.join(path, "seg001_x_first.safetensors"), "wb") as f:
        f.write(b"\0" * 2048)
    FAKE_INDEX[key] = {"path": path, "updated": updated}
    return path


try:
    # 1) 未知/注入 film_key → 拒绝，什么都没删
    r = bundle_mod.delete_bundle("nosuchkey")
    check("未知 key 拒绝", r["deleted"] is False and "index" in r["reason"])
    r = bundle_mod.delete_bundle("../../evil")
    check("注入串拒绝（仅作键查找）", r["deleted"] is False)
    check("注入串未删任何目录", len(os.listdir(TMP)) == 0)
    r = bundle_mod.delete_bundle(None)
    check("None/空串拒绝", r["deleted"] is False)

    # 2) 非束目录（无 manifest）→ 不删目录，剔失效索引条目
    not_bundle = os.path.join(TMP, "notabundle")
    os.makedirs(not_bundle, exist_ok=True)
    FAKE_INDEX["notabundle"] = {"path": not_bundle, "updated": "x"}
    r = bundle_mod.delete_bundle("notabundle")
    check("非束目录拒绝删除", r["deleted"] is False and os.path.isdir(not_bundle))
    check("失效索引条目已剔除", "notabundle" not in FAKE_INDEX)

    # 3) 真束 → 整束删除 + 索引剔除 + 其他束不动
    pathA = make_bundle("aaaa1111")
    pathB = make_bundle("bbbb2222", updated="2026-11-20T10:00:00",
                        width=1344, height=768, segs=11, first_n=3, second_n=2)
    r = bundle_mod.delete_bundle("aaaa1111")
    check("真束删除成功", r["deleted"] is True and not os.path.isdir(pathA))
    check("索引条目剔除、他束保留", "aaaa1111" not in FAKE_INDEX and "bbbb2222" in FAKE_INDEX)
    r = bundle_mod.delete_bundle("aaaa1111")
    check("重复删除 → 已清理提示", r["deleted"] is False and "index" in r["reason"])

    # 4) list_bundles：字段齐、按最近活动倒序、size>0
    rows = bundle_mod.list_bundles()
    check("列表含 1 个束", len(rows) == 1)
    b = rows[0]
    check("字段齐", b["film_key"] == "bbbb2222" and b["width"] == 1344
          and b["height"] == 768 and b["segments"] == 11
          and b["first"] == 3 and b["second"] == 2 and b["size"] > 0
          and b["updated"] == "2026-11-20T10:00:00")

    # 5) 列表顺带剔失效条目（指向已删目录的索引残留）
    FAKE_INDEX["ghost9999"] = {"path": os.path.join(TMP, "ghost9999"), "updated": "z"}
    rows = bundle_mod.list_bundles()
    check("失效条目被剔、列表不收录", len(rows) == 1 and "ghost9999" not in FAKE_INDEX)

    # 6) 批量删除：逐键独立成败、聚合计数、空/None 输入安全
    pathC = make_bundle("cccc3333", updated="2026-11-20T11:00:00")
    FAKE_INDEX["stale5555"] = {"path": os.path.join(TMP, "stale5555"), "updated": "y"}
    result = bundle_mod.delete_bundles(["bbbb2222", "cccc3333", "stale5555", "nosuchkey", None])
    check("批量：2 成功 3 失败", result["deleted"] == 2 and len(result["results"]) == 5)
    check("批量释放字节聚合", result["freed"] > 0)
    check("批量后目录消失", not os.path.isdir(pathB) and not os.path.isdir(pathC))
    check("批量后索引只剩存活键", "bbbb2222" not in FAKE_INDEX and "cccc3333" not in FAKE_INDEX
          and "stale5555" not in FAKE_INDEX)
    r_empty = bundle_mod.delete_bundles([])
    check("空列表安全", r_empty["deleted"] == 0 and r_empty["results"] == [])
    r_none = bundle_mod.delete_bundles(None)
    check("None 安全", r_none["deleted"] == 0 and r_none["results"] == [])
finally:
    bundle_mod.read_index, bundle_mod.write_index = _orig_read, _orig_write

print()
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
