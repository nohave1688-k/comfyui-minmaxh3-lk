"""一次性迁移：一跑缓存键的 carry 分量口径 整窗 → 尾窗（2026-11-21 死锁根治）。

背景：一跑缓存键的 carry 分量旧按【上一镜整窗】哈希，而锚点库只存【尾窗】
（且 2026-11-20 及以前落盘的锚点把 ``[..., -7:]`` 切在了宽度维上，全部是
(T_整镜, H, 7) 窄条废件）。两套口径永不相遇 → 锚点分支的 ledger 规则永假 →
锚点库死锁 → 编辑任意分镜照样级联重采下游全部镜头。

代码已统一为尾窗口径（gh.bundle.carry_tail 唯一定义，与 _carry_latent 实际
消费的窗口逐位一致）。本脚本把存量束迁移到新口径，【零重采】：

  1. 扫描束内全部 segNNN_*_first.safetensors（多世代并存），建
     「整窗 pair_hash → 文件」索引；
  2. 对每个台账条目 N≥1：用其 carry_hash（整窗）反查【真实上游世代】——
     不是台账当前的上一镜文件，而是本镜采样当时实际续接的那份内容；
  3. new_carry = pair_hash(*carry_tail(上游))，new_key = key_of(spec, new_carry)；
  4. 台账 key/carry_hash 更新；缓存文件按新键改名（旧名→新名，绝不覆盖）；
  5. 锚点库全部重建为上游真实世代的尾窗（先删旧废件——最新写入获胜语义下该删除是冗余防御，保留以显式清场）。

迁移后整片复跑应全镜命中（含上游被编辑过、从未重采的下游镜——锚点分支
从此真正生效，「改任意分镜不级联」落地）。注意：这指一跑（锚点模式）；二跑
chained/hybrid 的存量条目会整体 miss 一次并按新口径重录（其键内嵌一跑切片
哈希，世代本就联动，无迁移价值）。

次跑预期（R1 深审补记，防运维误判）：上游【被编辑过】（存储世代 ≠ 迁移重建
的锚点世代）的下游镜，首跑照常命中，但首跑结束时 pending_anchors 会把上游
锚点推进到最新存储世代——次跑这些下游镜按新代次整镜重采一次承接（设计内
收敛，与 save_anchor_tail 的最新写入获胜语义一致，非迁移缺陷）。

用法（务必 ComfyUI 空闲时跑——脚本对台账有并发写守卫，检测到迁移期间台账
被外部改写会中止；文件级操作内容寻址，对新出现的缓存文件天然免疫）：
    f:/comfyui-aki-v3.2/python/python.exe -I tools/migrate_carry_tail_hash.py \
        "F:/.../LK_H3_projects/<film_key8>" [--apply]

默认 dry-run：只打印迁移计划，不写任何文件；--apply 才落盘（manifest 先备份）。
"""
from __future__ import annotations

import datetime
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, ".."))
COMFY = r"F:/ComfyUI-aki-v3.2/ComfyUI"
sys.path.insert(0, PKG)
sys.path.insert(0, COMFY)

from safetensors.torch import load_file  # noqa: E402

from gh import bundle as bundle_mod  # noqa: E402


def seg_files(bundle_dir: str, index: int):
    """第 index 段（0 基）全部一代缓存文件（锚点/临时件除外）。"""
    prefix = f"seg{index + 1:03d}_"
    out = []
    try:
        names = os.listdir(bundle_dir)
    except OSError:
        return out
    for name in names:
        if not name.startswith(prefix) or not name.endswith("_first.safetensors"):
            continue
        if "_anchor_" in name or name.endswith(".tmp"):
            continue
        out.append(os.path.join(bundle_dir, name))
    return out


def tensor_pair(path):
    data = load_file(path, device="cpu")
    v, a = data.get("video"), data.get("audio")
    if v is None or a is None:
        raise ValueError(f"{os.path.basename(path)} 缺 video/audio")
    return v, a


def main():
    args = [a for a in sys.argv[1:] if a != "--apply"]
    apply = "--apply" in sys.argv[1:]
    if len(args) != 1:
        print(__doc__)
        sys.exit(2)
    bundle_dir = args[0]
    manifest = bundle_mod.load_manifest(bundle_dir)
    if not manifest:
        print(f"[迁移] 找不到台账：{bundle_dir}")
        sys.exit(1)
    first = manifest.get(bundle_mod.PASS_FIRST) or {}
    identity = manifest.get("identity") or {}
    # film_key 在台账顶层（identity 里没有）——取错会让锚点写到 nokey 文件名下，
    # 运行时（按 plan.film_key 读）永远看不见（2026-11-21 首次 apply 实测踩坑）。
    # R1 深审加固：缺 film_key 时锚点写 nokey 名下且验证步读同路径=自洽假阳性
    # ——直接拒迁（resolve_bundle 恒写 film_key，缺字段=外来/手工台账）。
    film_key = manifest.get("film_key")
    if not film_key:
        print("[迁移] 中止：台账缺顶层 film_key（外来/手工台账？）——锚点会落进"
              " nokey 名下且运行时永不可见，拒绝迁移")
        sys.exit(1)
    exp_h = int(identity.get("height") or 0) // 16
    exp_w = int(identity.get("width") or 0) // 16
    indices = sorted(int(k) for k in first)
    print(f"[迁移] 束：{bundle_dir}（{len(indices)} 镜，画布期望 {exp_w}x{exp_h}）")

    # 1) 全世代索引：整窗哈希 / 尾窗哈希 → 文件
    full_idx: dict = {}
    tail_idx: dict = {}
    for n in indices:
        for path in seg_files(bundle_dir, n):
            v, a = tensor_pair(path)
            full_idx.setdefault((n, bundle_mod.pair_hash(v, a)), path)
            tail_idx.setdefault(
                (n, bundle_mod.pair_hash(*bundle_mod.carry_tail(v, a))), path)

    # 2) 逐条目分类 + 计划
    plan = []           # (index, entry, old_key, new_key, new_carry, upstream_path)
    needs = already = 0
    for n in indices:
        entry = first[str(n)]
        if not entry.get("spec_hash"):
            # R1 深审加固：key_of(None, …) 是裸 TypeError（拼接炸栈）——预检
            # 明确报错（计划阶段零写盘，中止安全）。
            print(f"[迁移] 中止：镜头{n + 1} 台账条目缺 spec_hash（手工/外来台账？）"
                  "——key_of 无法重算，人工排查")
            sys.exit(1)
        carry = entry.get("carry_hash") or "none"
        old_key = entry.get("key") or ""
        if n == 0 or carry == "none":
            plan.append((n, entry, old_key, old_key, carry, None))
            continue
        upstream = full_idx.get((n - 1, carry))
        if upstream is not None:
            state = "full"       # 旧口径：需迁移
        elif tail_idx.get((n - 1, carry)) is not None:
            state = "tail"       # 已是新口径
            upstream = tail_idx[(n - 1, carry)]
        else:
            print(f"[迁移] 中止：镜头{n + 1} 的 carry {carry[:16]}… 在镜头{n} 的任何世代文件里都找不到"
                  "（缓存文件曾被清理？）——请先重采该镜再迁移")
            sys.exit(1)
        if state == "full":
            needs += 1
            v, a = tensor_pair(upstream)
            tv, ta = bundle_mod.carry_tail(v, a)
            new_carry = bundle_mod.pair_hash(tv, ta)
            new_key = bundle_mod.key_of(entry.get("spec_hash"), new_carry)
            plan.append((n, entry, old_key, new_key, new_carry, upstream))
        else:
            already += 1
            plan.append((n, entry, old_key, old_key, carry, upstream))

    # 2.5) 预检（全部通过才动盘，避免改名循环中途 abort 留下部分变更盘面）：
    #  a) 无键旧格式条目（key 缺失时代）无法内容寻址迁移——明确要求先重采；
    #  b) 每条待改键条目的自身缓存文件（旧名或新名）必须在位。
    for n, entry, old_key, new_key, new_carry, upstream in plan:
        if not old_key:
            print(f"[迁移] 中止：镜头{n + 1} 是无键旧格式条目（升级前的存量缓存）——"
                  "它本来就会整体 miss，请重采该镜后再迁移")
            sys.exit(1)
        if new_key != old_key:
            old_p = os.path.join(bundle_dir, f"seg{n + 1:03d}_{old_key[:12]}_first.safetensors")
            new_p = os.path.join(bundle_dir, f"seg{n + 1:03d}_{new_key[:12]}_first.safetensors")
            if not os.path.isfile(old_p) and not os.path.isfile(new_p):
                print(f"[迁移] 中止：镜头{n + 1} 的缓存文件不在位（{os.path.basename(old_p)}）")
                sys.exit(1)

    if needs == 0:
        print(f"[迁移] 全部 {len(indices)} 条已是尾窗口径——无需迁移（跑一次整片验证命中即可）")
        sys.exit(0)
    if already:
        print(f"[迁移] 警告：混合状态（{needs} 条旧口径 / {already} 条新口径）——继续迁移旧口径条目")

    # 3) 打印计划
    print(f"[迁移] 计划：{needs} 条键/carry 更新 + 文件改名，锚点库全部按真实上游世代重建")
    for n, entry, old_key, new_key, new_carry, upstream in plan:
        mark = "改" if new_key != old_key else " "
        up = os.path.basename(upstream) if upstream else "-"
        print(f"  镜头{n + 1:>2} [{mark}] {old_key[:12]} → {new_key[:12]}  "
              f"carry={new_carry[:16]}…  上游世代={up}")
    if not apply:
        print("[迁移] dry-run 结束（未写任何文件）。确认无误后加 --apply 落盘。")
        sys.exit(0)

    # 4) 落盘：文件改名 → 台账更新 → 锚点重建 → 备份先行
    backup = manifest.get("_migration_backup")
    manifest_path = bundle_mod.manifest_path(bundle_dir)
    _mt0 = os.stat(manifest_path).st_mtime
    # 备份名带时间戳：中断续跑不覆盖首次备份（needs 计数会撞名，审计链会断）
    bak = manifest_path + ".bak_carry_tail_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(manifest_path, bak)
    print(f"[迁移] 台账已备份 → {os.path.basename(bak)}")

    for n, entry, old_key, new_key, new_carry, upstream in plan:
        if new_key != old_key:
            old_path = os.path.join(bundle_dir, f"seg{n + 1:03d}_{old_key[:12]}_first.safetensors")
            new_path = os.path.join(bundle_dir, f"seg{n + 1:03d}_{new_key[:12]}_first.safetensors")
            if os.path.isfile(old_path):
                if os.path.exists(new_path):
                    # 新旧并存（迁移后旧代码队列按旧键名重建过同一内容）：同种子
                    # 同规格同 carry ⇒ 确定性同内容，核对一致即删旧留新；不一致
                    # 说明内容真的分叉（采样参数被外部改动），人工排查。
                    if bundle_mod.sha256_file(old_path) == bundle_mod.sha256_file(new_path):
                        os.remove(old_path)
                        print(f"  镜头{n + 1:>2} 新旧键文件并存且内容一致——删旧留新")
                    else:
                        print(f"[迁移] 中止：镜头{n + 1} 新旧键文件并存且内容不一致"
                              "（采样确定性被打破？）——人工排查")
                        sys.exit(1)
                else:
                    os.rename(old_path, new_path)
            elif os.path.isfile(new_path):
                # 幂等续跑：上次 --apply 在锚点步中断，改名已完成
                print(f"  镜头{n + 1:>2} 改名已完成（上次中断），跳过")
            else:
                print(f"[迁移] 中止：镜头{n + 1} 新旧键文件都不存在——束目录被外部改动，先排查")
                sys.exit(1)
        entry["key"] = new_key
        entry["carry_hash"] = new_carry

    # 5) 锚点重建：anchor[N] = 镜头 N+1 真实上游世代的尾窗；末镜锚点用台账文件。
    # 改名后重扫目录——idx 里的路径是改名前的旧名（2026-11-21 中断教训：
    # 内容寻址不变，但路径必须按当前盘面解析）。
    full_idx2: dict = {}
    tail_idx2: dict = {}
    for n in indices:
        for path in seg_files(bundle_dir, n):
            v, a = tensor_pair(path)
            full_idx2.setdefault((n, bundle_mod.pair_hash(v, a)), path)
            tail_idx2.setdefault(
                (n, bundle_mod.pair_hash(*bundle_mod.carry_tail(v, a))), path)
    rebuilt = 0
    for n in indices:
        upstream = None
        nxt = first.get(str(n + 1))
        if nxt is not None and nxt.get("carry_hash") and nxt["carry_hash"] != "none":
            upstream = (full_idx2.get((n, nxt["carry_hash"]))
                        or tail_idx2.get((n, nxt["carry_hash"])))
        if upstream is None:
            if nxt is not None and nxt.get("carry_hash") not in (None, "none"):
                # 下游 carry 明确存在却解析不到世代（分类阶段能过、重扫后解析不到
                # ——典型：迁移期间文件被外部删改）。静默回退自身文件会造出世代
                # 错位的锚点（永过不了下游 ledger 规则），必须中止。
                print(f"[迁移] 中止：镜头{n + 2} 的 carry 在镜头{n + 1} 的任何世代文件里都解析不到"
                      "（迁移期间束被外部改动？）")
                sys.exit(1)
            own = first.get(str(n)) or {}
            own_key = own.get("key") or ""
            upstream = os.path.join(
                bundle_dir, f"seg{n + 1:03d}_{own_key[:12]}_first.safetensors")
            if not os.path.isfile(upstream):
                continue
        v, a = tensor_pair(upstream)
        tv, ta = bundle_mod.carry_tail(v, a)
        anchor_file = bundle_mod.anchor_path(bundle_dir, n, film_key=film_key)
        if os.path.isfile(anchor_file):
            os.remove(anchor_file)          # 冗余防御清场（最新写入获胜语义下删除非必需，保留以显式清场）
        if bundle_mod.save_anchor_tail(bundle_dir, n, tv, ta, film_key=film_key):
            rebuilt += 1
    # 清扫上次 bug 误写到 nokey 文件名下的锚点（运行时按 plan.film_key 读，永不可见）
    for name in os.listdir(bundle_dir):
        if name.startswith("seg") and "_anchor_nokey.safetensors" in name:
            try:
                os.remove(os.path.join(bundle_dir, name))
                print(f"[迁移] 已清扫误写锚点：{name}")
            except OSError:
                pass

    # 并发写守卫：迁移起点记台账 mtime，落盘前复查——被队列改写过就中止
    # （内存里的 manifest 已过期，覆盖写会丢掉队列的更新）。
    if os.stat(manifest_path).st_mtime != _mt0:
        print("[迁移] 中止：迁移期间台账被其他进程改写（ComfyUI 队列在跑？）——"
              "停队列后重跑本脚本（内容寻址，重跑安全）")
        sys.exit(1)
    bundle_mod.save_manifest(bundle_dir, manifest)
    print(f"[迁移] 完成：{needs} 条键迁移，{rebuilt} 个锚点重建。")

    # 6) 验证：键自洽 + 文件在位 + 锚点哈希=下游 carry + 画布守卫可通过
    bad = 0
    for n in indices:
        entry = first[str(n)]
        if entry["key"] != bundle_mod.key_of(entry.get("spec_hash"), entry["carry_hash"]):
            print(f"  FAIL 镜头{n + 1}: key != key_of(spec, carry)")
            bad += 1
        fpath = os.path.join(bundle_dir, f"seg{n + 1:03d}_{entry['key'][:12]}_first.safetensors")
        if not os.path.isfile(fpath):
            print(f"  FAIL 镜头{n + 1}: 缓存文件不在位 {os.path.basename(fpath)}")
            bad += 1
        anchor = bundle_mod.load_anchor_tail(bundle_dir, n, film_key=film_key)
        if anchor is None:
            print(f"  FAIL 镜头{n + 1}: 锚点缺失")
            bad += 1
            continue
        if (int(anchor[0].shape[3]), int(anchor[0].shape[4])) != (exp_h, exp_w):
            print(f"  FAIL 镜头{n + 1}: 锚点画布 {anchor[0].shape[4]}x{anchor[0].shape[3]}")
            bad += 1
        nxt = first.get(str(n + 1))
        if nxt is not None and nxt.get("carry_hash") not in (None, "none"):
            if bundle_mod.pair_hash(*anchor) != nxt["carry_hash"]:
                print(f"  FAIL 镜头{n + 2}: 锚点哈希 != 台账 carry")
                bad += 1
    if bad:
        print(f"[迁移] 验证失败 {bad} 项——台账备份：{os.path.basename(bak)}。注意：直接恢复备份会让"
              "台账指回旧键文件名（文件已改名），正确做法是重跑本脚本（幂等收敛）或按上方 FAIL 逐条排查")
        sys.exit(1)
    print("[迁移] 验证通过：键自洽、文件在位、锚点哈希与下游 carry 逐一对齐。")
    print("[迁移] 现在整片复跑应全镜命中（日志应出现「续接 = 锚点库固定上文」）。")


if __name__ == "__main__":
    main()
