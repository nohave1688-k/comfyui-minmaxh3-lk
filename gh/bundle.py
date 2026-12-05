"""Per-segment latent cache for the LK long-video pipeline.

A bundle is ONE auto-generated cache folder per film — disposable; the next
run regenerates whatever it needs:

    {bundle_dir}/
    ├─ manifest.json        cache ledger: film identity + per-segment keys
    ├─ segNNN_<key12>_first.safetensors   per-segment raw latents
    └─ segNNN_<key12>_second.safetensors  refined-pass outputs (trimmed)

The folder is created automatically under output/LK_H3_projects/<film_key8>
(the composer wires no directory control; LK_BUNDLE_ROOT relocates the root).
Cache keys chain the upstream carry hash
plus content hashes of every consumed reference, so any change invalidates
exactly the right segments - a hit is never served for changed content.
sweep_latent_caches prunes whole stale bundles by size/age.
"""
from __future__ import annotations

import datetime
import hashlib
import io as _io
import json
import logging
import os
import shutil
import time
from pathlib import Path

import folder_paths
import torch

from .core import CARRY_AUDIO_STEPS, CARRY_TOKENS

MANIFEST_NAME = "manifest.json"
PASS_FIRST = "first"
PASS_SECOND = "second"

def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _user_cache_dir() -> str:
    """Registry home for {film_key: {path, updated}} - the sweep's book of
    record.  Losing it is harmless: bundles are self-describing and the
    next run re-registers itself."""
    base = getattr(folder_paths, "get_user_directory", None)
    root = base() if callable(base) else folder_paths.get_temp_directory()
    return os.path.join(root, "LK_cache")


# ---------------------------------------------------------------- hashing


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_tensor(tensor: torch.Tensor) -> str:
    """Content hash of a tensor; streams the raw buffer without copying."""
    data = tensor.detach().to("cpu").contiguous()
    digest = hashlib.sha256()
    view = data.numpy()
    digest.update(memoryview(view).cast("B"))
    return digest.hexdigest()


def canonical_hash(payload) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pair_hash(video, audio) -> str:
    """Hash of a latent pair (the carry-chain link between segments)."""
    return f"{sha256_tensor(video)[:16]}:{sha256_tensor(audio)[:16]}"


def carry_tail(video, audio):
    """续接内容的唯一定义：上一镜输出的末 CARRY_TOKENS 视频 token +
    末 CARRY_AUDIO_STEPS 音频步 —— 恰为 _carry_latent 实际消费的窗口。

    锚点落盘与缓存键的 carry 哈希【必须】共用本切片（口径唯一）。2026-11-21
    根治：此前锚点落盘把 [..., -7:] 切在了宽度维上（视频 latent 时间维是
    dim2，末维是 W），存出 (T_整镜, H, 7) 的窄条；而缓存键按【整窗】哈希 ——
    两套口径永不相遇，锚点分支的 ledger 规则永假，锚点库整体死锁，编辑任意
    分镜照样级联重采下游全部镜头。对已切片输入幂等（锚点路径的 carry 就是
    锚点自身，再切片结果不变），锚定命中与链式续接因此产出同一个键。"""
    v = video[:, :, -min(CARRY_TOKENS, int(video.shape[2])):, :, :]
    a = audio[..., -min(CARRY_AUDIO_STEPS, int(audio.shape[-1])):]
    return v, a


# ------------------------------------------------------------ bundle paths


def manifest_path(bundle_dir: str) -> str:
    return os.path.join(bundle_dir, MANIFEST_NAME)


def segment_path(bundle_dir: str, pass_name: str, index: int, key: str | None = None) -> str:
    # 键限定文件名：文件名里嵌 key 前缀后，"台账记着 A 的键、文件却是 B 的
    # 内容"在物理上不可能——两个执行器写同一镜头只会得到两个不同文件，
    # manifest 最后写入者获胜，其键永远能找到与之一同写入的文件。
    # key=None = 旧版无键文件名（升级前的存量缓存，升级后自然整体 miss）。
    if key:
        return os.path.join(bundle_dir, f"seg{index + 1:03d}_{key[:12]}_{pass_name}.safetensors")
    return os.path.join(bundle_dir, f"seg{index + 1:03d}_{pass_name}.safetensors")


def load_manifest(bundle_dir: str):
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return None
    try:
        with open(manifest_path(bundle_dir), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def save_manifest(bundle_dir: str, manifest: dict) -> None:
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return
    manifest["updated"] = _now()
    tmp = manifest_path(bundle_dir) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=1)
    os.replace(tmp, manifest_path(bundle_dir))


def is_bundle(path: str) -> bool:
    path = guarded_bundle_dir(path)
    if not path:
        return False
    return bool(path) and os.path.isfile(manifest_path(path))


# --------------------------------------------------------- bundle creation


def film_identity(*, clip_name, video_vae_name, audio_vae_name, width, height, segment_count) -> dict:
    """Stable film identity: deliberately EXCLUDES per-shot content so that
    editing one shot's prompt keeps the same bundle.  Structural changes
    (model, canvas, shot count) start a new bundle by design."""
    return {
        "clip_name": clip_name or "",
        "video_vae_name": video_vae_name or "",
        "audio_vae_name": audio_vae_name or "",
        "width": int(width),
        "height": int(height),
        "segment_count": int(segment_count),
    }


def _default_bundle_root() -> str:
    """束根（单一事实源）：LK_BUNDLE_ROOT 逃生舱（换盘/共享缓存，README
    文档化用法）或 output/LK_H3_projects/。resolve_bundle 的包含检查与
    composer 的目录生成都从这里取根——两处必须同一事实源（曾各写一份，
    环境变量重定位后包含检查仍盯默认根 → 跨盘 ValueError → 缓存静默全关，
    2026-12-04 深审抓获）。"""
    return (os.environ.get("LK_BUNDLE_ROOT")
            or os.path.join(folder_paths.get_output_directory(), "LK_H3_projects"))


def guarded_bundle_dir(bundle_dir) -> str | None:
    """Manager PR #3478 重审#1（路径门下沉到全部触盘 helper）：Segment Plan
    /layout 携带的 bundle_dir 来自工作流输入，/prompt 请求可以把它当普通对象
    注入成任意路径——manifest 读写、段/锚/放大块/帧/条件化缓存文件与 GC 删除
    此前对调用方给的路径照单全收。本门与 resolve_bundle 同一判据：字符串层拒
    UNC 与 ``..``，再 realpath+commonpath 钉死束根。返回校验后的 realpath；
    违规返回 None——读路径视作缓存 miss，写/删路径跳过并告警。合法路径全部
    由束根生成永远通过，存量用户行为与缓存可见性不变。"""
    if not bundle_dir:
        return None
    text = str(bundle_dir)
    if text.startswith(("\\\\", "//")) or ".." in Path(text.replace("\\", "/")).parts:
        logging.warning("[LKH3] bundle_dir invalid (network path / parent traversal) - cache skipped: %r", text)
        return None
    try:
        root_real = os.path.realpath(_default_bundle_root())
        real = os.path.realpath(text)
        if os.path.commonpath((real, root_real)) != root_real:
            raise ValueError("outside bundle root")
    except (ValueError, OSError):
        logging.warning("[LKH3] bundle_dir outside bundle root %s - cache skipped: %r",
                        _default_bundle_root(), text)
        return None
    return real


def resolve_bundle(project_dir: str, identity: dict) -> dict | None:
    """Create/open the bundle folder for this film (the composer passes the
    auto-generated per-film subfolder, or the user's explicit path).  An
    empty path returns None - cache fully off.  Every resolve also runs one
    whole-bundle sweep pass over the other indexed bundles."""
    project_dir = (project_dir or "").strip()
    if not project_dir:
        return None
    # Manager PR #3478 审查#1/#4（路径门）：本函数的调用方虽已收拢为束根下的
    # 自动子目录，这里仍按纵深防御拒绝——字符串层先拒 UNC（网络连接面）与
    # ``..`` 上跳（两者都不该触碰文件系统），其余形态交给束根包含检查：
    # realpath+commonpath 钉死在束根内，盘符外/任意绝对目录一概拒绝。
    # makedirs 与后续缓存清扫（rmtree）因此绝不指向用户可指意的任意目录。
    if project_dir.startswith(("\\\\", "//")) or ".." in Path(project_dir.replace("\\", "/")).parts:
        logging.warning("[LKH3] project_dir invalid (network path / parent traversal) - cache disabled: %r", project_dir)
        return None
    bundle_dir = os.path.abspath(project_dir)
    try:
        _bundle_root = os.path.realpath(_default_bundle_root())
        if os.path.commonpath((os.path.realpath(bundle_dir), _bundle_root)) != _bundle_root:
            raise ValueError("outside bundle root")
    except ValueError:
        logging.warning("[LKH3] project_dir outside bundle root %s - cache disabled: %r",
                        _default_bundle_root(), project_dir)
        return None
    os.makedirs(bundle_dir, exist_ok=True)
    film_key = canonical_hash(identity)[:8]
    manifest = load_manifest(bundle_dir)
    if not isinstance(manifest, dict) or manifest.get("film_key") != film_key:
        # A foreign or stale folder: start THIS film's manifest.  The old
        # file is kept on disk as manifest.bak for forensics.
        if manifest is not None:
            try:
                shutil.copyfile(manifest_path(bundle_dir), manifest_path(bundle_dir) + ".bak")
            except OSError:
                pass
        manifest = {
            "version": 1,
            "film_key": film_key,
            "identity": identity,
            "created": _now(),
            "updated": _now(),
            PASS_FIRST: {},
            PASS_SECOND: {},
        }
    save_manifest(bundle_dir, manifest)
    update_index(film_key, bundle_dir)
    # 束解析即巡检：其它束按阈值整束清扫（活动束豁免）。
    sweep_latent_caches(active_dir=bundle_dir)
    return {"dir": bundle_dir, "film_key": film_key, "manifest": manifest}


def update_index(film_key: str, bundle_dir: str) -> None:
    if not film_key:
        return
    index = read_index()
    index[film_key] = {"path": bundle_dir, "updated": _now()}
    write_index(index)


def read_index():
    try:
        index_path = os.path.join(_user_cache_dir(), "index.json")
        with open(index_path, "r", encoding="utf-8") as handle:
            index = json.load(handle)
        return index if isinstance(index, dict) else {}
    except (OSError, ValueError):
        return {}


def write_index(index: dict) -> None:
    try:
        root = _user_cache_dir()
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "index.json"), "w", encoding="utf-8") as handle:
            json.dump(index, handle, ensure_ascii=False, indent=1)
    except OSError as exc:
        logging.info("[LKH3] project index write failed (bundles unaffected): %s", exc)


# ------------------------------------------------------- whole-bundle sweep


def sweep_latent_caches(active_dir: str | None = None) -> None:
    """束缓存自动清理：束内容（manifest + latent）全部可再生，所以到龄/
    超限直接**整束删除**。只删"确认是束"的文件夹（manifest.json 存在），
    防止索引指向被挪用的普通目录时误删；活动束豁免；删掉的束连同索引
    条目一并剔除，失效条目也顺带清理。

    阈值（环境变量，每次队列解析束时执行一次）：
    - LK_BUNDLE_CACHE_GB   全部束的磁盘占用上限（GB），最旧优先整束删。
                           默认 16，设 0 关闭清理。
    - LK_BUNDLE_CACHE_DAYS 束最后活动时间距今超过 N 天整束删除。默认 0
                           = 不按龄。
    """
    try:
        cap_gb = float(os.environ.get("LK_BUNDLE_CACHE_GB", "16") or 0)
    except (TypeError, ValueError):
        cap_gb = 16.0
    try:
        max_age_days = float(os.environ.get("LK_BUNDLE_CACHE_DAYS", "0") or 0)
    except (TypeError, ValueError):
        max_age_days = 0.0
    if cap_gb <= 0 and max_age_days <= 0:
        return
    # 豁免路径同过路径门（重审#1 口径统一：注入路径不获得豁免资格）。
    active = guarded_bundle_dir(active_dir)
    active = os.path.abspath(active) if active else None
    index = read_index()
    stale_keys = []
    bundles = []  # (mtime, film_key, path)
    for film_key, item in index.items():
        path = str((item or {}).get("path") or "")
        if not path or (active and os.path.abspath(path) == active):
            continue
        if not is_bundle(path):
            stale_keys.append(film_key)  # 文件夹已删/被挪用：索引条目失效
            continue
        try:
            bundles.append((os.stat(path).st_mtime, film_key, path))
        except OSError:
            stale_keys.append(film_key)
    if not bundles and not stale_keys:
        return

    changed = bool(stale_keys)
    for film_key in stale_keys:
        index.pop(film_key, None)
        logging.info("[LKH3] cache sweep: index entry stale, dropping %s", film_key)

    def _bundle_size(path: str) -> int:
        total = 0
        for base, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(base, name))
                except OSError:
                    pass
        return total

    freed = 0

    def _remove_bundle(film_key: str, path: str, size: int, why: str) -> None:
        nonlocal changed, freed
        try:
            shutil.rmtree(path)
            index.pop(film_key, None)
            changed = True
            freed += size
            logging.info("[LKH3] cache sweep: whole bundle deleted %s (%.1f MB, %s)",
                         path, size / (1 << 20), why)
        except OSError as exc:
            logging.info("[LKH3] cache sweep skipped %s: %s", path, exc)

    if max_age_days > 0:
        deadline = time.time() - max_age_days * 86400
        for mtime, film_key, path in list(bundles):
            if mtime < deadline:
                _remove_bundle(film_key, path, _bundle_size(path),
                               f"超过 {max_age_days:g} 天未活动")
    if cap_gb > 0:
        limit = int(cap_gb * (1 << 30))
        live = [(mtime, film_key, path) for mtime, film_key, path in bundles
                if os.path.isdir(path)]
        # 活动束也计入总量：否则一个巨大的活动束永远不会触发清扫（下一次
        # 换片才爆）。超限时最旧优先删除其他束，活动束自身最后才可能被删。
        if active:
            try:
                active_size = _bundle_size(active)
            except OSError:
                active_size = 0
            total = sum(_bundle_size(path) for _, _, path in live) + active_size
            if total > limit and live:
                live.sort(key=lambda entry: entry[0])  # 最旧优先
                for mtime, film_key, path in live:
                    if total <= limit:
                        break
                    size = _bundle_size(path)
                    _remove_bundle(film_key, path, size, "总量超限，最旧优先")
                    total -= size
                # 其他束删光仍超限：活动束是正在写入的当前片，保留（下次
                # 换片时它不再是活动束，按同规则最旧优先淘汰）。
        else:
            total = sum(_bundle_size(path) for _, _, path in live)
            if total > limit:
                live.sort(key=lambda entry: entry[0])  # 最旧优先
                for mtime, film_key, path in live:
                    if total <= limit:
                        break
                    size = _bundle_size(path)
                    _remove_bundle(film_key, path, size, "总量超限，最旧优先")
                    total -= size
    if changed:
        write_index(index)
    if freed:
        logging.info("[LKH3] cache sweep finished: %.2f GB freed this run", freed / (1 << 30))


# ------------------------------------------------- 束管理（前端面板，2026-11-20）
# 「改下游+静音上游」写入过「台账新鲜但内容混世代」条目（指纹不可检），唯一
# 清法是整束删除——但束目录自动哈希命名，用户找不到。这里给前端面板两个
# 后端原语：列表（索引驱动，顺带剔失效条目）与删除（只认索引在案且确认是
# 束的目录；路径永不跨 API 边界，film_key 仅作字典键查找，无注入面）。


def _dir_size(path: str) -> int:
    total = 0
    for base, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                pass
    return total


def list_bundles() -> list:
    """全部已知束的台账摘要，按最近活动倒序——束管理面板的数据源。"""
    index = read_index()
    out = []
    stale = []
    for film_key, item in index.items():
        path = str((item or {}).get("path") or "")
        manifest = load_manifest(path) if path else None
        if manifest is None:
            stale.append(film_key)  # 目录已删/被挪用：面板顺带清失效条目
            continue
        identity = manifest.get("identity") or {}
        out.append({
            "film_key": film_key,
            "path": path,
            "width": identity.get("width"),
            "height": identity.get("height"),
            "segments": identity.get("segment_count"),
            "clip": identity.get("clip_name"),
            "created": manifest.get("created"),
            "updated": manifest.get("updated"),
            "first": len(manifest.get(PASS_FIRST) or {}),
            "second": len(manifest.get(PASS_SECOND) or {}),
            "size": _dir_size(path),
        })
    if stale:
        index = read_index()
        for key in stale:
            index.pop(key, None)
        write_index(index)
    out.sort(key=lambda entry: entry.get("updated") or "", reverse=True)
    return out


def delete_bundle(film_key: str) -> dict:
    """手动整束删除（前端删除按钮）：film_key 只作索引键查找，路径不跨 API。

    与 sweep 同一安全门：目录必须在索引在案且 manifest.json 存在（is_bundle），
    防误删被挪用的普通目录；删除后连索引条目一并剔除。返回 {deleted, ...}
    供前端提示，失败不抛异常（理由进 reason）。
    """
    film_key = str(film_key or "").strip()
    index = read_index()
    item = index.get(film_key)
    path = str((item or {}).get("path") or "")
    if not path:
        return {"deleted": False,
                "reason": "This bundle is not in the index (possibly auto-swept already); refresh the list and retry"}
    if not is_bundle(path):
        index.pop(film_key, None)
        write_index(index)
        return {"deleted": False,
                "reason": "Directory is not a bundle (no manifest.json) — stale index entry dropped"}
    size = _dir_size(path)
    try:
        shutil.rmtree(path)
    except OSError as exc:
        return {"deleted": False, "reason": f"Delete failed: {exc}"}
    index.pop(film_key, None)
    write_index(index)
    logging.info("[LKH3] bundle manager: whole bundle deleted %s (%.1f MB, manual)", path, size / (1 << 20))
    return {"deleted": True, "path": path, "size": size}


def delete_bundles(film_keys) -> dict:
    """批量整束删除（束管理面板多选）：逐键走 delete_bundle 同一安全门，
    逐键独立成败——一个失败（索引缺失/非束目录）不拦其余。keys 由前端从
    列表接口原样带回，后端仍只认索引在案的条目，无路径参数。"""
    results = []
    deleted = 0
    freed = 0
    for key in list(film_keys or []):
        result = delete_bundle(key)
        results.append({"film_key": str(key), **result})
        if result.get("deleted"):
            deleted += 1
            freed += int(result.get("size") or 0)
    if deleted:
        logging.info("[LKH3] bundle manager: batch deleted %d/%d bundles, %.2f GB freed",
                     deleted, len(results), freed / (1 << 30))
    return {"results": results, "deleted": deleted, "freed": freed}


# ------------------------------------------------------- media digests
# 参考媒体不再入束：只算内容 hash 喂缓存键；媒体本体留在用户图上。
# hash 值与旧版 refs 写盘时代逐位一致——已有缓存键继续有效。


def _image_png_bytes(tensor: torch.Tensor) -> bytes:
    from PIL import Image  # local import: only needed for the content hash

    frame = tensor.detach().to("cpu")[0]
    array = frame.clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    buffer = _io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def _audio_wav_bytes(audio: dict) -> bytes:
    """Encode an AUDIO dict to WAV bytes (torchaudio → soundfile → stdlib)."""
    waveform, sample_rate = audio["waveform"], int(audio["sample_rate"])
    wave = waveform.detach().to("cpu")
    if wave.ndim == 3:
        wave = wave[0]
    try:
        import torchaudio
        buffer = _io.BytesIO()
        torchaudio.save(buffer, wave, sample_rate, format="wav")
        return buffer.getvalue()
    except Exception:
        pass
    try:
        import soundfile as sf
        buffer = _io.BytesIO()
        sf.write(buffer, wave.transpose(0, 1).numpy(), sample_rate, format="wav")
        return buffer.getvalue()
    except Exception:
        pass
    import wave as wave_mod
    import numpy as np
    samples = wave.transpose(0, 1).numpy()
    samples = (samples.clip(-1, 1) * 32767).astype("<i2")
    buffer = _io.BytesIO()
    with wave_mod.open(buffer, "wb") as handle:
        handle.setnchannels(samples.shape[1])
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


def _video_source_path(video):
    """Best-effort source path of a V3 VIDEO input (files only; in-memory
    components cannot be referenced by name).  Mirrors
    long_video._video_source_path's get_stream_source contract — kept local
    to avoid an import cycle."""
    source = getattr(video, "get_stream_source", None)
    if callable(source):
        try:
            source = source()
        except Exception:
            return None
    return source if isinstance(source, str) and os.path.isfile(source) else None


def shot_media_digests(shots) -> dict:
    """Compute the per-shot media content digests that feed the segment cache
    keys (content-based, NOT file names - swapping a reference image always
    misses the segment).  Pure hashing: nothing is written to disk; reference
    media stays wherever the user's graph keeps it.

    Returns {shot_number: {slot: content_hash}}."""
    digests = {}
    for shot_index, shot in enumerate(shots, start=1):
        if not isinstance(shot, dict):
            continue
        shot_str = str(shot_index)
        pairs = [
            ("first_frame", shot.get("first_frame"), "image"),
            ("last_frame", shot.get("last_frame"), "image"),
        ]
        for slot, tensor in enumerate(shot.get("images") or [], start=1):
            pairs.append((f"img{slot}", tensor, "image"))
        for slot, video in enumerate(shot.get("videos") or [], start=1):
            pairs.append((f"vid{slot}", video, "video"))
        for slot, audio in enumerate(shot.get("audios") or [], start=1):
            pairs.append((f"aud{slot}", audio, "audio"))
        for slot, value, kind in pairs:
            if value is None:
                continue
            name = f"shot{shot_index}_{slot}"
            try:
                if kind == "image" and isinstance(value, torch.Tensor):
                    digest = hashlib.sha256(_image_png_bytes(value)).hexdigest()
                elif kind == "audio":
                    audio = value if isinstance(value, dict) else None
                    digest = (hashlib.sha256(_audio_wav_bytes(audio)).hexdigest()
                              if audio is not None and audio.get("waveform") is not None else None)
                elif kind == "video":
                    digest = None
                    source = _video_source_path(value)
                    if source:
                        digest = sha256_file(source)
                    else:
                        save_to = getattr(value, "save_to", None)
                        if callable(save_to):
                            tmp = os.path.join(folder_paths.get_temp_directory(),
                                               f"_lkhash_{name}.mp4")
                            save_to(tmp, format="mp4", codec="h264")
                            try:
                                digest = sha256_file(tmp)
                            finally:
                                if os.path.exists(tmp):
                                    os.remove(tmp)
                else:
                    digest = None
                if digest:
                    digests.setdefault(shot_str, {})[slot] = digest
            except Exception as exc:
                logging.info("[LKH3] reference media hash failed (skipping %s): %s", name, exc)
    return digests


# ------------------------------------------------------- segment cache


def spec_hash(plan, index: int, seg_seed: int, sampling: dict, pass_name: str) -> str:
    """Content hash of ONE segment's full conditioning contract: the segment
    spec, film-level params, this segment's absolute seed, and (second pass)
    the refine recipe.  Changing any of these must miss this segment only."""
    return canonical_hash(_spec_payload(plan, index, seg_seed, sampling, pass_name))


def _spec_payload(plan, index: int, seg_seed: int, sampling: dict, pass_name: str) -> dict:
    """spec_hash 摘要前的载荷字典（独立出来供字节级兼容测试）。
    rehash（单镜抽卡 take）仅在非零时进载荷——0 缺席保证与旧版（无重掷特性
    时代码）的载荷逐字节同构：本特性升级对存量缓存零失效。"""
    segment = plan["segments"][index]
    _rehash_v = int((plan.get("rehash_map") or {}).get(str(index + 1), 0))
    spec = {
        "pass": pass_name,
        "segment": {
            key: segment.get(key)
            for key in ("duration", "prompt", "length", "loras",
                        "audio_mode",
                        "first_frame", "last_frame", "images", "videos", "audios")
        },
        # 媒体内容 hash（Composer 在 shot_media_digests 时计算）：段规格里的媒体
        # 字段只是文件名串，内容盲——换参考图必须通过这里才能 miss。
        "media": (plan.get("media_hashes") or {}).get(str(index + 1)),
        "seed": int(seg_seed),
        # 单镜抽卡 take（composer 后的单镜抽卡节点解析值）：非零才进载荷
        #（0 缺席 = 与旧版载荷逐字节同构，升级零缓存失效）。
        **(({"rehash": _rehash_v}) if _rehash_v else {}),
        "film": {
            key: plan.get(key)
            for key in ("film_prompt",) if plan.get(key) is not None
        } | {
            "width": plan.get("width"), "height": plan.get("height"),
            "latent_continue": bool(plan.get("latent_continue", True)),
            "audio_mode": plan.get("audio_mode"),
            # 参考图分辨率预算改变条件化但不改变画布——必须进键，否则切换后
            # 全部命中旧输出。
            "ref_image_size": plan.get("ref_image_size"),
        },
        "sampling": sampling,
    }
    return spec


def plan_content_hash(plan, index: int, seed_base: int, take: int = 0) -> str:
    """计划侧内容身份（2026-11-26 用户定案「匹配机制」）：对【计划/内容侧】字段
    （段规格、媒体内容 hash、片块、基种子、take）做 canonical 哈希——刻意【不含】
    采样配方（steps/sampler 等只影响怎么采，不影响「这是哪个剧本」）。

    用途：接力/精修逐镜校验「束内内容代次 vs 当前分段计划」——B 剧本的计划
    不得搭配 A 剧本的一跑 latent（精修以新计划条件化重绘旧代次内容 = 画面被
    拉向新剧本而音频 keep 旧剧本的音画异源）。与 spec_hash 的分工：spec=
    完整重采判据（含配方，配方一变全换代）；plan_hash=剧本身份（跨配方稳定，
    换步数/采样器不触发失配）。台账条目由一跑 note_segment 写入；legacy 条目
    无此字段 → 匹配校验跳过（重跑草稿臂后自动生效）。"""
    segment = plan["segments"][index]
    spec = {
        "segment": {
            key: segment.get(key)
            for key in ("duration", "prompt", "length", "loras",
                        "audio_mode",
                        "first_frame", "last_frame", "images", "videos", "audios")
        },
        "media": (plan.get("media_hashes") or {}).get(str(index + 1)),
        "seed": int(seed_base),
        **(({"rehash": int(take)}) if int(take) else {}),
        "film": {
            key: plan.get(key)
            for key in ("film_prompt",) if plan.get(key) is not None
        } | {
            "width": plan.get("width"), "height": plan.get("height"),
            "latent_continue": bool(plan.get("latent_continue", True)),
            "audio_mode": plan.get("audio_mode"),
            "ref_image_size": plan.get("ref_image_size"),
        },
    }
    return canonical_hash(spec)[:16]


def key_of(spec_hash: str, carry_hash: str) -> str:
    return hashlib.sha256((spec_hash + "|" + carry_hash).encode("utf-8")).hexdigest()


def save_segment(bundle_dir: str, pass_name: str, index: int, video, audio,
                 key: str | None = None) -> bool:
    """Persist a segment's latent pair.  First pass stores the UNTRIMMED
    output (the next segment's carry source); second pass stores the trimmed
    film span.  Atomic-ish: temp file + os.replace.  Uses safetensors
    directly (comfy.utils.load_torch_file dispatches by file extension, so
    it cannot round-trip arbitrary cache file names).  ``key``-qualified
    filenames make concurrent writers on one bundle dir safe (see
    segment_path)."""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return False
    path = segment_path(bundle_dir, pass_name, index, key)
    tmp = path + ".tmp"
    try:
        from safetensors.torch import save_file
        save_file(
            {"video": video.detach().to("cpu").contiguous(),
             "audio": audio.detach().to("cpu").contiguous()},
            tmp,
        )
        os.replace(tmp, path)
        return True
    except Exception as exc:
        logging.info("[LKH3] segment cache write failed (shot %d %s): %s", index + 1, pass_name, exc)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


def load_segment(bundle_dir: str, pass_name: str, index: int, key: str | None = None):
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return None
    path = segment_path(bundle_dir, pass_name, index, key)
    if not os.path.isfile(path):
        return None
    try:
        from safetensors.torch import load_file
        data = load_file(path, device="cpu")
        video, audio = data.get("video"), data.get("audio")
        if not isinstance(video, torch.Tensor) or not isinstance(audio, torch.Tensor):
            return None
        return {"video": video, "audio": audio}
    except Exception as exc:
        logging.info("[LKH3] segment cache read failed (shot %d %s): %s", index + 1, pass_name, exc)
        return None


def has_segment(bundle_dir: str, pass_name: str, index: int, key: str | None = None) -> bool:
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return False
    return os.path.isfile(segment_path(bundle_dir, pass_name, index, key))



# ---------------------------------------------------------------- anchor store
# 出口锚点库（一跑「续接来源=anchor」）：每个位置的采样输出尾窗（视频末
# CARRY_TOKENS 个 token + 音频末 CARRY_AUDIO_STEPS 步），**最新写入获胜**
# （2026-11-22 语义变更，原为写一次即不可变）。编辑任意分镜后：本轮下游按
# 旧锚点代次命中（批准窗口），下一轮按新锚点代次链式重采承接——全片一轮
# 收敛到最新编辑，剪辑点自愈（完整语义见 save_anchor_tail docstring）。
# 锚点是【真实采样 latent 尾窗】，不参与生成条件化的合成模板——采样过程
# 与 chained 路径逐位一致。


def anchor_path(bundle_dir: str, index: int, film_key: str | None = None) -> str:
    """镜头 index（0 基）输出尾部的锚点文件：为镜头 index+1 的续接提供固定上文。

    文件名内嵌 film_key（与 segment_path 的键内嵌同哲学）：束目录被两部片
    共用（历史手动目录）、或画布改尺寸导致身份重置时，旧片的锚点不会喂进新片。"""
    key = (film_key or "nokey")[:16]
    return os.path.join(bundle_dir, f"seg{index + 1:03d}_anchor_{key}.safetensors")


def load_anchor_tail(bundle_dir: str, index: int, film_key: str | None = None):
    """读镜头 index 的锚点尾部；不存在返回 None，损坏自愈（删除坏文件，
    下轮运行自动重建——R1-B 发现1：损坏文件曾被 isfile 幂等门永久锁死）。"""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return None
    path = anchor_path(bundle_dir, index, film_key)
    if not os.path.isfile(path):
        return None
    try:
        from safetensors.torch import load_file
        data = load_file(path, device="cpu")
        video, audio = data.get("video"), data.get("audio")
        if not isinstance(video, torch.Tensor) or not isinstance(audio, torch.Tensor):
            raise ValueError("Missing video/audio tensors")
        return (video, audio)
    except Exception as exc:
        logging.warning(
            "[LKH3] 锚点文件损坏（镜头%d %s）：%s——已删除，下轮运行将自动重建"
            "（该镜此前若在编辑区间外，本轮会退回 chained 续接一次）",
            index + 1, os.path.basename(path), exc,
        )
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def save_anchor_tail(bundle_dir: str, index: int, video, audio,
                     film_key: str | None = None) -> bool:
    """写镜头 index 的锚点尾部。**最新写入获胜**（2026-11-22 用户语义变更，
    原为写一次即不可变）：每次采样都覆写为本镜最新输出尾窗。下游镜的
    ledger 规则（记录 carry 哈希 == 当前锚点哈希）在其后一轮自然失配 →
    链式重采承接新上文 → 全片一轮收敛到最新编辑，2/3 之间的剪辑点自愈
    （不再永久钉住旧上下文）。抽卡经济：抽卡迭代轮（range 只含表内镜）每轮
    只花这些镜——下游不在 range 内不参与评估；与整片预览交错时，抽卡轮推进
    的锚点代次会在下一个整片轮让下游收敛重采一次（最新写入获胜的收敛语义，
    R2 深审注记）。force 死参数已删（R1 深审：语义被
    最新写入获胜吸收，全仓无调用方传）。

    不变量仍由 tmp + os.replace 原子写保证（同 save_segment）：
    进程中断/断电留下的只能是无人引用的 .tmp，绝不会是半截锚点（R1-B 发现1）。"""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return False
    path = anchor_path(bundle_dir, index, film_key)
    tmp = path + ".tmp"
    try:
        from safetensors.torch import save_file
        save_file(
            {
                "video": video.detach().to("cpu").contiguous(),
                "audio": audio.detach().to("cpu").contiguous(),
            },
            tmp,
        )
        os.replace(tmp, path)
        logging.info("[LKH3] anchor persisted: shot %d (later shots continue from pinned context)", index + 1)
        return True
    except Exception as exc:
        logging.info("[LKH3] anchor write failed (shot %d %s): %s", index + 1, os.path.basename(path), exc)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


# ------------------------------------------------------- upscale cache
# 逐镜放大缓存：学习型放大的 dense 前向是最贵的非采样开销（每镜数十秒），
# 「草稿→审片→接力二跑」的接力队列里一跑/精修都有缓存，唯独放大没有——
# 每次接力都白付一遍。键 = 输入切片内容哈希+倍率+模型+精度，文件名内嵌键
# （与 segment_path 同哲学：台账与文件不可能错位），无需 manifest。


def upscale_cache_path(bundle_dir: str, order: int, key12: str) -> str:
    """第 order 段（0 基）放大输出的缓存文件：段序号便于人读，键内嵌防错位。"""
    return os.path.join(bundle_dir, f"seg{order + 1:03d}_us_{key12}.safetensors")


def load_upscale_chunk(bundle_dir: str, order: int, key12: str):
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return None
    path = upscale_cache_path(bundle_dir, order, key12)
    if not os.path.isfile(path):
        return None
    try:
        from safetensors.torch import load_file
        data = load_file(path, device="cpu")
        video = data.get("video")
        if not isinstance(video, torch.Tensor):
            raise ValueError("Missing video tensor")
        return video
    except Exception as exc:
        # 损坏自愈：删除坏文件，本次重算、下次正常写（R1-C 发现4）
        logging.warning("[LKH3] upscale cache corrupted (segment %d %s): %s — deleted, recomputing this segment",
                        order + 1, os.path.basename(path), exc)
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def save_upscale_chunk(bundle_dir: str, order: int, key12: str, video) -> bool:
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return False
    path = upscale_cache_path(bundle_dir, order, key12)
    if os.path.isfile(path):
        return False
    tmp = path + ".tmp"
    try:
        from safetensors.torch import save_file
        save_file({"video": video.detach().to("cpu").contiguous()}, tmp)
        os.replace(tmp, path)
        return True
    except Exception as exc:
        logging.info("[LKH3] upscale cache write failed (segment %d %s): %s", order + 1, os.path.basename(path), exc)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


# ------------------------------------------------------- frame cache
# 逐镜解码帧缓存（2026-11-27 基石实验 v4/v5 认证，tools/exp_slice_decode_equiv.py）：
# 视频 VAE 解码是出片链最大非采样开销（512s/3337 帧≈精修采样同级），resume/
# 抽卡轮的大头是为未变镜重复解码。decode_temporal 逐块（5 token/块，窗口
# 7=5+2 overlap）解码+跨块 blend → 独立解码须补齐「首块 blend 伙伴（前镜尾
# 上下文）+ 末块前瞻（后镜头 5t）」，两端上下文帧裁掉后与整片嵌入 uint8
# 逐位相等；首跨度整窗（≡2+head_trim）与末跨度「缺哪侧省哪侧」边缘协议已
# 认证。dv2 起 prev 上下文吸收全局相位（内点 vo≡2 → 12t，切片起点拉回全局
# ≡0，tools/exp_frame_cache_phase2.py 逐位认证）。
# 键 = sha256(DV|own|prev|next|HxW|ht)[:12]：own/prev/next 为相邻镜
# second-pass 内容键（chained 语义下本镜变更→下镜 span 携带新 carry→下镜键
# 变，自失效与生成语义天然对齐）；ht=head_trim 帧数。存储 = raw uint8
# (n,H,W,3)（2026-11-27 用户拍板最快档：命中=顺序磁盘读贴 NVENC 地板，
# PNG/无损视频等于把解码请回来）。DV 翻牌=解码数值变更整体失效；上下文
# 常量（10t/5t）若调必须同步翻 DV。

# dv2（2026-12-03）：全局相位补差协议（内点 vo≡2 → prev_t=12）——切片几何
# 随相位变化，整体翻牌（此前止血门拒真成片，dv1 本就无真实成片缓存可失效）。

FRAME_CACHE_VERSION = "dv2"


def frame_cache_key(own_key: str, prev_key: str, next_key: str,
                    height: int, width: int, head_trim_frames: int = 0) -> str:
    """逐镜帧缓存键：相邻三代内容键+画布+裁头量+解码版本（键位归一纪律：
    own/prev/next 必须是 resolve 后的同一口径 second-pass 键，不得混入 0/1 基
    镜号——顺序键在这里是位置无关的内容寻址）。"""
    material = "|".join([
        FRAME_CACHE_VERSION, str(own_key), str(prev_key), str(next_key),
        f"{int(height)}x{int(width)}", str(int(head_trim_frames)),
    ])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


def frame_cache_path(bundle_dir: str, order: int, key12: str) -> str:
    """镜头 order（0 基）的帧缓存文件：段序号便于人读，键内嵌防错位。"""
    return os.path.join(bundle_dir, f"seg{order + 1:03d}_frames_{key12}.safetensors")


def load_frame_cache(bundle_dir: str, order: int, key12: str):
    """读镜头 order 的解码帧缓存（uint8 (n,H,W,3)）；不存在返回 None，
    损坏自愈（删除坏文件，本镜重解码——同 load_upscale_chunk 的 R1-C 发现4）。
    成功读出后 touch mtime：全命中轮没有任何写入（save 同键跳过），热链文件
    的 mtime 若停在首写轮，容量 LRU（gc_frame_cache）会把「最旧」误判到热链
    头上——标准 LRU touch 一行堵掉（R2 深审 P3-1；毫秒级元数据写）。"""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return None
    path = frame_cache_path(bundle_dir, order, key12)
    if not os.path.isfile(path):
        return None
    try:
        from safetensors.torch import load_file
        data = load_file(path, device="cpu")
        video = data.get("video")
        if not isinstance(video, torch.Tensor) or video.dtype != torch.uint8:
            raise ValueError("Missing uint8 video tensor")
        os.utime(path, None)  # LRU touch：命中=活跃，容量清扫先出清真陈旧代次
        return video
    except Exception as exc:
        logging.warning("[LKH3] frame cache corrupted (shot %d %s): %s — deleted, re-decoding this shot",
                        order + 1, os.path.basename(path), exc)
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def save_frame_cache(bundle_dir: str, order: int, key12: str, frames) -> bool:
    """写镜头 order 的解码帧缓存。已存在直接跳过（内容寻址=同键同内容）。
    tmp + os.replace 原子写（同 save_segment）：中断只留无人引用的 .tmp，
    绝不会是半截缓存。"""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return False
    path = frame_cache_path(bundle_dir, order, key12)
    if os.path.isfile(path):
        return False
    tmp = path + ".tmp"
    try:
        from safetensors.torch import save_file
        save_file({"video": frames.detach().to("cpu").contiguous()}, tmp)
        os.replace(tmp, path)
        return True
    except Exception as exc:
        logging.info("[LKH3] frame cache write failed (shot %d %s): %s",
                     order + 1, os.path.basename(path), exc)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


def frame_cache_budget_bytes() -> int:
    """帧缓存容量上限（字节）：LK_FRAME_CACHE_GB（整数 GB，默认 32；0=不设
    上限）。一个片冷轮 ~8.6GB（22 镜 raw uint8），草稿/精修两条画布链共存
    ~17GB——32GB 给两代余量；大长片用户可调大。"""
    raw = os.environ.get("LK_FRAME_CACHE_GB", "").strip()
    try:
        gb = int(raw) if raw else 32
    except ValueError:
        gb = 32
    return max(0, gb) * (1000 ** 3)


def gc_frame_cache(bundle_dir: str, max_bytes: int | None = None) -> int:
    """帧缓存容量上限清扫（LRU，2026-12-04 深审改版）。旧版按「当前 plan
    键集」引用计数删——同一束目录常有多条解码链共存（草稿/精修画布、HD
    片段 run、放大 hop），键集互斥导致每轮互删邻链刚写的缓存、片段 run
    清光全片其余镜；改为容量语义：frames 总字节超上限才按 mtime 从旧到新
    删到回落上限（mtime 新鲜度=活跃度：命中读盘有 LRU touch 兜底——见
    load_frame_cache；陈旧代次最先出清）。
    残存 .tmp 必清（中断写留下的整块垃圾，原子写语义下无引用）。非 frames
    命名（seg/anchor/us/未知）一律不动。max_bytes=None → 读
    LK_FRAME_CACHE_GB；0=不设上限。返回删除数。"""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return 0
    if max_bytes is None:
        max_bytes = frame_cache_budget_bytes()
    removed = 0
    try:
        names = os.listdir(bundle_dir)
    except OSError:
        return 0
    frames = []  # (mtime, size, path)——仅 frames 命名（*_frames_*.safetensors）
    for name in names:
        path = os.path.join(bundle_dir, name)
        if name.endswith(".tmp"):
            # 残存 .tmp 只可能是中断写（原子写语义下无引用）——整块帧数据，必清
            if "_frames_" in name:
                try:
                    os.remove(path)
                    removed += 1
                except OSError:
                    pass
            continue
        if "_frames_" not in name or not name.endswith(".safetensors"):
            continue
        try:
            st = os.stat(path)
        except OSError:
            continue
        frames.append((st.st_mtime, st.st_size, path))
    if max_bytes <= 0:
        return removed
    total = sum(size for _, size, _ in frames)
    frames.sort()  # mtime 旧 → 新
    for _mtime, size, path in frames:
        if total <= max_bytes:
            break
        try:
            os.remove(path)
            total -= size
            removed += 1
        except OSError:
            pass
    return removed


# ------------------------------------------------------- cond cache
# 条件化落盘缓存（2026-12-04）：精修预构建的 per-shot conditioning bundle
# （positive / av_latent 模板 / mux_audio / 元数据）按内容键落盘到束目录。
# 键口径见 long_video.cond_probe_key（超集探针）——不含种子/世代/采样调度：
# 抽卡换种、改调度全量重跑时条件化逐位不变，命中即零 TE/VAE 装载。
# 存储 = torch.save（payload 是嵌套 dict+张量，safetensors 平面格式装不下；
# weights_only=True 读回顺带钉死 payload 无任意对象逃逸）。VAE 对象引用在
# 写入侧剥除（long_video._cond_cache_strip）、读出侧从 plan 回注（
# _cond_cache_reinject）。文件族 segNNN_cond_<key12>.pt，与帧缓存
# （_frames_）互不误删，预算独立（LK_COND_CACHE_GB）。

COND_CACHE_VERSION = "cnd1"


def cond_cache_enabled() -> bool:
    """总开关：LK_COND_CACHE=0 一键停用（读+写全关，回退纯构建路径）。"""
    return os.environ.get("LK_COND_CACHE", "").strip() != "0"


def cond_cache_path(bundle_dir: str, order: int, key12: str) -> str:
    """镜头 order（0 基）的条件化缓存文件：段序号人读 + 键内嵌防错位。"""
    return os.path.join(bundle_dir, f"seg{order + 1:03d}_cond_{key12}.pt")


def cond_cache_budget_bytes() -> int:
    """条件化缓存容量上限（字节）：LK_COND_CACHE_GB（整数 GB，默认 8；0=不设
    上限）。一片 ~1-2GB（21 镜 embedding+参考 latent+mux 音频），草稿/精修
    两条画布链共存 ~4GB——默认 8GB 给两代余量；大长片用户可调大。"""
    raw = os.environ.get("LK_COND_CACHE_GB", "").strip()
    try:
        gb = int(raw) if raw else 8
    except ValueError:
        gb = 8
    return max(0, gb) * (1000 ** 3)


def load_cond_cache(bundle_dir: str, order: int, key12: str):
    """读镜头 order 的条件化缓存 bundle；不存在返回 None，损坏自愈（删除坏
    文件，本镜重建——同 load_frame_cache 哲学）。成功读出后 touch mtime：
    全命中轮零写入（save 同键跳过），热链文件的 mtime 若停在首写轮，容量
    LRU（gc_cond_cache）会把「最旧」误判到热链头上。weights_only=True 读回：
    payload 若混入任意对象此处即抛=损坏自愈路径，永不静默反序列化。"""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return None
    path = cond_cache_path(bundle_dir, order, key12)
    if not os.path.isfile(path):
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        bundle = payload.get("bundle") if isinstance(payload, dict) else None
        if payload.get("v") != COND_CACHE_VERSION or not isinstance(bundle, dict):
            raise ValueError("Payload shape mismatch")
        os.utime(path, None)  # LRU touch：命中=活跃，容量清扫先出清真陈旧代次
        return bundle
    except Exception as exc:
        logging.warning("[LKH3] conditioning cache corrupted (shot %d %s): %s — deleted, rebuilding this shot",
                        order + 1, os.path.basename(path), exc)
        try:
            os.remove(path)
        except OSError:
            pass
        return None


def save_cond_cache(bundle_dir: str, order: int, key12: str, payload: dict) -> bool:
    """写镜头 order 的条件化缓存。已存在直接跳过（内容寻址=同键同内容）。
    tmp + os.replace 原子写（同 save_frame_cache）：中断只留无人引用的
    .tmp，绝不会是半截缓存。写后即时 weights_only 试读验证：真实条件化
    载荷若混入 comfy 对象导致读回拒收，当场判失败（不留「每轮写成功→下轮
    读失败→删→重建」的死循环文件）。失败删 tmp 返回 False 不阻断构建主路径。"""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return False
    path = cond_cache_path(bundle_dir, order, key12)
    if os.path.isfile(path):
        return False
    tmp = path + ".tmp"
    try:
        torch.save({"v": COND_CACHE_VERSION, "bundle": payload}, tmp)
        torch.load(tmp, map_location="cpu", weights_only=True)
        os.replace(tmp, path)
        return True
    except Exception as exc:
        logging.info("[LKH3] conditioning cache write failed (shot %d %s): %s",
                     order + 1, os.path.basename(path), exc)
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


def gc_cond_cache(bundle_dir: str, max_bytes: int | None = None) -> int:
    """条件化缓存容量清扫（LRU，镜像 gc_frame_cache 的容量语义）：_cond_
    命名族总字节超上限才按 mtime 旧→新删到回落（陈旧代次最先出清）。残存
    .tmp 必清（中断写留下的整块垃圾，原子写语义下无引用）。非 _cond_ 命名
    （frames/first/second/anchor/us/未知）一律不动。max_bytes=None → 读
    LK_COND_CACHE_GB；0=不设上限。返回删除数。"""
    bundle_dir = guarded_bundle_dir(bundle_dir)
    if not bundle_dir:
        return 0
    if max_bytes is None:
        max_bytes = cond_cache_budget_bytes()
    removed = 0
    try:
        names = os.listdir(bundle_dir)
    except OSError:
        return 0
    entries = []  # (mtime, size, path)——仅 _cond_ 命名族
    for name in names:
        path = os.path.join(bundle_dir, name)
        if name.endswith(".tmp"):
            if "_cond_" in name:
                try:
                    os.remove(path)
                    removed += 1
                except OSError:
                    pass
            continue
        if "_cond_" not in name or not name.endswith(".pt"):
            continue
        try:
            st = os.stat(path)
        except OSError:
            continue
        entries.append((st.st_mtime, st.st_size, path))
    if max_bytes <= 0:
        return removed
    total = sum(size for _, size, _ in entries)
    entries.sort()  # mtime 旧 → 新
    for _mtime, size, path in entries:
        if total <= max_bytes:
            break
        try:
            os.remove(path)
            total -= size
            removed += 1
        except OSError:
            pass
    return removed


def miss_reason(manifest, pass_name: str, index: int, key: str, spec_hash: str, carry_hash: str) -> str:
    entry = (manifest or {}).get(pass_name, {}).get(str(index))
    if not entry:
        return "新段"
    if entry.get("spec_hash") != spec_hash:
        return "本镜规格或参数变更"
    if entry.get("carry_hash") != carry_hash:
        return "上游续接内容变更"
    return "键不匹配"


def note_segment(manifest: dict, pass_name: str, index: int, *, key, spec_hash, carry_hash,
                 seed: int, audio_mode: str | None = None, rehash: int = 0,
                 plan_hash: str | None = None, regen: int = 0) -> None:
    entries = manifest.setdefault(pass_name, {})
    entries[str(index)] = {
        "key": key, "spec_hash": spec_hash, "carry_hash": carry_hash,
        # seed = 基种子（不含重掷偏移）——锚点重定基判据比较的是它；
        # rehash 单记，旧台账无此字段视为 0（兼容）。
        "seed": int(seed), "rehash": int(rehash), "updated": _now(),
        **({"audio_mode": audio_mode} if audio_mode else {}),
        # 计划侧内容身份（匹配机制）：接力/精修逐镜校验「内容代次 vs 当前计划」。
        # None（旧调用方）缺席 = 旧台账条目，匹配校验对其跳过。
        **(({"plan_hash": plan_hash}) if plan_hash else {}),
        # 计划自适应再生标记（2026-11-26）：regen=1 的条目音频是【再生产物】，
        # 命中回放必须取缓存音频而非合成当前一跑音频（keep 合成只对非再生窗成立）。
        **(({"regen": int(regen)}) if regen else {}),
    }


def wrap_samples(data: dict, audio_mode: str | None = None) -> dict:
    """Rebuild a first-pass `samples` dict from a cached latent pair, shaped
    exactly like `_sample_bundle`'s return for the trim/collect path."""
    import comfy.nested_tensor
    samples = {"samples": comfy.nested_tensor.NestedTensor((data["video"], data["audio"]))}
    if audio_mode:
        samples["gh_h3_audio_mode"] = audio_mode
    return samples
