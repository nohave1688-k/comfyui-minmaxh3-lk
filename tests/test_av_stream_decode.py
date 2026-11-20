"""_BackgroundEncode tests (the live encoder machinery behind LKH3AVDecode's
streaming file delivery).

Run with the ComfyUI environment's python (no pytest needed):

    <aki>/python/python.exe -I tests/test_av_stream_decode.py

History: this file once also pinned the per-chunk protocol stream
(`_TemporalChunkStream`) and the motion denoiser. The 2026-11-18 A/B verdict
(whole-film single decode_temporal + write-through sink is the flicker-free
path; per-chunk streaming diverged in production) removed those machines and
their tests; the sink's equivalence is pinned by tests/test_decode_sink.py.
The encoder tests below cover LIVE code — the merged LKH3AVDecode file branch
instantiates `_BackgroundEncode` (gh/audio_ops.py `handle = _BackgroundEncode([...])`).
"""
import os
import sys
import tempfile
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_COMFY = os.path.abspath(os.path.join(_REPO, "..", ".."))
for path in (_COMFY, _REPO):
    if path not in sys.path:
        sys.path.insert(0, path)

from gh import audio_ops  # noqa: E402

if not hasattr(audio_ops, "_BackgroundEncode"):
    print("  SKIP: gh.audio_ops 无 _BackgroundEncode（结构变更，请同步守卫）")
    raise SystemExit(0)

_TMP_MP4S = []
_SEQ = [0]


def _tmp_mp4():
    _SEQ[0] += 1
    p = os.path.join(tempfile.gettempdir(), f"lkh3_enc_test_{os.getpid()}_{_SEQ[0]}.mp4")
    _TMP_MP4S.append(p)
    return p


def _bad_target():
    # 无扩展名路径：ffmpeg 试开输出即死（需先有 stdin 数据喂进才会走到输出打开）
    return os.path.join(tempfile.gettempdir(), f"lkh3_no_ext_{os.getpid()}_{_SEQ[0]}")


def _cmd(out_path):
    ff = audio_ops._resolve_ffmpeg()
    return [
        ff, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x64", "-r", "24",
        "-i", "pipe:", "-an", "-c:v", "libx264", "-preset", "ultrafast",
        "-crf", "30", "-pix_fmt", "yuv420p", out_path,
    ]


def _wait_death(handle, seconds=15):
    deadline = time.time() + seconds
    while handle._process.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    return handle._process.poll() is not None


def test_background_encode_roundtrip():
    """3MB through the bounded queue, then finish() — exit 0, no feed error."""
    handle = audio_ops._BackgroundEncode(_cmd(_tmp_mp4()))
    blob = bytes(range(256)) * (3 * 1024 * 1024 // 256)
    for _ in range(12):
        handle.put(blob[:256 * 1024])
    handle.close()
    handle.finish("roundtrip")
    assert handle._feed_error is None, f"feed error: {handle._feed_error!r}"
    assert handle._process.returncode == 0, f"rc={handle._process.returncode}"
    print("  ok  _BackgroundEncode round-trips 3MB through the bounded queue")


def test_background_encode_failure():
    """Deterministic encoder death (invalid muxer target): put() surfaces it.

    ffmpeg blocks reading stdin before opening the output, so the death only
    happens after the feeder starts — either put() or finish() must surface it.
    """
    handle = audio_ops._BackgroundEncode(_cmd(_bad_target()))
    try:
        for _ in range(8):
            handle.put(b"A" * (256 * 1024))
        handle.close()
        handle.finish("failure")
        assert handle._feed_error is not None or handle._process.returncode != 0, \
            "encoder failure was silently swallowed"
    except RuntimeError as exc:
        assert "ffmpeg" in str(exc)
    print("  ok  _BackgroundEncode surfaces deterministic encoder death")


def test_background_encode_put_after_death():
    """put() after the encoder died raises instead of blocking forever.

    ffmpeg blocks reading stdin before opening the (invalid) output, so feed
    one block first to start the feeder, wait for the death, then put again.
    """
    handle = audio_ops._BackgroundEncode(_cmd(_bad_target()))
    try:
        handle.put(b"A" * (256 * 1024))
    except RuntimeError:
        pass  # 首块就赶上死亡也合法
    assert _wait_death(handle), "invalid-target encoder did not die"
    try:
        handle.put(b"A" * (256 * 1024))
        raise AssertionError("put after death did not raise")
    except RuntimeError:
        pass
    print("  ok  put() after encoder death raises (never blocks)")


def test_background_encode_abort_while_full():
    """abort() while the queue is full and the encoder never drains — returns."""
    handle = audio_ops._BackgroundEncode([sys.executable, "-c", "import time; time.sleep(30)"])
    blocker = threading.Thread(target=handle.put, args=(b"A" * (256 * 1024),), daemon=True)
    blocker.start()
    time.sleep(0.3)  # 让阻塞成形
    t0 = time.time()
    handle.abort()
    assert time.time() - t0 < 10, "abort() wedged on a full queue"
    blocker.join(timeout=10)
    print("  ok  abort() kills first and never wedges on a full queue")


test_background_encode_roundtrip()
test_background_encode_failure()
test_background_encode_put_after_death()
test_background_encode_abort_while_full()

for _p in _TMP_MP4S:
    try:
        os.remove(_p)
    except OSError:
        pass
print("ALL TESTS PASSED")
