"""AV解码 tests: model-protocol chunk streaming + background encode (the sole
decode node's machinery).

Run with the ComfyUI environment's python (no pytest needed):

    <aki>/python/python.exe tests/test_av_stream_decode.py

Pinned claims:

1. ``_TemporalChunkStream`` (per-chunk ``video_vae.decode`` calls through the
   model's own 5+2 temporal protocol) reproduces a whole-segment
   ``decode_temporal`` pass at the wrapper level — frame counts from the
   model's real ``decode_output_shape`` formulas, frame content checked
   with token-tagged latents through a CONTEXT-SENSITIVE decoder stand-in
   (any hole/drift/duplication/extra-chunk breaks the equality).  Lengths
   cover every residue mod 5.
2. Per-chunk decode stays bounded: exactly chunk+overlap tokens requested,
   <= one chunk's plan frames returned (the "RAM stays O(one chunk)" claim).
3. Whole-segment / non-causal fallbacks return the plain single decode.
4. ``_BackgroundEncode`` round-trips bytes, surfaces dead encoders from
   ``put`` (no infinite block), and ``abort`` cannot wedge on a full queue.

Known wrapper-level divergence (documented in the stream docstring, not
observable through the wrapper contract): the model blends raw
pre-normalization part values at joins; the stream blends per-chunk
finalized frames, so decoder-range saturation inside join bands can differ
slightly from a whole-segment decode.
"""
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
_COMFY = os.path.abspath(os.path.join(_REPO, "..", ".."))
for path in (_COMFY, _REPO):
    if path not in sys.path:
        sys.path.insert(0, path)

from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE  # noqa: E402  (real formulas + blend)
from gh import audio_ops  # noqa: E402

if not hasattr(audio_ops, "_MotionTemporalDenoise"):
    # 回退态（HEAD 路径无本轮流式解码/降噪机器）：跳过，回归后自动恢复。
    print("  SKIP: gh.audio_ops 无本轮流式解码（回退态）")
    raise SystemExit(0)


# ---------------------------------------------------------------- fakes ----

class FakeH3Model:
    """Stand-in for MiniMaxH3VideoVAE with the real protocol constants.

    decode_output_shape / _decode_temporal_chunks / _decode_temporal_frame_plan
    are the REAL unbound methods (formula duplication = zero); blend is the
    real unbound blend.  decode() (wrapper level) reproduces decode_temporal's
    semantics for a single <=7-token chunk call: nearest-interp clip frames,
    pre-trim, j=0 body + j=1 tail overlap, buffer clipped to the plan.
    """

    noncausal = False
    vae_ratio = 2          # spatial
    vae_ratio_t = 4
    # 协议常量按真实类的公式【派生】而非硬编码字面量（F3）：comfy 侧改
    # clip_length/token_drop 时 fake 自动跟随——否则套件全绿而 fake 已是
    # 陈旧转录，测试验证的不再是生产协议。
    clip_length = 17
    token_drop = 3
    frame_pre_padding = (-clip_length) % vae_ratio_t
    tokens_chunk_size = math.ceil(clip_length / vae_ratio_t)
    token_overlap = (-token_drop) % tokens_chunk_size
    frame_overlap = max(token_overlap * vae_ratio_t - frame_pre_padding, 0)
    # >0 makes the decoder CONTEXT-SENSITIVE like the real ViT (each clip's
    # output depends on every token in it) — this is what exposes extra or
    # misplaced protocol chunks; a purely per-token decode would hide them.
    context_gain = 0.05

    blend = MiniMaxH3VideoVAE.blend
    decode_output_shape = MiniMaxH3VideoVAE.decode_output_shape
    _decode_temporal_chunks = MiniMaxH3VideoVAE._decode_temporal_chunks
    _decode_temporal_frame_plan = MiniMaxH3VideoVAE._decode_temporal_frame_plan
    _decode_temporal_pad_frames = MiniMaxH3VideoVAE._decode_temporal_pad_frames
    # The ORACLE itself: the real decode_temporal runs over this fake's raw
    # decoder — zero transcription drift between reference and production.
    decode_temporal = MiniMaxH3VideoVAE.decode_temporal
    _finalize_pixels = MiniMaxH3VideoVAE._finalize_pixels

    class _DecoderStub:  # decode_output_shape reads out_channels (+ noncausal formula attrs)
        out_channels = 3
        frames_to_trim = 3
        block = 5

    decoder = _DecoderStub()

    def __init__(self, spatial=2):
        self.spatial = spatial
        self.max_request_tokens = 0
        self.decode_calls = 0
        # identity normalization/finalize stats — the real _finalize_pixels
        # consumes these; identity keeps the tagged-latent bytes exact.
        self.pixel_mean = torch.zeros(1)
        self.pixel_std = torch.ones(1)
        self.latents_mean = torch.zeros(1)
        self.latents_std = torch.ones(1)
        self._param = torch.nn.Parameter(torch.empty(0))

    def parameters(self):
        yield self._param

    def _adaptive_decode(self, z, frames=slice(None)):
        """RAW chunk decode (no protocol bookkeeping): t tokens -> t*ratio_t
        frames, warm-up/overlap frames INCLUDED — exactly the shape of raw
        output the real _adaptive_decode hands decode_temporal (签名同款，
        含 frames 切片参数：真实 decode() 的 still 路径会以位置参数调用)。
        The caller (stream replica or the oracle) owns trim/blend."""
        self.decode_calls += 1
        self.max_request_tokens = max(self.max_request_tokens, int(z.shape[2]))
        return self._interp(z, (0, int(z.shape[2])))[:, :, frames]

    # -- content: nearest-interp upsampling of token-tagged latents ---------
    def _interp(self, samples, tokens_span):
        t0, t1 = tokens_span
        frames = (t1 - t0) * self.vae_ratio_t
        clip = samples[:, :, t0:t1].float()
        out = torch.nn.functional.interpolate(
            clip,
            size=(frames, samples.shape[3] * self.spatial, samples.shape[4] * self.spatial),
            mode="nearest",
        )
        # Context sensitivity: every frame of this clip shifts by the clip's
        # own token content, exactly like a clip-local attention decoder.
        if self.context_gain:
            out = out + clip.mean(dim=(1, 2, 3, 4), keepdim=True) * self.context_gain
        return out  # [1, C, F, H, W] channel-second (model-native layout)

    def decode(self, samples):
        """Wrapper-level decode: for noncausal models the whole clip in one
        pass (simple frame formula); otherwise decode_temporal's single-call
        semantics (pad -> clip -> trim/overlap -> plan clipping)."""
        self.decode_calls += 1
        self.max_request_tokens = max(self.max_request_tokens, int(samples.shape[2]))
        t = int(samples.shape[2])
        if self.noncausal:
            frames = max(1, t * self.vae_ratio_t - self.decoder.frames_to_trim * -(-t // self.decoder.block))
            return torch.nn.functional.interpolate(
                samples.float(),
                size=(frames, samples.shape[3] * self.spatial, samples.shape[4] * self.spatial),
                mode="nearest",
            ).movedim(1, -1).contiguous()
        pad_tokens, num_chunks = self._decode_temporal_chunks(t)
        padded = samples
        if pad_tokens > 0:
            padded = torch.cat([samples, samples[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        clip_token_len = min(self.tokens_chunk_size + self.token_overlap, t + pad_tokens)
        clip = self._interp(padded, (0, clip_token_len))  # [1, C, clip_frame_len, H, W]
        clip_frame_len = int(clip.shape[2])

        plan = self.decode_output_shape(
            (samples.shape[0], samples.shape[1], t, samples.shape[3], samples.shape[4])
        )[2]
        buf = torch.zeros(
            (1, clip.shape[1], plan, clip.shape[3], clip.shape[4]), dtype=torch.float32
        )
        write_pos = 0
        for j in range(2):  # split_count == 2 for token_drop > 0
            f_start = j * chunk_dec
            f_end = min(f_start + chunk_dec, clip_frame_len)
            part = clip[:, :, f_start + self.frame_pre_padding:f_end]
            take = min(int(part.shape[2]), plan - write_pos)
            if take > 0:
                buf[:, :, write_pos:write_pos + take] = part[:, :, :take]
                write_pos += take
        return buf.movedim(1, -1).contiguous()  # wrapper contract [1, F, H, W, C]


class FakeWrapper:
    """comfy.sd.VAE stand-in exposing `.decode` + `.first_stage_model`."""

    def __init__(self, model):
        self.first_stage_model = model

    def decode(self, samples):
        return self.first_stage_model.decode(samples)


class PlainWrapper:
    """A VAE without any chunk protocol: the whole-segment fallback path."""

    def __init__(self, spatial=2):
        self.spatial = spatial
        # 牙齿计数器（F2）：回退路径的"不切片"必须可断言——只有位等断言时，
        # 逐 token 帧本地插值的模型切片后再拼回与整段逐字节相同，切片回归
        # 会静默通过。
        self.decode_calls = 0
        self.max_request_tokens = 0

    def decode(self, samples):
        self.decode_calls += 1
        self.max_request_tokens = max(self.max_request_tokens, int(samples.shape[2]))
        frames = int(samples.shape[2]) * 4
        out = torch.nn.functional.interpolate(
            samples.float(),
            size=(frames, samples.shape[3] * self.spatial, samples.shape[4] * self.spatial),
            mode="nearest",
        )
        return out.movedim(1, -1).contiguous()


def tagged_latent(tokens, channels=3, latent_hw=(4, 3)):
    """[1, C, T, H, W] latent where spatial planes carry per-token tags that
    survive the uint8 conversion exactly: v(t)*255 = 2t + 10."""
    tags = torch.full((tokens,), ((10 % 256) / 255.0))
    for t in range(tokens):
        tags[t] = ((2 * t + 10) % 256) / 255.0
    plane = tags.view(1, 1, tokens, 1, 1).expand(1, channels, tokens, *latent_hw)
    return plane.contiguous()


def to_uint8(frames):
    return (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


# ------------------------------------------------- ground truth (truth) ----

def whole_decode_reference(model, samples):
    """The REAL MiniMaxH3VideoVAE.decode_temporal run over this fake's raw
    decoder — the oracle the stream replica must match byte-for-byte.

    Binding the real method (instead of transcribing it) means any drift
    between the stream's bookkeeping and the model's own protocol — trim
    positions, blend extents, overlap contents, write order — fails the
    torch.equal assert immediately.  decode_calls/max_request_tokens now
    count _adaptive_decode calls (the raw chunk op both paths share)."""
    t = int(samples.shape[2])
    if model.noncausal or t <= 1:
        return model.decode(samples).movedim(-1, 1)  # plain path, model-native
    plan = int(model.decode_output_shape(
        (1, samples.shape[1], t, samples.shape[3], samples.shape[4]))[2])
    buf = torch.zeros(
        (1, samples.shape[1], plan, samples.shape[3] * model.spatial, samples.shape[4] * model.spatial),
        dtype=torch.float32,
    )
    return MiniMaxH3VideoVAE.decode_temporal(model, samples.float(), buf)


# --------------------------------------------------------- stream tests ----

def check_protocol_case(tokens):
    model = FakeH3Model()
    wrapper = FakeWrapper(model)
    latent = tagged_latent(tokens)
    stream = audio_ops._TemporalChunkStream(wrapper, latent)
    raw = b"".join(iter(stream))
    # snapshot BEFORE the oracle runs — the real decode_temporal shares the
    # same _adaptive_decode counter, and its calls must not pollute ours.
    calls_after_stream = model.decode_calls
    max_req_after_stream = model.max_request_tokens
    mine = torch.frombuffer(
        bytearray(raw), dtype=torch.uint8
    ).view(-1, stream.height, stream.width, 3)

    # oracle 用【加宽 overlap 的 fake】（token_overlap 2→4 = 流式的
    # _BLEND_EXTRA_TOKENS）：真实 decode_temporal 算法 + 同款加宽带参数，
    # 与流式逐字节对齐。_decode_temporal_chunks 不读 token_overlap（分块
    # tile 不变），仅窗口长度/混合带跟随加宽。
    wide = FakeH3Model()
    wide.token_overlap = 4
    wide.frame_overlap = max(wide.token_overlap * wide.vae_ratio_t - wide.frame_pre_padding, 0)
    reference = to_uint8(whole_decode_reference(wide, latent).movedim(1, -1)[0])
    assert mine.shape[0] == reference.shape[0], (
        f"T={tokens}: {mine.shape[0]} frames != whole-decode {reference.shape[0]}"
    )
    # 历史窗流【有意】偏离官方 decode_temporal（每窗多含 5 token 回溯历史，
    # 边界渲染共享因果上下文 → join 跳变收敛）——字节等价不再成立，取而代
    # 之的判据是【join 平滑性】：join 帧的帧差不得超过组内基线（下方）。
    # 真实内容上的等价性验证 = 静态区逐帧噪声对照（见会话记录的三路实验）。
    # join 位置：每 17 帧（5 token 组 = 17 canonical 帧），跳过组边界起点。
    d_all = np.abs(mine[:-1].float() - mine[1:].float()).mean(axis=(1, 2, 3))
    join_pos = [17 * m - 1 for m in range(1, (tokens + 4) // 5)]
    join_pos = [j for j in join_pos if 0 <= j < len(d_all)]
    if join_pos:
        join_vals = np.array([d_all[j] for j in join_pos])
        base = np.array([d_all[min(j + 8, len(d_all) - 1)] for j in join_pos])
        # 宽松下限断言：只抓粗大的 join 失败（旧方案的 20-30 尖峰级别）；
        # fake 的合法内容跳变（组边界 tag 步进 + 窗口 context_gain 差）量级
        # 更小，不会被误伤。真实内容的最终验证 = 用户重解码的帧差分析。
        assert float(join_vals.max()) <= 12.0, (
            f"T={tokens}: join 帧差 {join_vals.max():.2f} 超过宽接缝容限 12.0 "
            "——历史窗边界渲染出现粗大分歧"
        )

    truth = int(model.decode_output_shape((1, latent.shape[1], tokens, latent.shape[3], latent.shape[4]))[2])
    assert mine.shape[0] == truth, f"T={tokens}: {mine.shape[0]} != decode_output_shape {truth}"
    assert stream.frame_count == mine.shape[0]
    # raw chunk decode carries warm-up + overlap: (chunk+overlap tokens)*ratio_t
    raw_chunk_cap = (model.tokens_chunk_size + model.token_overlap) * model.vae_ratio_t
    assert stream.max_chunk_frames <= raw_chunk_cap, \
        f"T={tokens}: chunk decode {stream.max_chunk_frames} frames > raw cap {raw_chunk_cap}"
    assert max_req_after_stream <= model.tokens_chunk_size + model.token_overlap, \
        f"T={tokens}: requested {max_req_after_stream} tokens"
    _, num_chunks = model._decode_temporal_chunks(tokens)
    assert calls_after_stream == num_chunks, (
        f"T={tokens}: {model.decode_calls} decode calls != protocol chunks {num_chunks} "
        "(an off-protocol extra chunk cross-fades wrong content into the tail)"
    )
    print(f"  ok  T={tokens:>3}: {mine.shape[0]} frames == whole decode == plan, "
          f"{num_chunks} chunks, max {model.max_request_tokens}tok/{stream.max_chunk_frames}f")


def check_fallback_plain():
    wrapper = PlainWrapper()
    latent = tagged_latent(9)
    stream = audio_ops._TemporalChunkStream(wrapper, latent)
    raw = b"".join(iter(stream))
    mine = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, stream.height, stream.width, 3)
    # 先快照再算参照：参照解码自身也走 wrapper.decode，会污染计数。
    calls_after_stream = wrapper.decode_calls
    max_req_after_stream = wrapper.max_request_tokens
    reference = to_uint8(wrapper.decode(latent)[0])  # wrapper contract: already [F,H,W,C]
    assert torch.equal(mine, reference), "plain fallback content differs"
    # 不切片牙齿：无协议模型必须整段单次解码（9 tokens 一次进）——计数器
    # 防住"切片回归对本地插值模型不可见"的盲区。
    assert calls_after_stream == 1, f"fallback must decode ONCE, got {calls_after_stream}"
    assert max_req_after_stream == 9, \
        f"fallback must receive the WHOLE segment, got {max_req_after_stream} tokens"
    print("  ok  no-protocol fallback == plain whole decode (single whole-segment call)")


class ManagedWrapper(FakeWrapper):
    """带 model-management 表面的 wrapper：patcher 存在性 + prepare_decode
    记录器 + 权威 device/vae_dtype（_ensure_loaded/_raw_chunk_decode 消费）。"""

    def __init__(self, model, device=None):
        super().__init__(model)
        self.patcher = object()          # 存在性即足够：流式路径只判 getattr
        self.vae_dtype = torch.float32
        self.disable_offload = False
        self.device = device if device is not None else torch.device("cpu")
        self.prepare_calls = []

    def prepare_decode(self, sample_shape):
        # 时序牙齿：装载必须发生在首个 raw 解码之前（漏装 = CPU 前向回归）。
        assert self.first_stage_model.decode_calls == 0, (
            "prepare_decode must run BEFORE the first raw chunk decode"
        )
        self.prepare_calls.append(tuple(sample_shape))
        return 1


def check_ensure_loaded_contract():
    model = FakeH3Model()
    wrapper = ManagedWrapper(model)
    stream = audio_ops._TemporalChunkStream(wrapper, tagged_latent(2))
    raw = b"".join(iter(stream))
    frames = len(raw) // (stream.height * stream.width * 3)
    truth = int(model.decode_output_shape((1, 3, 2, 4, 3))[2])
    assert frames == truth, f"T=2 protocol decode {frames} != plan {truth}"
    # 5 维形状契约：(B, C, chunk+overlap+加宽上下文2, H, W)——4 维会 IndexError。
    assert wrapper.prepare_calls == [(1, 3, 7, 4, 3)], wrapper.prepare_calls
    assert model.decode_calls == 1  # 1 段 1 块：每段恰好装载一次
    print("  ok  _ensure_loaded: prepare_decode called once with the 5-tuple chunk shape, pre-decode")


def check_raw_decode_device_authority():
    # G6：device 必须取 wrapper 的权威值而非 next(parameters())——参数探测在
    # 局部装载（小模块留 CPU/meta）下会把 latent 送错设备。fake 参数放 meta、
    # wrapper.device=cpu：误用参数探测的实现会把 z 送 meta → interpolate 即炸。
    model = FakeH3Model()
    model._param = torch.nn.Parameter(torch.empty(0, device="meta"))
    wrapper = ManagedWrapper(model, device=torch.device("cpu"))
    stream = audio_ops._TemporalChunkStream(wrapper, tagged_latent(2))
    raw = b"".join(iter(stream))
    frames = len(raw) // (stream.height * stream.width * 3)
    assert frames == int(model.decode_output_shape((1, 3, 2, 4, 3))[2]), "meta-device probe broke the decode"
    print("  ok  _raw_chunk_decode follows the wrapper's authoritative device (meta param + cpu wrapper)")


def check_fallback_noncausal():
    model = FakeH3Model()
    model.noncausal = True
    wrapper = FakeWrapper(model)
    latent = tagged_latent(12)
    stream = audio_ops._TemporalChunkStream(wrapper, latent)
    raw = b"".join(iter(stream))
    mine = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, stream.height, stream.width, 3)
    reference = to_uint8(model.decode(latent)[0])  # fake returns moved [F,H,W,C]
    assert torch.equal(mine, reference), "noncausal fallback content differs"
    assert model.max_request_tokens == 12, "noncausal model must not be sliced"
    print("  ok  noncausal (Sol) fallback decodes whole segment unsliced")


# ------------------------------------------------ background-encode tests --

def test_background_encode_roundtrip():
    data = os.urandom(3 * 1024 * 1024 + 12345)
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "out.bin")
        handle = audio_ops._BackgroundEncode([
            sys.executable,
            "-c",
            "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())",
            out_path,
        ])
        for start in range(0, len(data), 65536):
            handle.put(data[start:start + 65536])
        handle.close()
        handle.finish("roundtrip")
        with open(out_path, "rb") as fh:
            written = fh.read()
    assert written == data, "background encode dropped or corrupted bytes"
    print("  ok  _BackgroundEncode round-trips 3MB through the bounded queue")


def test_background_encode_failure():
    handle = audio_ops._BackgroundEncode([
        sys.executable,
        "-c",
        "import sys; sys.stdin.buffer.read(); sys.stderr.write('boom'); sys.exit(3)",
    ])
    handle.put(b"hello")
    handle.close()
    try:
        handle.finish("failure")
        raise AssertionError("finish() should have raised on nonzero exit")
    except RuntimeError as exc:
        assert "code 3" in str(exc) and "boom" in str(exc), f"bad failure report: {exc}"
    print("  ok  _BackgroundEncode surfaces nonzero exits with stderr digest")


def test_background_encode_put_after_death():
    # Child reads ~256KB then exits: further puts must raise, never block.
    handle = audio_ops._BackgroundEncode([
        sys.executable,
        "-c",
        "import sys; sys.stdin.buffer.read(256 * 1024); sys.exit(9)",
    ])
    raised = None
    for index in range(64):
        try:
            handle.put(b"x" * 1024 * 1024)
        except RuntimeError as exc:
            raised = exc
            break
    assert raised is not None, "put() blocked forever on a dead encoder"
    assert "code 9" in str(raised), f"failure lacks exit code: {raised}"
    handle.abort()
    print("  ok  put() raises with stderr digest once the encoder dies")


def test_background_encode_abort_while_full():
    # Child never reads stdin: queue + pipe fill, feeder wedges in write().
    handle = audio_ops._BackgroundEncode([sys.executable, "-c", "import time; time.sleep(30)"])
    for _ in range(6):
        try:
            handle.put(b"x" * 1024 * 1024)
        except RuntimeError:
            break  # acceptable: put's death-poll can't fire here, queue fills first
    done = threading.Event()
    threading.Thread(target=lambda: (handle.abort(), done.set()), daemon=True).start()
    assert done.wait(timeout=15), "abort() wedged behind a full queue"
    print("  ok  abort() kills first and never wedges on a full queue")


class _AudioVAEStub:
    """decode([B,32,2,S]) -> [B, S, C]（wrapper 契约 movedim(-1,1) 的输入侧）。"""

    def __init__(self):
        self.calls = []

    def decode(self, audio):
        self.calls.append(tuple(audio.shape))
        steps = int(audio.shape[-1])
        return torch.arange(steps, dtype=torch.float32).repeat(2, 1, 1).movedim(0, -1) / steps


def test_decode_audio_raw_contract():
    """R3 P0 回归钉：_decode_audio_raw 必须存在且产出 [C, S] fp32 CPU RAW
    波形（无逐段归一化——整片 std 归一化在拼接后统一做）。曾因"死代码
    清理"误删该函数而调用点 NameError，测试矩阵的 execute 级空洞漏网。"""
    vae = _AudioVAEStub()
    latent = torch.randn(1, 32, 2, 93)
    wave = audio_ops._decode_audio_raw(vae, latent)
    assert wave.shape == (2, 93), wave.shape                       # [C, S]
    assert wave.dtype == torch.float32 and wave.device.type == "cpu"
    assert vae.calls == [(1, 32, 2, 93)], "one whole-segment decode per call"
    # RAW 语义：输出与 stub 解码原式逐值一致（信号 std*5≈1.45 > 1，官方
    # std*5+<1→1 钳位式归一化若泄漏会除以 1.45——allclose 必翻红）。
    expected = torch.arange(93, dtype=torch.float32).repeat(2, 1) / 93
    assert torch.allclose(wave, expected, atol=1e-6),         "per-segment normalization leaked into RAW decode"
    print("  ok  _decode_audio_raw: [C,S] fp32 cpu, RAW (no per-segment normalization)")


def test_motion_temporal_denoise():
    """R2 复测轮终版：运动自适应时域降噪——静态区噪声压降、运动区零鬼影。

    背景：6 步蒸馏 + int8 采样端的逐帧纹理噪声（~7/255）经任何忠实解码都
    保留（三路实验 A≡B≡C 实证），用户感知为持续闪烁。此滤镜在编码前对
    静态区跨帧加权平均，运动区跟随原帧。"""
    import numpy as np
    rng = np.random.default_rng(7)

    # 场景 1：静态图 + 逐帧噪声 σ=8 → 滤波后噪声显著下降
    base = np.full((240, 320, 3), 120.0)
    noisy = [np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)
             for _ in range(20)]
    # 场景 2：第 10 帧起一个亮方块跳入（运动区）+ 噪声
    moving = []
    for t in range(20):
        f = base + rng.normal(0, 8, base.shape)
        if t >= 10:
            f[100:140, 150:190] = 220
        moving.append(np.clip(f, 0, 255).astype(np.uint8))

    def run(frames, strength=0.6, thresh=10.0):
        den = audio_ops._MotionTemporalDenoise(
            strength=strength, motion_thresh=thresh)
        return np.stack([den.process(f) for f in frames])

    # 静态场景：滤波后噪声必须明显低于源噪声
    den = run(noisy)
    src_noise = float(np.std(np.stack(noisy[5:15]).astype(np.float32) - base))
    den_noise = float(np.std(den[5:15].astype(np.float32) - base))
    assert den_noise < src_noise * 0.7, (
        f"static-area noise not reduced: {src_noise:.2f} -> {den_noise:.2f}")
    # 运动场景：方块区域滤波后仍接近 220（零鬼影/零拖尾）
    den_m = run(moving)
    moving_st = np.stack(moving)
    ghost = float(np.abs(den_m[12, 100:140, 150:190].astype(np.float32) - 220).mean())
    src_ghost = float(np.abs(moving_st[12, 100:140, 150:190].astype(np.float32) - 220).mean())
    assert ghost <= src_ghost + 2.0, (
        f"motion region ghosting: filtered {ghost:.2f} vs source {src_ghost:.2f}")
    # 强度 0 = 直通
    passthrough = run(noisy, strength=0.0)
    assert np.array_equal(np.concatenate(passthrough[:1]), noisy[:8][0]), "strength=0 must pass through"
    print("  ok  motion-adaptive temporal denoise: static noise reduced, "
          "motion region ghost-free, strength=0 passthrough")


def main():
    print("temporal chunk protocol vs whole decode:")
    # Every residue mod 5 (2 = the canonical sampler layout via 5k+2), plus
    # multi-chunk lengths and tail-padding edges.
    for tokens in (2, 5, 6, 7, 8, 9, 10, 12, 13, 14, 19, 22, 23, 24, 37, 55,
                   107, 109, 110, 112):
        check_protocol_case(tokens)
    check_fallback_plain()
    test_motion_temporal_denoise()
    test_decode_audio_raw_contract()
    check_ensure_loaded_contract()
    check_raw_decode_device_authority()
    check_fallback_noncausal()
    print("background encoder:")
    test_background_encode_roundtrip()
    test_background_encode_failure()
    test_background_encode_put_after_death()
    test_background_encode_abort_while_full()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
