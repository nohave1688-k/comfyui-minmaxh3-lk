# ComfyUI MiniMax H3 LK (Long Video)

> **Language / 语言**: English (this document) | [中文](README_zh.md)

<div align="center">
  <img src="docs/wechat_qr.jpg" width="220" alt="Author WeChat QR"/>
  <p><b>WeChat QR — feedback &amp; community (Chinese only, no Q&amp;A). International users: please use GitHub Issues.</b></p>
</div>

> 🎉 **v3.0.0** — document-based storyboard import is complete: download the
> "script template" / "skill pack" right from the panel (AI assistants like
> Doubao/Qwen write conforming scripts for you), import-is-result semantics;
> audio seam healing converged; per-shot decode frame caching for speed.
> **Breaking: the segment-plan socket type was renamed to `LKH3_H3_SEGMENTS` —
> one re-connect of that wire is needed in saved workflows.**
> See [Upgrade & workflow compatibility](#upgrade--workflow-compatibility).

> Segmented multi-shot **audio+video** generation for the MiniMax H3 hybrid
> Ref2VA model — a long-video all-in-one pack rebuilt, tuned and integrated on
> top of T8's open-source work.
>
> T8-style two-pass HD: segmented first pass (T8 primitive decomposition) →
> packed AV-latent upscale → second-pass segmented refine, with the packed AV
> latent (joint video+audio generation and joint decode) carried end to end.
>
> 📂 Example workflow: [examples/v15_standard.json](examples/v15_standard.json) —
> the full-fidelity chain (composer + shot matrix + doc import / per-shot reroll
> + first pass → upscale → refine → decode / first-pass relay). Load it and the
> whole pipeline runs. The four in-chain LoRA loaders ship bypassed (they
> reference the maintainer's local files) - enable and pick your own look
> LoRAs as needed.

## 🙏 Credits

This pack stands on the shoulders of open source — without T8 there is no LK pack:

- **T8mars** — [comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8):
  the two-pass HD recipe, the primitive-decomposition first pass (GUIDER +
  SamplerCustomAdvanced), and the refine entry denoise parameters all align with
  T8's open implementation and published settings.

## Node overview (11 nodes)

| Node | Display name | Role |
|---|---|---|
| `LKH3Composer` | MiniMaxH3 Long-Video Composer (LK) | One-stop composition: whole-film prompt + model pick + shot collection + blank AV template |
| `LKH3Shot` | MiniMaxH3 Shot (LK) | One shot: duration, prompt, reference media, LoRA rows (panel-managed) |
| `LKH3ShotGroup` | MiniMaxH3 Shot Group (LK) | Up to 3 shots per node: shot 1 (main) carries the full reference sockets; shots 2/3 are panel-edited and inherit the main shot's references by default. Chaining group nodes head-to-tail lifts the 8-shot limit |
| `LKH3ShotMatrix` | MiniMaxH3 Shot Matrix (LK) | The whole film's storyboard in one node: grid table + popup editing (‹› flip shots with context), no shot-count limit. **Muting = soft delete**: the shot stays in place and renders as a 1-second empty placeholder on queue (other shots' caches untouched; downstream converges with one resample next round, fully reversible). Hard deletion changes the film identity (shot count → new bundle) and resamples the whole film |
| `LKH3ShotRehash` | MiniMaxH3 Per-Shot Reroll (LK) | Single-shot re-roll: a rerun-shot list (`7,12,14-20` mixed, silently fault-tolerant) × three modes — Reroll (new take every run, ledger memory across runs) / Freeze current (default safe mode) / Original take. Only listed shots resample; every other shot is a cache hit; draft review auto-decodes the rerun shots |
| `LKH3DocImport` | MiniMaxH3 Doc Import (LK) | A formatted script document (md/txt/docx) → Shot Matrix + Composer whole-film prompt. **Import-is-result**: the document is the single authority — line count = block count, prompts/durations/shell are overridden by the document, and the existing rows' reference media/LoRAs/mutes are cleared on import (a plain-language confirmation is shown before writing). "Clear shot references = No" keeps same-row reference assets — revising the same film's document doesn't require re-uploading references. The panel offers a **template download** (a self-documenting minimal script that imports as-is) and a **skill pack download** (install into Doubao/Qwen-style AI assistants to write conforming scripts) |
| `LKH3SegmentGuider` | MiniMax-H3 Segment Guider (LK) | First-pass GUIDER: owns the segmented loop (per-shot conditioning + LoRA + latent continuation), and emits its own SAMPLER/SIGMAS |
| `LKH3RefineSegments` | MiniMax-H3 Segmented Refine (LK) | Second pass: per-shot refine of the upscaled whole-film latent (HD conditioning re-encoded at the upscaled canvas, refine schedule, first-pass audio kept verbatim) |
| `LKH3AVLearnedUpscale` | MiniMax-H3 AV Learned Upscale (LK) | T8-style dense forward through the H3 upscale checkpoint (phase-corrected grid, continuous scale factors); the forward runs per-shot by default — peak VRAM is O(single shot) and does not grow with shot count (`forward batching = whole film at once` restores the old behavior) |
| `LKH3AVDecode` | MiniMax-H3 AV Decode & Save (LK) | Packed AV latent → frames + audio + final mp4. Auto mode: short films decode to frame tensors; extra-long films (whole-output buffer > 2 GiB, tunable via `LKH3_AV_TENSOR_LIMIT`) automatically switch to streaming-to-disk — the same single decode_temporal call, bit-identical output, RAM = one write block; a ten-minute film never OOMs. Video encoder defaults to `h264_nvenc` (NVIDIA hardware, speed-first; auto-fallback to libx264 when probing fails), or pick libx264 for best quality at the same CRF. **Every film automatically gets a companion `{name}_workflow.png`** (first frame + embedded full workflow) — drag it into ComfyUI to restore that video's generating workflow |
| `LKH3LoadFirstPass` | MiniMax-H3 First-Pass Relay (LK) | Rebuilds the packed AV latent from the draft (first-pass) per-shot cache in the project bundle — "draft → review → relay to second pass": decode the draft muted, review it, then mute the draft decode and queue the relay arm; the relay runs entirely on per-shot caches |

All nodes live in the `LK/MiniMax H3 Integration` category; the segment-plan
socket type is `LKH3_H3_SEGMENTS` (since v3.0.0; the old name
`LANXI_H3_SEGMENTS` is deprecated — that one wire must be re-connected in saved
workflows).

## Standard workflow (first pass, T8 primitive decomposition)

```
LKH3Shot / LKH3ShotGroup ×N ─shot sequence─▶ LKH3Composer ─segments──────▶ LKH3SegmentGuider ─GUIDER┐
                                    │           ├─blank AV template─▶ SamplerCustomAdvanced ◀─SIGMAS┤
                                    │           │                ▲noise (RandomNoise primitive)     │
                                    │           └─CLIP/VAE────▶ (wire to guider/refine/decode)          ─SAMPLER┘
                                    │
                                    └(SamplerCustomAdvanced LATENT output)─▶ LKH3AVDecode ─▶ images + audio ─▶ save video
```

- **LKH3Composer**: `film_prompt` is prepended to every shot's prompt (subject
  definitions / style block / `<Picture n>` tags); `aspect` + `megapixels`
  (default 0.5 MP) set the global canvas; `audio_mode` (lock_source /
  reference_only / native) controls the audio source; `latent_continue` toggles
  inter-segment latent continuation; `range_start/end` picks which shots run.
  Its **blank AV template** output (carrying the `lk_layout` layout) wires
  straight into SamplerCustomAdvanced's `latent_image` — no separate
  template/bridge nodes needed.
- **LKH3Shot / LKH3ShotGroup**: durations 1–15 s (H3's per-shot cap is 15 s;
  auto-snapped to the 17n+5 frame grid); reference media use native sockets
  (first/last frame, ref images ×6, ref videos ×2, ref audios ×3); LoRA rows
  are managed by the frontend panel (serialized in `shot_json`). A shot group
  packs ≤3 shots into one node (shots 2/3 panel-edited, inheriting the main
  shot's references); chaining group nodes lifts the 8-shot limit.
- **LKH3SegmentGuider**: composes the primitives split out of
  SamplerCustomAdvanced back into the segmented loop — per-shot conditioning +
  per-shot LoRA + latent continuation (previous shot's last 7 latent tokens /
  22 frames). SAMPLER/SIGMAS are generated by this node from the same
  steps/shifts recipe (single source of truth, no separate contract node). Each
  shot's sampler is rebuilt against that shot's own audio length (a whole-film
  contract sampler would mis-slice the packed per-segment tensors — see the
  node description).
- **Example workflow**: [`examples/v15_standard.json`](examples/v15_standard.json)
  — the full chain: composer + **Shot Matrix** + **doc import / per-shot
  reroll** + first pass (T8 primitives, 6-step distilled σ table) → upscale →
  refine → decode + **first-pass relay** (draft → review → relay to second pass).

## HD workflow (second pass)

```
First-pass LATENT ─▶ LKH3AVLearnedUpscale (→ ~1080p) ─▶ LKH3RefineSegments ─▶ LKH3AVDecode ─▶ HD film
                                                                          ▲ segments/CLIP/VAE wired from LKH3Composer
```

- **LKH3AVLearnedUpscale** (the only upscale node): dense forward through the
  H3 upscale checkpoint (phase-corrected grid, continuous scale factors),
  time-batched per shot — peak VRAM O(single shot); audio and `lk_layout`
  metadata pass through, the mask video half is resampled to the target canvas,
  and extra width/height/report_json info outputs are provided. 2.0× = 0.5 MP
  base canvas → H3's training ceiling ~1920×1088. The second pass decodes via
  **LKH3AVDecode** (decode_mode=auto splits by the whole-film output buffer:
  ≤2 GiB → frame tensors, beyond that → automatic streaming-to-disk mp4 — long
  films never hit the memory wall, RAM stays at one write block).
- **LKH3RefineSegments**: per-shot sliced refine with conditioning rebuilt at
  the **upscaled canvas** (HD re-encoding of reference images — equivalent to
  T8's HIGH-conditioning). The refine schedule is the **native_tail grid**:
  the tail of the first pass's own schedule truncated at `coarse_steps`, so
  the whole refine stays **on the distilled LoRA's training grid** (no OOD) —
  redraw strength is controlled solely by `base_steps`/`coarse_steps`
  (refine steps = base − coarse). The entry-σ widget (`refine_entry_sigma`)
  and its linear-ramp schedule were removed (2026-12-04): off-grid linear
  ramps measurably degrade distilled models. Noise comes from a
  **whole-film shared global noise field** sliced by position, so neighboring
  shots' reconstructions correlate. `carry_source`: anchor (fixed quality
  anchors, recommended) / chained (chained seams) / hybrid (anchor + refine
  tail mix) / none (diagnostics). `audio_policy="keep"` preserves the
  first-pass audio bit-for-bit (audio is resolution-independent; the second
  pass never rewrites it).

## Script workflow (document import)

Writing a script doesn't start from scratch: the panel's "template" button
downloads a **minimal script template with a built-in instructions section**
(the section is ignored by the parser on import — the whole file passes
validation as-is); edit the examples and it becomes your script. Or install the
"skill pack" into a Doubao/Qwen-style AI assistant and let it generate/revise
scripts to spec (when an import fails, paste the red diagnostics back to the AI
— the import-side diagnostics are the single authority, zero-drift repair).

- A script needs only four parts: a level-1 title / film synopsis (≤20 chars) /
  shell (seven English sections, field names fixed verbatim) / shot blocks
  (`**Block N · Ns s**` + `[Shot N]` lines). All hard rules are block-local:
  integer seconds 1–15 (≤8 recommended), consecutive block numbers, ≤2 shots
  per block, cut points on whole seconds within the block.
- Import = the document overrides the whole board (a plain-language
  confirmation before writing); "Clear shot references = No" keeps same-row
  reference assets so revising the same film doesn't require re-uploading.
- No cut-list table or absolute ranges needed: import reads only each block's
  prompt, integer duration and shell — the pipeline accumulates the timeline
  itself (a missing table yields a single ignorable yellow warning).

## Per-shot caching (project bundles, fully automatic)

Zero configuration: the composer automatically creates a cache bundle per film
under `output/LK_H3_projects/` (fully automatic — no UI control; set
`LK_BUNDLE_ROOT` for another drive/shared cache) — edit a shot, only that shot reruns:

```
{bundle}/
├─ manifest.json       per-segment cache keys (machine-read)
└─ segNNN_<key-prefix>_first/second.safetensors   segment caches
```

- **Per-segment cache**: edit a shot, only that shot reruns. Cache keys
  recursively include upstream content hashes + reference-media content hashes
  — any model/prompt/LoRA/reference/parameter change makes the right segments
  miss; stale data is never silently reused. When `range` starts mid-film, the
  previous shot's tail latent loads as continuation only if **its spec is
  unchanged** (seam identical to the whole-film run); if the previous shot was
  edited but not rerun, a **ground-truth chain backtrack** (2026-11-20) starts
  the run from the freshest upstream automatically — the backtracked range
  resamples first, then your requested shot continues; total cost is unchanged.
  Quick previews can set `LK_CARRY_GENERATION=loose` for the old behavior. If
  the previous shot's cache is absent (e.g. canvas/reference change → size
  change), it cold-starts — never attaches a wrong-shaped tail.
- **Known blind spot & self-rescue**: models wire through `io.Model`, so the
  pack cannot see upstream checkpoint / external LoRA strength changes (they
  don't miss). To rebuild the whole film's cache after such a change: delete
  the bundle, or set `LK_SEGMENT_CACHE=0` for one run. No need to hunt for the
  folder — the composer's **"🗂 Project bundles…" button** lists all bundles
  (canvas/shot count/cache segments/size/last activity) with per-bundle and
  batch delete (refused while a queue runs; the backend only deletes indexed
  directories with a manifest; deletion is irreversible).
- **Shot-group auto-compat**: group nodes flatten into the same plan channel —
  per-shot audio_mode, media content hashes and cache keys all apply
  automatically.
- **Identity**: a bundle's identity covers model/canvas/shot count only —
  editing one shot's prompt keeps the bundle; structural changes (new model,
  new canvas, shot count) start a new bundle.
- **Automatic cleanup**: bundle content is fully regenerable. When all bundles
  exceed `LK_BUNDLE_CACHE_GB` (default 16 GB, 0 disables), oldest bundles are
  deleted whole; `LK_BUNDLE_CACHE_DAYS` cleans by last activity (default 0 =
  off).
- Switch: `LK_SEGMENT_CACHE=0` disables caching entirely (no directory).
- Frame cache (decode speedup): per-shot uint8 frame caches live inside the
  bundle; `LK_FRAME_CACHE_GB` caps them (default 32 GB, 0 = unlimited) with
  oldest-first eviction (draft + refined canvas chains and stale generations
  coexist at roughly 17 GB per generation; 32 GB leaves headroom).
  `LK_FRAME_CACHE=0` disables the frame-cache arm entirely (falls back to
  whole-piece streaming decode).
- Conditioning cache (refine prebuild speedup): each shot's conditioning
  bundle (embeddings + reference latents) is cached inside the bundle keyed
  by prompt/media/length — the key excludes seed/generation and the sampling
  schedule, so re-roll rounds and schedule tweaks hit with zero text-encoder
  /VAE loads. `LK_COND_CACHE_GB` caps it (default 8 GB, 0 = unlimited);
  `LK_COND_CACHE=0` disables the arm entirely (falls back to full rebuild).

## Key mechanisms

- **Per-shot lazy conditioning + `release_clip` default off**: each shot's
  conditioning builds just before sampling. **Do not enable release_clip** —
  hot-reloading the int8-quantized 32B text encoder degrades reference
  embeddings: the first run after restart is fine, then queued runs gradually
  lose reference likeness (reproduced). It only saves VRAM at the cost of
  reference stability.
- **Prompts must match reference images**: appearance/wardrobe/accessory text
  must agree with the currently wired reference image (regenerate/rewrite after
  swapping images) — old-character text + new-character image = contradictory
  conditioning, which shows up as "doesn't look like the reference, doesn't
  follow the prompt".
- **Reference image size: prefer `match`**: references are area-matched to the
  canvas before conditioning (same as T8's official recipe). `max` sends large
  images as-is — visual token counts explode and may be truncated under newer
  ComfyUI's visual budget.
- **Nodes rebuild fresh per queue**: the composer/guider/refine declare
  `NOT_IDEMPOTENT` — conditioning and state are never reused across queues.
- **NaN defense**: if refine's `context_noise`/`carry_blend` and other
  float inputs receive NaN/invalid values from misaligned old canvases, they
  fall back to defaults with a warning (log keyword: "non-finite input") — no
  more polluted masks/schedules.
- **Schedule logs carry stage tags**: `sampling schedule (first pass shot N)` /
  `sampling schedule (second pass window N)` print the actual σ tables —
  distillation LoRAs only obey conditioning on their own σ trajectories; check
  these lines first when troubleshooting.
- **LK_debug forensics (default off)**: set `LK_DEBUG=1` and every run writes
  `user/LK_debug/` — pre/post-encoding reference PNGs, latent statistics
  (`refdbg.jsonl`), reference-latent re-decode evidence (`reflatent_*.png`).
  When references don't look right, check the re-decode first: if it decodes to
  the right person, conditioning is innocent and the problem is on the sampling
  side.
- **Sharpness anchor (long-film anti-softening)**: a film-level composer switch.
  After each shot samples, the previous shot's last frame is decoded as this
  shot's **additional reference image** — temporal attention matches the
  previous shot's true sharpness, blocking the per-shot "soft drift" of the
  latent continuation chain (photocopy effect; in testing it pushed the
  degradation onset from ~30 s past 40 s). Coexists with manual references
  (takes the next free reference slot; skipped with a warning when all 9 are
  full); enabling it switches conditioning back to per-shot lazy builds. Works
  in both carry modes; subset reruns decode the previous shot's stored tail as
  the start shot's reference automatically. Toggling it = changing conditioning
  → all shots resample once.
- **Latent continuation**: the previous shot's last 7 latent tokens (= 22
  frames) + 36 audio steps are written into the next shot's head, locked by a
  denoise mask; the duplicated span is trimmed on output — the whole film is
  frame-continuous.
- **Packed AV latent**: video [1,24,T,H/16,W/16] + audio [1,32,2,T_a] as a
  NestedTensor (`lk_layout` records the per-shot layout) — the common exchange
  format across all sampling/upscale/decode nodes.
- **aimdo streaming self-heal (torch 2.13-family incompatibility)**: ComfyUI's
  dynamic-VRAM streaming allocator (aimdo) fails under memory pressure — OOM
  without eviction while torch itself holds only a few hundred MB,
  `hostbuf_file_reader` lines in the log, non-deterministic failure positions.
  When this combination is detected, LK switches the whole process to classic
  estimate-based loading at package import (the process-level equivalent of
  `--disable-dynamic-vram`). Measured rationale: this ComfyUI build only has
  two coherent states — mixing classic and streaming models starves the
  classic model of VRAM (a 20GB DiT reduced to 66MB usable → fully offloaded,
  209 pin failures). Non-LK workflows in the same session are affected too,
  which is intended: under this combination streaming itself is the broken
  state. Set `LK_DYNAMIC_VRAM=1` to keep streaming on (for diagnostics, or
  once upstream ships a fixed build). **Recommended environment: PyTorch
  2.12.x+cu130** — aimdo streaming is fully functional there (machine-verified:
  full 21-shot refine 37 min at ~20 s/step, zero OOM); the guard stays silent
  on 2.12 (its trigger is torch ≥ 2.13). Torch 2.13 users keep the guard's
  classic loading (≈2× slower refine) or pass `--disable-dynamic-vram`
  explicitly — same behavior either way.
- **End-of-film model unload** (stability): after the AV decode node delivers
  a full film, all models are unloaded and caches emptied
  (`unload_all_models` + `soft_empty_cache`) — the next queued workflow starts
  from clean memory. This fixes a reproducible native crash (0xC0000005) where
  a full refine left ~32 GB of offloaded weights resident and the *next*
  workflow's first big model read died on dirty memory state. Review-slice
  decodes don't unload (the review→refine loop shouldn't pay a DiT reload
  every cycle); the next workflow reloads its models anyway, so the cost is
  seconds. Set `LK_EXIT_UNLOAD=0` to disable. Verify via the
  "film delivered: all models unloaded" log line after each full film.
- **Prompt optimizer SSRF gate + self-hosted endpoints**: the optimizer only
  sends requests to the built-in provider hosts (https, port 443) — an
  `api_url` pointing anywhere else falls back to the provider preset with a
  warning. To use a self-hosted endpoint (llama.cpp server, one-api gateway,
  LM Studio), list its hostname in the `LK_PROMPT_API_HOSTS` environment
  variable (comma/semicolon/space separated, hostnames or IPs only — no
  scheme/port/path/userinfo entries). Hosts on that list may use plain http
  and any port (local inference servers are usually plain http); schemes stay
  limited to http/https. This is an operator-controlled escape hatch — set at
  your own risk, and restart ComfyUI after changing it.
- **pi-H3 few-step distillation adapter (the `pi_flow` schedule)**: pi-H3 1.5
  (Stanford+Luma, pi-Flow v2 distillation, 2/4 steps, near-linear trajectory)
  is natively supported — **zero piFlow-package dependency** (the schedule
  formula and the diffusers→comfy adapter key map ship inside this pack, and
  behave bit-identically to the official `Load LakonLab Adapter` path; see
  `gh/adapter.py`). Usage: ① switch the upstream UNETLoader to
  `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (the adapter's training
  base); ② add `pi_h3_1_5_4step_adapter.safetensors` as a per-shot LoRA row in
  the storyboard (coexists with style LoRAs, applied in row order); ③ set
  scheduler `pi_flow` + sampler `euler` on BOTH the first-pass guider and the
  second-pass refine (pi_flow forces comfy's native FLOW_AV routing; a
  mismatched `dual_clock_euler` is auto-switched with a loud warning); ④
  recommended refine base/coarse = `4/2` (the tail of the pi-H3 grid
  `[1.0, 0.968, 0.9, 0.667, 0]` lands on the adapter's own trained step
  anchors — same redraw-strength semantics as the T8 recipe). Switching
  schedules swaps spec keys: T8 and pi-H3 recipes coexist per shot inside one
  bundle without touching existing caches. Steps outside {2, 4} run but
  quality is not guaranteed (soft log). DWD adapters (with `dwd_*` tensors)
  and quantized adapters are rejected with explicit guidance (they need a
  dedicated decode chain — phase 2). pi-H3 degrades visibly on short/loose
  prompts — feed it real script specs (MiniMax's official long-form format).
  Sparse attention (Sol-Attn/Spark) is not wired in: comfy's built-in
  `Model Sparse Attention` node falls back to full dense attention when its
  kernel is missing, so quality has no confound and the step-count speedup
  stands on its own.

## Install

### Option 1: ComfyUI Manager (recommended)

Manager → **Custom Nodes Manager** → **Install via Git URL**, paste:

```
https://github.com/nohave1688-k/comfyui-minmaxh3-lk
```

Manager clones the repo and installs the requirements.txt dependencies.

### Option 2: manual git clone

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/nohave1688-k/comfyui-minmaxh3-lk.git
```

Restart ComfyUI. To install dependencies manually:

```bash
pip install -r ComfyUI/custom_nodes/comfyui-minmaxh3-lk/requirements.txt
```

### Dependencies

- Hard deps (`requirements.txt`, installed by Manager): safetensors / numpy /
  Pillow / sentencepiece / transformers≥4.49 / accelerate /
  imageio-ffmpeg≥0.6.0 (torch is provided by ComfyUI)
- Requires the MiniMax H3 (Ref2VA hybrid) model files in the usual ComfyUI
  model folders
- **Second-pass upscale requires** the H3 upscale checkpoint
  `models/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`
  (T8's released latent upscale checkpoint) — without it the node's dropdown
  falls back to that default name and errors clearly at runtime (the
  interpolation upscale node was removed in v2.0.1; this is the only
  second-pass upscale path)

## Upgrade & workflow compatibility

- Node definitions come only from the installed code: **git pull → restart
  ComfyUI → Ctrl+F5 in the browser** upgrades everything; workflow files store
  only wiring and widget values.
- **v3.0.0 segment-plan socket renamed** `LANXI_H3_SEGMENTS` →
  `LKH3_H3_SEGMENTS`: opening an old workflow, the "segment plan" wire shows
  broken — re-connect the composer→guider/upscale/refine segment-plan wires
  once (nodes, widgets and other wiring are unaffected; a few wires per canvas).
- **v3.0.0 doc-import output renamed** "Whole-film prompt" (was "Shell
  prompt"): a display-name change only — existing wires are unaffected (wired
  by slot index).
- **v2.0.1 removed `LKH3AVUpscale`** (interpolation upscale): the upscale path
  is now solely `LKH3AVLearnedUpscale` (learned, requires the H3 upscale
  checkpoint under `models/latent_upscale_models/`). Old workflows containing
  the interpolation node show a missing-node prompt — re-wire the same
  connections to the learned upscale (same latent output contract; fill in
  scale_by).
- **Streaming-to-disk decode is merged into `LKH3AVDecode`** (the decode_mode
  widget): short films → frames, extra-long films → automatic streaming to
  disk (same single decode_temporal call, bit-identical to the tensor path).
  Old workflows containing the removed `LKH3AVDiskDecode` node should use
  `LKH3AVDecode`.
- v1.3.0 removed `LKH3ReferenceFocus`: old workflows show a missing-node
  prompt — wire reference photos straight into the shot reference sockets.
- Since v1.2.0 the second pass no longer has internal `upscale model`/`upscale
  factor` widgets — upscaling is external (see the learned upscale above).
  **If an old workflow shows `context re-noise = NaN` or `refine denoise =
  1.00`, it is a pre-slot-era archive**: re-wire from the upscale node or
  compare against the V15 template (v15_standard.json) — `context_noise 0.15`.
  NaN defense already backs this up: bad values fall back to defaults with a
  warning (log keyword "non-finite input"), never silently bad output.
- Widget discipline: **new widgets are append-only**; removals are allowed
  only with an onConfigure JS migration + a release note (the refine
  schedule/entry-σ widgets were removed this way in v3.1.0 — old canvases
  auto-migrate on load, no manual fix needed).

## Changelog

**v3.1.0**
- **Refine redraw control simplified to one path**: `refine_schedule` +
  `refine_entry_sigma` widgets removed — redraw strength is now solely
  `base_steps`/`coarse_steps` (the native_tail grid tail, always on-grid).
  absolute_linear measurably degraded distilled models (user-tested). Old
  canvases auto-migrate on load (the misaligned entry-σ value would otherwise
  silently land in `carry_blend`). Cache note: canvases whose entry-σ was
  exactly 0.30 keep their refine cache keys; other canvases re-sample the
  full refine once after upgrading (the removed value was a dead knob under
  native_tail — same output recipe, one-time cost).
- **Conditioning disk cache** (see cache section above) and **end-of-film
  model unload** (see troubleshooting) — both ship in this release.

**v3.0.0 (major)**

- **Doc import rebuilt around "import-is-result"**: parse-time diagnostics
  (errors block import / warnings highlighted); import = document overrides the
  whole board with a plain-language confirmation (line-count changes/deletion
  ranges/asset clears/shell swap/bundle switch), post-write verbatim
  verification with automatic rollback. The **minimal script spec** = title +
  synopsis (≤20 chars) + seven English shell sections + integer-second shot
  blocks — no cut-list table or absolute ranges needed (the pipeline reads
  only prompts/durations/shell and accumulates the timeline itself); remaining
  hard rules are block-local (integer seconds 1–15, consecutive block numbers,
  ≤2 shots per block, whole-second cuts inside the block).
- **Panel "template" download**: a self-parsing template with a built-in
  instructions section (ignored on import); a round-trip guard test pins the
  template↔parser sync.
- **Panel "skill pack" download**: Agent-Skills-compatible (`lk3-script-doc.zip`)
  — install into Doubao/Qwen-style assistants to generate/revise scripts; paste
  import diagnostics back to the AI for zero-drift repair; platforms without
  pack support can paste SKILL.md as a prepended instruction.
- **Doc-import output renamed "Whole-film prompt"** (was "Shell prompt");
  wiring unaffected.
- **Breaking: segment-plan socket renamed** `LANXI_H3_SEGMENTS` →
  `LKH3_H3_SEGMENTS` (re-connect once; see compatibility above).
- **Audio seam healing converged**: mute-valley edge softening v2 (duration
  unchanged, no splicing, minimum hole length + hard restore edge); heal-loop
  bug fixed (two-condition seam-free invariant — downstream of an edited cut
  no longer re-heals every round); anchor carry-over degradation (generation-advance key
  mismatch → read by ledger's old key + video pinned through heal, one round to
  converge, old-key files kept for rollback); reroll rounds defer healing
  (defer rounds are zero-cost).
- **Decode frame cache (speed)**: per-shot streaming decode frame cache with a
  bit-exact both-side-context protocol — hits read from cache with zero
  decoding, misses protocol-decode, an authentication gate falls back to
  whole-film decode (upgrades never break); upscale hop re-stamps/strips keys
  (plugging a stale-frame-on-model-swap hole).
- **Multi-round deep-review fix batch**: reroll key-domain normalization
  (0-based ledger × 1-based shot list once froze round 2), heal pin_foot
  direction inversion, cache_off NameError, stamp shadowing, route
  non-convergence, second-pass regen dead code, match-gate bypass, frame-cache
  phase misalignment — all P0/P1 items closed (full test suite green).

Earlier releases (v2.1.0 and before — Shot Matrix, per-shot reroll, doc import
v1, shot groups, learned upscale, sharpness anchor, bundle caching, mute-hole
softening, 1–15 s duration range, streaming decode history, RefMod removal):
see the [Chinese README changelog](README_zh.md#更新日志--changelog).

## Structure

```
gh/            engine (composer/shots, conditioning, dual-clock sampling, refine, AV decode, prompt optimizer, project bundles, learned upscale, doc import)
web/js/        unified frontend panel (shot-group LoRA rows, reference media, prompt optimizer, shot matrix, doc import)
locales/       zh locale pack (nodeDefs.json per node/input; English = the code schema baseline)
tests/         tests (streaming-decode equivalence, learned upscale, conditioning-gate pins, port naming, doc import/template/skill)
examples/      example workflows (v15 full chain) + script template (script_template.md) + script skill pack source (doc_skill/)
docs/          image assets
```

## API routes

`/lk/minimax_h3/loras` (LoRA list),
`/lk/minimax-h3/prompt-optimizer/*` (optimizer config/models/status),
`/lk/minimax_h3/doc_import/parse` (script parse),
`/lk/minimax_h3/doc_import/template` (script template download),
`/lk/minimax_h3/doc_import/skill` (script skill pack download).

## Development notes

- Shot data contract: the shot plan building in `gh/nodes.py` and the
  `shot_json` serialization in `web/js/minimax_h3_unified_v3.js` must stay in
  sync.
- **Widget discipline: append-only for additions** — workflows restore widget
  values by position; deleting/reordering misaligns old canvases. Removals
  are permitted only with an onConfigure JS migration + a release note (see
  the v3.1.0 refine-schedule removal for the pattern); deprecated widgets
  otherwise stay as no-op defaults.
- New inputs/outputs: sync `locales/zh/nodeDefs.json` (English display names
  live in the code schema; Chinese entries are organized per input name and
  output index, falling back to English).
- Sampling semantics: read `run_long_video` / `run_refine_segments` in
  `gh/long_video.py` and the dual-clock implementation in `gh/sampling.py`
  first; the T8 alignment rationale for the second-pass schedule is documented
  in the node tooltip and the `run_refine_segments` docstring.

## Credits

- **[T8mars / comfyui-minimax-h3-audio-T8](https://github.com/T8mars/comfyui-minimax-h3-audio-T8)**:
  the source of the two-pass HD recipe, the primitive-decomposition first-pass
  form, and the refine entry denoise parameters.

With thanks to open source: **the LK pack exists on top of T8's work.**

## License

[MIT](LICENSE).
