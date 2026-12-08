"""pi-H3 distillation-adapter support (LK-native, zero piFlow dependency).

pi-H3 1.5 adapters (``pi_h3_1_5_{2,4}step_adapter*.safetensors``) are NOT
standard style LoRAs:

- Keys are diffusers-style (``transformer_blocks.{i}.attn.to_out.0.lora_A.weight``),
  which core ComfyUI cannot resolve for MiniMax-H3 (ComfyUI-piFlow injects a
  global ``comfy.lora.model_lora_keys_unet`` monkey-patch for this; LK ships
  its own static key map instead so the pack works without piFlow installed).
- The file has two halves: full-replacement tensors (``adaln_proj``,
  ``proj_out``, ``norm_out``, ...) applied as comfy "set" weight patches, and
  rank-64 LoRA pairs (``to_out.0`` / ``ff.net.0.proj`` / ``ff.net.2``) applied
  through the regular LoRA patch machinery.

Mechanics are ported from ComfyUI-piFlow (Apache-2.0) ``lakonlab_loaders.py``
and ``modules/loader_utils.py`` — behaviour stays bit-compatible with the
official ``Load LakonLab Adapter`` path for the fp16 non-DWD adapters this
pack targets. DWD adapters and quantized (comfy_quant) adapter variants are
rejected with explicit guidance.
"""

from __future__ import annotations

import logging

import torch

import comfy.lora
import comfy.lora_convert
import comfy.utils
from comfy.utils import swap_scale_shift


# --- diffusers -> comfy key map (port of piFlow minimax_h3_to_diffusers) ---


def minimax_h3_diffusers_key_map(dit_config, output_prefix=""):
    """Map diffusers-style adapter keys to comfy MiniMax-H3 model keys.

    q/k/v are packed into ``attn.qkv_proj`` with row offsets; the swiglu fc1
    halves of ``ff.net.0.proj`` arrive swapped and run through
    ``swap_scale_shift``. ``dit_config`` is the core-loaded model's
    ``unet_config`` (num_layers / num_attention_heads / attention_head_dim /
    token_refiner_num_layers).
    """
    inner_dim = dit_config["num_attention_heads"] * dit_config["attention_head_dim"]
    key_map = {}

    def add_block_keys(prefix_from, prefix_to, block_map):
        qkv = f"{prefix_to}.attn.qkv_proj.weight"
        key_map[f"{prefix_from}.attn.to_q.weight"] = (qkv, (0, 0, inner_dim))
        key_map[f"{prefix_from}.attn.to_k.weight"] = (qkv, (0, inner_dim, inner_dim))
        key_map[f"{prefix_from}.attn.to_v.weight"] = (qkv, (0, inner_dim * 2, inner_dim))
        key_map[f"{prefix_from}.ff.net.0.proj.weight"] = (f"{prefix_to}.mlp.fc1.weight", None, swap_scale_shift)
        for k_from, k_to in block_map.items():
            key_map[f"{prefix_from}.{k_from}"] = f"{prefix_to}.{k_to}"

    refiner_block_map = {
        "norm1.weight": "norm1.weight",
        "norm2.weight": "norm2.weight",
        "attn.norm_q.weight": "attn.q_norm.weight",
        "attn.norm_k.weight": "attn.k_norm.weight",
        "attn.to_out.0.weight": "attn.out_proj.weight",
        "ff.net.2.weight": "mlp.fc2.weight",
    }
    block_map = {
        **refiner_block_map,
        "adaln_proj.linear.weight": "adaln_proj.linear.weight",
        "adaln_proj.linear.bias": "adaln_proj.linear.bias",
        "adaln_proj.folded_bias": "adaln_proj.linear.bias",  # the pruned base checkpoint's name for the bias
    }

    for index in range(dit_config.get("token_refiner_num_layers", 0)):
        add_block_keys(
            f"token_refiner.refiner_blocks.{index}",
            f"{output_prefix}token_refiner.blocks.{index}", refiner_block_map)

    for index in range(dit_config.get("num_layers", 0)):
        add_block_keys(f"transformer_blocks.{index}", f"{output_prefix}blocks.{index}", block_map)

    MAP_BASIC = {
        ("video_patch_proj.weight", "proj_in.weight"),
        ("video_patch_proj.bias", "proj_in.bias"),
        ("audio_patch_proj.weight", "audio_proj_in.weight"),
        ("audio_patch_proj.bias", "audio_proj_in.bias"),
        ("condition_proj.weight", "context_embedder.weight"),
        ("condition_proj.bias", "context_embedder.bias"),
        ("adaln_t_table", "time_embedder.table"),
        ("token_refiner.final_norm.weight", "token_refiner.final_norm.weight"),
        ("final_layer.norm.weight", "norm_out.norm.weight"),
        ("final_layer.adaln_proj.linear.weight", "norm_out.linear.weight"),
        ("final_layer.adaln_proj.linear.bias", "norm_out.linear.bias"),
        ("final_layer.adaln_proj.linear.bias", "norm_out.folded_bias"),
        ("final_layer.video_out.weight", "proj_out.weight"),
        ("final_layer.video_out.bias", "proj_out.bias"),
        ("final_layer.audio_out.weight", "audio_proj_out.weight"),
        ("final_layer.audio_out.bias", "audio_proj_out.bias"),
    }

    for comfy_k, diffusers_k in MAP_BASIC:
        key_map[diffusers_k] = f"{output_prefix}{comfy_k}"

    return key_map


# --- adapter state-dict split (port of piFlow split_adapter_state_dict) ---

_LORA_REQUIRED_PAIRS = (
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora_down.weight", ".lora_up.weight"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A", ".lora_B"),
)
_LORA_PRIMARY_SUFFIXES = tuple(suffix for pair in _LORA_REQUIRED_PAIRS for suffix in pair)
_LORA_COMPANION_SUFFIXES = _LORA_PRIMARY_SUFFIXES + (
    ".alpha",
    ".dora_scale",
    ".lora_A.bias",
    ".lora_B.bias",
    ".lora_mid.weight",
    ".reshape_weight",
)
_QUANTIZATION_POSTFIXES = (
    "scale_input",
    "scale_weight",
    "input_scale",
    "weight_scale",
    "weight_scale_2",
    "comfy_quant",
)


def _key_without_suffix(key, suffixes):
    for suffix in suffixes:
        if key.endswith(suffix):
            return key[:-len(suffix)]
    return None


def split_adapter_state_dict(adapter_sd):
    """Separate complete LoRA groups from tensors merged into the base model."""
    lora_roots = set()
    for key in adapter_sd:
        root = _key_without_suffix(key, _LORA_PRIMARY_SUFFIXES)
        if root is not None:
            lora_roots.add(root)

    for root in lora_roots:
        if not any(root + left in adapter_sd and root + right in adapter_sd
                   for left, right in _LORA_REQUIRED_PAIRS):
            raise ValueError("Incomplete LoRA pair for adapter layer: {}".format(root))

    lora_sd = {}
    full_sd = {}
    for key, value in adapter_sd.items():
        root = _key_without_suffix(key, _LORA_COMPANION_SUFFIXES)
        if root not in lora_roots:
            full_sd[key] = value
        else:
            lora_sd[key] = value
    return full_sd, lora_sd


def convert_diffusers_to_comfyui(state_dict, diffusers_weight, comfy_weight_map, cloned_weight_keys=None):
    """Port of piFlow convert_diffusers_to_comfyui (from convert_diffusers_mmdit).

    Updates ``state_dict`` in place; source tensors are never modified.
    ``comfy_weight_map`` is either a target key string or a tuple
    ``(key, offset_row_slice | None, transform | None)``.
    """
    if cloned_weight_keys is None:
        cloned_weight_keys = set()

    if isinstance(comfy_weight_map, str):
        state_dict[comfy_weight_map] = diffusers_weight
        return
    comfy_weight_key = comfy_weight_map[0]
    weight_convert_fun = comfy_weight_map[2] if len(comfy_weight_map) > 2 else (lambda a: a)
    offset = comfy_weight_map[1]
    converted_weight = weight_convert_fun(diffusers_weight)
    if offset is not None:
        updated_weight = state_dict.get(comfy_weight_key, None)
        if updated_weight is None:
            updated_shape = list(diffusers_weight.shape)
            updated_shape[offset[0]] = offset[1] + offset[2]
            updated_weight = torch.empty(
                updated_shape, device=diffusers_weight.device, dtype=diffusers_weight.dtype)
        elif comfy_weight_key not in cloned_weight_keys:
            updated_weight = updated_weight.clone()
            cloned_weight_keys.add(comfy_weight_key)
        if updated_weight.shape[offset[0]] < offset[1] + offset[2]:
            expanded_shape = list(diffusers_weight.shape)
            expanded_shape[offset[0]] = offset[1] + offset[2]
            expanded_weight = torch.empty(
                expanded_shape, device=diffusers_weight.device, dtype=diffusers_weight.dtype)
            _updated_weight = expanded_weight.narrow(offset[0], 0, updated_weight.shape[offset[0]])
            _updated_weight[:] = updated_weight
            updated_weight = expanded_weight
            cloned_weight_keys.add(comfy_weight_key)
        target_slice = updated_weight.narrow(offset[0], offset[1], offset[2])
        target_slice[:] = converted_weight
    else:
        updated_weight = converted_weight
    state_dict[comfy_weight_key] = updated_weight


# --- detection & application ---


def is_h3_adapter_sd(sd):
    """True when the state dict looks like a pi-H3/LakonLab adapter.

    Adapter tensors use raw diffusers prefixes as top-level keys
    (``transformer_blocks.``, ``final_layer.``, ...); style LoRAs never do
    (they carry ``diffusion_model.`` / ``lora_unet_``-style prefixes). Two
    distinct hits keep the check robust against single-key coincidences.
    """
    hits = set()
    for key in sd:
        if key.startswith(("transformer_blocks.", "token_refiner.refiner_blocks.",
                           "final_layer.", "proj_out.", "audio_proj_out.", "norm_out.",
                           "video_patch_proj.", "audio_patch_proj.", "condition_proj.")):
            hits.add(key.split(".", 1)[0])
            if len(hits) >= 2:
                return True
    return False


def _reject_unsupported(adapter_sd, name):
    dwd_keys = [k for k in adapter_sd if k.startswith("dwd_")]
    if dwd_keys:
        raise ValueError(
            f"LoRA '{name}' is a pi-H3 DWD adapter (dwd_* tensors). DWD needs its own "
            "pixel-decode chain and is not supported by the LK long-video pipeline yet — "
            "use the standalone piFlow workflow for DWD, or the non-DWD adapter here.")
    quant_keys = [k for k in adapter_sd if any(k.endswith("." + p) for p in _QUANTIZATION_POSTFIXES)]
    if quant_keys:
        raise ValueError(
            f"LoRA '{name}' is a quantized adapter ({quant_keys[0]} ...). Only the fp16 "
            "non-DWD pi-H3 adapters (e.g. pi_h3_1_5_4step_adapter.safetensors) are supported.")


def _apply_adapter_lora(model, lora_sd, dit_config, strength):
    """LoRA half through comfy's patch machinery with the diffusers rule added.

    Mirrors the key expansion of piFlow's ``model_lora_keys_unet`` monkey-patch;
    when piFlow happens to be installed the duplicate entries overwrite to the
    same values (idempotent).
    """
    key_map = comfy.lora.model_lora_keys_unet(model.model)
    diffusers_keys = minimax_h3_diffusers_key_map(dit_config, output_prefix="diffusion_model.")
    for k in diffusers_keys:
        if not k.endswith(".weight"):
            continue
        to = diffusers_keys[k]
        key_lora = k[:-len(".weight")]
        key_map["diffusion_model.{}".format(key_lora)] = to
        key_map["transformer.{}".format(key_lora)] = to
        key_map["lycoris_{}".format(key_lora.replace(".", "_"))] = to
        key_map[key_lora] = to

    lora = comfy.lora_convert.convert_lora(dict(lora_sd))
    loaded = comfy.lora.load_lora(lora, key_map)
    if len(loaded) < len(lora_sd) // 2:
        logging.warning(
            "[LKH3] pi-H3 adapter LoRA half partially resolved (%d/%d groups) — "
            "check the pack version against the base checkpoint.",
            len(loaded), len(lora_sd) // 2)
    if not loaded:
        raise ValueError(
            "pi-H3 adapter LoRA half resolved to zero patches — key map mismatch "
            "between the adapter file and this ComfyUI version.")
    patched = model.clone()
    patched.add_patches(loaded, strength)
    return patched


def apply_h3_adapter(model, adapter_sd, name="pi-H3 adapter", strength=1.0):
    """Apply a pi-H3 adapter onto a cloned ModelPatcher.

    Full-replacement tensors become comfy "set" weight patches (applied at
    strength 1.0, replacing any earlier patch on those tensors); the LoRA half
    goes through the regular LoRA patcher at ``strength``. Same split of
    responsibilities as piFlow's ``patch_model_with_adapter``, non-quantized
    path only.
    """
    _reject_unsupported(adapter_sd, name)
    full_sd, lora_sd = split_adapter_state_dict(adapter_sd)

    diffusion_model = model.model.diffusion_model
    dit_config = model.model.model_config.unet_config
    key_map = minimax_h3_diffusers_key_map(dit_config, output_prefix="")

    sd = {}
    cloned_weight_keys = set()
    unknown = []
    for key, value in full_sd.items():
        mapping = key_map.get(key)
        if mapping is not None:
            convert_diffusers_to_comfyui(sd, value, mapping, cloned_weight_keys)
        else:
            unknown.append(key)
    if unknown:
        logging.warning("[LKH3] pi-H3 adapter tensors not recognized, ignored: %s", unknown[:8])

    model_sd = diffusion_model.state_dict()
    ignored = [k for k in sd if k not in model_sd]
    if ignored:
        logging.warning("[LKH3] pi-H3 adapter tensors not in the model, ignored: %s", ignored)
    sd = {k: v for k, v in sd.items() if k in model_sd}

    for key, value in sd.items():
        expected = comfy.utils.get_attr(diffusion_model, key).shape
        if tuple(value.shape) != tuple(expected):
            raise ValueError(
                "pi-H3 adapter tensor {} has shape {}, expected {}. Partial replacement "
                "is not supported.".format(key, tuple(value.shape), tuple(expected)))

    patched = model.clone()
    for key in sd:
        # A full replacement supersedes whatever earlier patch owned the tensor.
        patched.patches.pop("diffusion_model." + key, None)
    patched.add_patches(
        {"diffusion_model." + key: ("set", (value,)) for key, value in sd.items()}, 1.0)

    if lora_sd:
        patched = _apply_adapter_lora(patched, lora_sd, dit_config, float(strength))
    return patched
