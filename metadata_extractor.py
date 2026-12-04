"""
Fast, zero-dependency metadata extractor for ComfyUI generated assets.

Reads PNG (tEXt/zTXt/iTXt + IHDR) and WebP (RIFF chunks + dimensions) by
seeking past pixel data, then parses ComfyUI's embedded `prompt` JSON into
a concise summary for hover display.
"""

from __future__ import annotations

import json
import os
import re
import struct
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def read_png_metadata(filepath: str | Path) -> Tuple[Dict[str, str], Optional[Tuple[int, int]]]:
    """Read PNG text chunks (tEXt, zTXt, iTXt) and IHDR dimensions without reading IDAT bytes."""
    text_chunks: Dict[str, str] = {}
    dimensions: Optional[Tuple[int, int]] = None

    with open(filepath, "rb") as f:
        sig = f.read(8)
        if sig != PNG_SIGNATURE:
            return text_chunks, dimensions

        while True:
            header = f.read(8)
            if len(header) < 8:
                break
            length, chunk_type = struct.unpack(">I4s", header)

            if chunk_type == b"IHDR" and length >= 8:
                data = f.read(length)
                f.seek(4, os.SEEK_CUR)  # CRC
                w, h = struct.unpack(">II", data[:8])
                dimensions = (w, h)
            elif chunk_type == b"tEXt":
                data = f.read(length)
                f.seek(4, os.SEEK_CUR)
                sep = data.find(b"\x00")
                if sep != -1:
                    key = data[:sep].decode("latin-1", errors="replace")
                    val = data[sep + 1 :].decode("utf-8", errors="replace")
                    text_chunks[key] = val
            elif chunk_type == b"zTXt":
                data = f.read(length)
                f.seek(4, os.SEEK_CUR)
                sep = data.find(b"\x00")
                if sep != -1 and sep + 2 <= len(data):
                    key = data[:sep].decode("latin-1", errors="replace")
                    comp_method = data[sep + 1]
                    if comp_method == 0:
                        try:
                            val = zlib.decompress(data[sep + 2 :]).decode("utf-8", errors="replace")
                            text_chunks[key] = val
                        except zlib.error:
                            pass
            elif chunk_type == b"iTXt":
                data = f.read(length)
                f.seek(4, os.SEEK_CUR)
                sep = data.find(b"\x00")
                if sep != -1 and sep + 3 <= len(data):
                    key = data[:sep].decode("latin-1", errors="replace")
                    comp_flag = data[sep + 1]
                    comp_method = data[sep + 2]
                    rest = data[sep + 3 :]
                    # Skip language tag and translated keyword (two null-terminated strings)
                    null1 = rest.find(b"\x00")
                    if null1 != -1:
                        rest = rest[null1 + 1 :]
                        null2 = rest.find(b"\x00")
                        if null2 != -1:
                            payload = rest[null2 + 1 :]
                            if comp_flag == 1 and comp_method == 0:
                                try:
                                    payload = zlib.decompress(payload)
                                except zlib.error:
                                    payload = b""
                            text_chunks[key] = payload.decode("utf-8", errors="replace")
            elif chunk_type == b"IEND":
                break
            else:
                # Skip IDAT and any other chunks without reading pixel payload into memory
                f.seek(length + 4, os.SEEK_CUR)

    return text_chunks, dimensions


def read_webp_metadata(filepath: str | Path) -> Tuple[Dict[str, str], Optional[Tuple[int, int]]]:
    """Read WebP RIFF metadata chunks (EXIF / XMP) and dimensions."""
    text_chunks: Dict[str, str] = {}
    dimensions: Optional[Tuple[int, int]] = None

    with open(filepath, "rb") as f:
        riff = f.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WEBP":
            return text_chunks, dimensions

        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            chunk_id = hdr[:4]
            chunk_size = struct.unpack("<I", hdr[4:8])[0]
            pad = chunk_size % 2

            if chunk_id == b"VP8X" and chunk_size >= 10:
                data = f.read(chunk_size)
                w = 1 + int.from_bytes(data[4:7], "little")
                h = 1 + int.from_bytes(data[7:10], "little")
                dimensions = (w, h)
                if pad:
                    f.seek(1, os.SEEK_CUR)
            elif chunk_id == b"VP8 " and chunk_size >= 10 and dimensions is None:
                data = f.read(min(chunk_size, 16))
                if len(data) >= 10 and data[3:6] == b"\x9d\x01\x2a":
                    w = struct.unpack("<H", data[6:8])[0] & 0x3FFF
                    h = struct.unpack("<H", data[8:10])[0] & 0x3FFF
                    dimensions = (w, h)
                f.seek(chunk_size - len(data) + pad, os.SEEK_CUR)
            elif chunk_id == b"VP8L" and chunk_size >= 5 and dimensions is None:
                data = f.read(min(chunk_size, 8))
                if len(data) >= 5 and data[0] == 0x2F:
                    bits = struct.unpack("<I", data[1:5])[0]
                    w = (bits & 0x3FFF) + 1
                    h = ((bits >> 14) & 0x3FFF) + 1
                    dimensions = (w, h)
                f.seek(chunk_size - len(data) + pad, os.SEEK_CUR)
            elif chunk_id in (b"EXIF", b"XMP "):
                data = f.read(chunk_size)
                if pad:
                    f.seek(1, os.SEEK_CUR)
                decoded = data.decode("utf-8", errors="ignore")
                # ComfyUI SaveAnimatedWEBP / SaveWEP embeds "prompt:{...}" or "workflow:{...}" in EXIF/XMP
                for key in ("prompt", "workflow"):
                    idx = decoded.find(f"{key}:")
                    if idx != -1:
                        json_str = _extract_balanced_json(decoded[idx + len(key) + 1 :])
                        if json_str:
                            text_chunks[key] = json_str
            else:
                f.seek(chunk_size + pad, os.SEEK_CUR)

    return text_chunks, dimensions


def _extract_balanced_json(text: str) -> Optional[str]:
    """Extract the first balanced JSON object from a string."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def _is_link(val: Any) -> bool:
    return isinstance(val, list) and len(val) == 2 and isinstance(val[0], (str, int)) and isinstance(val[1], int)


def _get_node(prompt: Dict[str, Any], ref: Any) -> Optional[Tuple[str, Dict[str, Any]]]:
    if not _is_link(ref):
        return None
    nid = str(ref[0])
    node = prompt.get(nid)
    if isinstance(node, dict):
        return nid, node
    return None


def _resolve_scalar(prompt: Dict[str, Any], val: Any, depth: int = 0) -> Any:
    """Resolve a direct scalar or follow simple primitive/passthrough nodes."""
    if depth > 6:
        return None
    if not _is_link(val):
        return val
    found = _get_node(prompt, val)
    if not found:
        return None
    _, node = found
    inputs = node.get("inputs", {})
    # Common primitive / wrapper node input names
    for k in ("value", "int", "float", "number", "seed", "noise_seed", "steps", "cfg", "text", "string", "sampler_name", "scheduler"):
        if k in inputs and not _is_link(inputs[k]):
            return inputs[k]
    for v in inputs.values():
        if _is_link(v):
            resolved = _resolve_scalar(prompt, v, depth + 1)
            if resolved is not None:
                return resolved
    return None


def _short_model_name(name: str) -> str:
    """Strip directory prefixes and common weight extensions for compact display."""
    base = name.replace("\\", "/").split("/")[-1]
    for ext in (".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin"):
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    return base


def _trace_prompt_text(prompt: Dict[str, Any], ref: Any, visited: Optional[set] = None) -> Tuple[Optional[str], Optional[float]]:
    """Trace a conditioning link back to text prompts and optional FluxGuidance value."""
    if visited is None:
        visited = set()
    found = _get_node(prompt, ref)
    if not found:
        return None, None
    nid, node = found
    if nid in visited:
        return None, None
    visited.add(nid)

    ctype = str(node.get("class_type", ""))
    inputs = node.get("inputs", {})

    guidance: Optional[float] = None
    if "FluxGuidance" in ctype or "guidance" in inputs:
        g = _resolve_scalar(prompt, inputs.get("guidance"))
        if isinstance(g, (int, float)):
            guidance = float(g)

    if "ConditioningZeroOut" in ctype:
        return None, guidance

    # Direct text fields on CLIPTextEncode and variants
    for key in ("text", "clip_l", "t5xxl", "text_g", "text_l", "prompt", "positive", "string"):
        if key in inputs:
            val = inputs[key]
            if isinstance(val, str) and val.strip():
                return val.strip(), guidance
            if _is_link(val):
                resolved = _resolve_scalar(prompt, val)
                if isinstance(resolved, str) and resolved.strip():
                    return resolved.strip(), guidance

    # Follow conditioning passthrough links
    for key in ("conditioning", "conditioning_1", "conditioning_to", "positive", "negative"):
        if key in inputs and _is_link(inputs[key]):
            txt, sub_g = _trace_prompt_text(prompt, inputs[key], visited)
            if guidance is None:
                guidance = sub_g
            if txt:
                return txt, guidance

    return None, guidance


def _extract_models_and_loras(prompt: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]]]:
    models: List[str] = []
    loras: List[Dict[str, Any]] = []
    seen_models = set()
    seen_loras = set()

    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type", ""))
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue

        # Model / Checkpoint / UNET / GGUF loaders
        for key in ("ckpt_name", "unet_name", "model_name", "diffusion_model", "checkpoint"):
            val = inputs.get(key)
            if isinstance(val, str) and val.strip():
                short = _short_model_name(val.strip())
                if short not in seen_models:
                    seen_models.add(short)
                    models.append(short)

        # Standard LoraLoader / LoraLoaderModelOnly
        if "lora_name" in inputs and isinstance(inputs["lora_name"], str):
            raw = inputs["lora_name"].strip()
            if raw and raw.lower() != "none":
                short = _short_model_name(raw)
                strength = _resolve_scalar(prompt, inputs.get("strength_model", inputs.get("strength")))
                key_id = (short, strength)
                if key_id not in seen_loras:
                    seen_loras.add(key_id)
                    entry: Dict[str, Any] = {"name": short}
                    if isinstance(strength, (int, float)):
                        entry["strength"] = round(float(strength), 2)
                    loras.append(entry)

        # Power Lora Loader (rgthree) uses lora_1, lora_2, ... dicts with {on, lora, strength}
        if "power lora" in ctype.lower() or any(re.match(r"^lora_\d+$", k) for k in inputs):
            for k, v in inputs.items():
                if re.match(r"^lora_\d+$", k) and isinstance(v, dict):
                    if v.get("on", True) and isinstance(v.get("lora"), str) and v["lora"].strip():
                        short = _short_model_name(v["lora"].strip())
                        strength = v.get("strength")
                        key_id = (short, strength)
                        if key_id not in seen_loras:
                            seen_loras.add(key_id)
                            entry = {"name": short}
                            if isinstance(strength, (int, float)):
                                entry["strength"] = round(float(strength), 2)
                            loras.append(entry)

    return models, loras


def _extract_sampler_pass(prompt: Dict[str, Any], nid: str, node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    ctype = str(node.get("class_type", ""))
    inputs = node.get("inputs", {})
    if not isinstance(inputs, dict):
        return None

    lower = ctype.lower()

    # 1. All-in-one samplers: KSampler, KSamplerAdvanced, ClownsharKSampler, SharkSampler, etc.
    is_direct_sampler = (
        "ksampler" in lower
        or "clownshark" in lower
        or "sharksampler" in lower
        or "clownsampler" in lower
        or ("sampler" in lower and ("steps" in inputs or "sampler_name" in inputs))
    )

    # Exclude helper nodes like KSamplerSelect
    if "select" in lower or "options" in lower:
        is_direct_sampler = False

    if is_direct_sampler and "custom" not in lower:
        steps = _resolve_scalar(prompt, inputs.get("steps"))
        cfg = _resolve_scalar(prompt, inputs.get("cfg"))
        sampler_name = _resolve_scalar(prompt, inputs.get("sampler_name"))
        scheduler = _resolve_scalar(prompt, inputs.get("scheduler"))
        denoise = _resolve_scalar(prompt, inputs.get("denoise"))
        seed = _resolve_scalar(prompt, inputs.get("seed", inputs.get("noise_seed")))

        # Optional RES4LYF / ClownsharKSampler extras
        eta = _resolve_scalar(prompt, inputs.get("eta"))
        s_noise = _resolve_scalar(prompt, inputs.get("s_noise"))
        bongmath = _resolve_scalar(prompt, inputs.get("bongmath"))

        pos_text, guidance = _trace_prompt_text(prompt, inputs.get("positive"))
        neg_text, _ = _trace_prompt_text(prompt, inputs.get("negative"))

        info: Dict[str, Any] = {
            "node_id": nid,
            "node_type": ctype,
            "steps": steps,
            "cfg": cfg,
            "sampler": sampler_name,
            "scheduler": scheduler,
            "denoise": denoise,
            "seed": seed,
        }
        if guidance is not None:
            info["guidance"] = guidance
        if eta is not None and eta != 0.5:
            info["eta"] = eta
        if s_noise is not None and s_noise != 1.0:
            info["s_noise"] = s_noise
        if isinstance(bongmath, bool):
            info["bongmath"] = bongmath
        if pos_text:
            info["positive"] = pos_text
        if neg_text:
            info["negative"] = neg_text
        return info

    # 2. Modular samplers: SamplerCustom, SamplerCustomAdvanced
    if ctype in ("SamplerCustom", "SamplerCustomAdvanced") or ("samplercustom" in lower):
        info = {
            "node_id": nid,
            "node_type": ctype,
            "steps": None,
            "cfg": _resolve_scalar(prompt, inputs.get("cfg")),
            "sampler": None,
            "scheduler": None,
            "denoise": None,
            "seed": _resolve_scalar(prompt, inputs.get("noise_seed")),
        }

        # Noise node (RandomNoise)
        noise_node = _get_node(prompt, inputs.get("noise"))
        if noise_node:
            n_inputs = noise_node[1].get("inputs", {})
            seed = _resolve_scalar(prompt, n_inputs.get("noise_seed", n_inputs.get("seed")))
            if seed is not None:
                info["seed"] = seed

        # Sampler node (KSamplerSelect / ClownSampler / etc.)
        sampler_node = _get_node(prompt, inputs.get("sampler"))
        if sampler_node:
            s_inputs = sampler_node[1].get("inputs", {})
            s_name = _resolve_scalar(prompt, s_inputs.get("sampler_name"))
            info["sampler"] = s_name or sampler_node[1].get("class_type")

        # Sigmas / Scheduler node (BasicScheduler, BetaSamplingScheduler, Flux2Scheduler, SplitSigmas, etc.)
        _extract_sigmas_info(prompt, inputs.get("sigmas"), info)

        # Guider node (CFGGuider, BasicGuider, DualCFGGuider)
        guider_node = _get_node(prompt, inputs.get("guider"))
        if guider_node:
            g_inputs = guider_node[1].get("inputs", {})
            g_cfg = _resolve_scalar(prompt, g_inputs.get("cfg"))
            if g_cfg is not None:
                info["cfg"] = g_cfg
            pos_ref = g_inputs.get("positive", g_inputs.get("conditioning"))
            neg_ref = g_inputs.get("negative")
            pos_text, guidance = _trace_prompt_text(prompt, pos_ref)
            neg_text, _ = _trace_prompt_text(prompt, neg_ref)
            if guidance is not None:
                info["guidance"] = guidance
            if pos_text:
                info["positive"] = pos_text
            if neg_text:
                info["negative"] = neg_text
        else:
            pos_text, guidance = _trace_prompt_text(prompt, inputs.get("positive"))
            neg_text, _ = _trace_prompt_text(prompt, inputs.get("negative"))
            if guidance is not None:
                info["guidance"] = guidance
            if pos_text:
                info["positive"] = pos_text
            if neg_text:
                info["negative"] = neg_text

        return info

    return None


def _extract_sigmas_info(prompt: Dict[str, Any], ref: Any, info: Dict[str, Any], depth: int = 0) -> None:
    if depth > 5:
        return
    found = _get_node(prompt, ref)
    if not found:
        return
    _, node = found
    ctype = str(node.get("class_type", ""))
    inputs = node.get("inputs", {})

    if info.get("steps") is None and "steps" in inputs:
        info["steps"] = _resolve_scalar(prompt, inputs.get("steps"))
    if info.get("scheduler") is None:
        if "scheduler" in inputs:
            info["scheduler"] = _resolve_scalar(prompt, inputs.get("scheduler"))
        elif "Scheduler" in ctype:
            info["scheduler"] = ctype.replace("Scheduler", "")
    if info.get("denoise") is None and "denoise" in inputs:
        info["denoise"] = _resolve_scalar(prompt, inputs.get("denoise"))

    # Follow chained sigmas (e.g. SplitSigmas -> BasicScheduler)
    if "sigmas" in inputs and _is_link(inputs["sigmas"]):
        _extract_sigmas_info(prompt, inputs["sigmas"], info, depth + 1)


def parse_comfy_prompt(prompt: Dict[str, Any], dimensions: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """Extract a clean summary dict from a ComfyUI API-format `prompt` graph."""
    samplers: List[Dict[str, Any]] = []

    for nid, node in prompt.items():
        if not isinstance(node, dict):
            continue
        parsed = _extract_sampler_pass(prompt, str(nid), node)
        if parsed is not None:
            samplers.append(parsed)

    # Sort samplers stably by numeric node_id if possible
    samplers.sort(key=lambda s: int(s["node_id"]) if str(s["node_id"]).isdigit() else 999999)

    models, loras = _extract_models_and_loras(prompt)

    # Fallback resolution from EmptyLatentImage if not read from image header
    width, height = dimensions if dimensions else (None, None)
    if width is None or height is None:
        for node in prompt.values():
            if not isinstance(node, dict):
                continue
            ctype = str(node.get("class_type", ""))
            inputs = node.get("inputs", {})
            if "latent" in ctype.lower() and "width" in inputs and "height" in inputs:
                w = _resolve_scalar(prompt, inputs.get("width"))
                h = _resolve_scalar(prompt, inputs.get("height"))
                if isinstance(w, int) and isinstance(h, int):
                    width, height = w, h
                    break

    # Pick primary positive/negative prompt
    positive = next((s.get("positive") for s in samplers if s.get("positive")), None)
    negative = next((s.get("negative") for s in samplers if s.get("negative")), None)

    # Fallback: grab first CLIPTextEncode if sampler didn't trace one
    if not positive:
        for node in prompt.values():
            if not isinstance(node, dict):
                continue
            ctype = str(node.get("class_type", ""))
            inputs = node.get("inputs", {})
            if "cliptextencode" in ctype.lower():
                txt = _resolve_scalar(prompt, inputs.get("text"))
                if isinstance(txt, str) and txt.strip():
                    positive = txt.strip()
                    break

    return {
        "has_metadata": bool(samplers or models or positive),
        "width": width,
        "height": height,
        "models": models,
        "loras": loras,
        "samplers": samplers,
        "positive": positive,
        "negative": negative,
    }


def extract_file_metadata(filepath: str | Path) -> Dict[str, Any]:
    """Read an image file on disk and return its parsed ComfyUI metadata summary."""
    path = Path(filepath)
    if not path.is_file():
        return {"has_metadata": False, "error": "file_not_found"}

    ext = path.suffix.lower()
    text_chunks: Dict[str, str] = {}
    dimensions: Optional[Tuple[int, int]] = None

    if ext == ".png":
        text_chunks, dimensions = read_png_metadata(path)
    elif ext == ".webp":
        text_chunks, dimensions = read_webp_metadata(path)
    else:
        return {"has_metadata": False, "unsupported_format": ext}

    prompt_raw = text_chunks.get("prompt")
    if prompt_raw:
        try:
            prompt_json = json.loads(prompt_raw)
            if isinstance(prompt_json, dict):
                summary = parse_comfy_prompt(prompt_json, dimensions=dimensions)
                summary["filename"] = path.name
                return summary
        except json.JSONDecodeError:
            pass

    return {
        "has_metadata": False,
        "filename": path.name,
        "width": dimensions[0] if dimensions else None,
        "height": dimensions[1] if dimensions else None,
    }
