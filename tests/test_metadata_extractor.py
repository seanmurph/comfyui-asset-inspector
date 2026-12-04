"""Unit tests for ComfyUI Asset Inspector metadata extraction and workflow parsing."""

import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from metadata_extractor import extract_file_metadata, parse_comfy_prompt


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _write_test_png(path: Path, width: int, height: int, text_chunks: dict[str, str]) -> None:
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    parts = [sig, _make_png_chunk(b"IHDR", ihdr)]
    for k, v in text_chunks.items():
        parts.append(_make_png_chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("utf-8")))
    parts.append(_make_png_chunk(b"IDAT", zlib.compress(b"\x00" * 16)))
    parts.append(_make_png_chunk(b"IEND", b""))
    path.write_bytes(b"".join(parts))


class TestMetadataExtractor(unittest.TestCase):
    def test_standard_ksampler_png(self):
        prompt = {
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl/juggernautXL_v9.safetensors"}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "cinematic mountain sunrise", "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, lowres", "clip": ["4", 1]}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": 123456789,
                    "steps": 28,
                    "cfg": 5.5,
                    "sampler_name": "dpmpp_2m_sde",
                    "scheduler": "karras",
                    "denoise": 1.0,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                },
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "ComfyUI_00001_.png"
            _write_test_png(png_path, 1024, 1536, {"prompt": json.dumps(prompt)})
            result = extract_file_metadata(png_path)

        self.assertTrue(result["has_metadata"])
        self.assertEqual(result["width"], 1024)
        self.assertEqual(result["height"], 1536)
        self.assertEqual(result["models"], ["juggernautXL_v9"])
        self.assertEqual(len(result["samplers"]), 1)
        s = result["samplers"][0]
        self.assertEqual(s["node_type"], "KSampler")
        self.assertEqual(s["steps"], 28)
        self.assertEqual(s["cfg"], 5.5)
        self.assertEqual(s["sampler"], "dpmpp_2m_sde")
        self.assertEqual(s["scheduler"], "karras")
        self.assertEqual(s["seed"], 123456789)
        self.assertEqual(result["positive"], "cinematic mountain sunrise")

    def test_clownshark_sampler_and_power_lora(self):
        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux/flux1-dev-fp8.safetensors"}},
            "2": {
                "class_type": "Power Lora Loader (rgthree)",
                "inputs": {
                    "lora_1": {"on": True, "lora": "styles/analog_film.safetensors", "strength": 0.75},
                    "lora_2": {"on": False, "lora": "disabled_lora.safetensors", "strength": 1.0},
                },
            },
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "portrait in neon rain"}},
            "10": {
                "class_type": "ClownsharKSampler",
                "inputs": {
                    "steps": 20,
                    "cfg": 1.5,
                    "sampler_name": "res_2m",
                    "scheduler": "beta57",
                    "denoise": 1.0,
                    "seed": 998877,
                    "eta": 0.25,
                    "bongmath": True,
                    "positive": ["5", 0],
                },
            },
        }

        result = parse_comfy_prompt(prompt, dimensions=(832, 1216))
        self.assertTrue(result["has_metadata"])
        self.assertEqual(result["models"], ["flux1-dev-fp8"])
        self.assertEqual(result["loras"], [{"name": "analog_film", "strength": 0.75}])
        s = result["samplers"][0]
        self.assertEqual(s["node_type"], "ClownsharKSampler")
        self.assertEqual(s["sampler"], "res_2m")
        self.assertEqual(s["scheduler"], "beta57")
        self.assertEqual(s["steps"], 20)
        self.assertEqual(s["cfg"], 1.5)
        self.assertEqual(s["eta"], 0.25)
        self.assertTrue(s["bongmath"])
        self.assertEqual(result["positive"], "portrait in neon rain")

    def test_modular_sampler_custom_advanced(self):
        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.1.gguf"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "cyberpunk alley at night"}},
            "3": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5, "conditioning": ["2", 0]}},
            "4": {"class_type": "RandomNoise", "inputs": {"noise_seed": 424242}},
            "5": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
            "6": {"class_type": "BasicScheduler", "inputs": {"scheduler": "simple", "steps": 24, "denoise": 1.0}},
            "7": {"class_type": "CFGGuider", "inputs": {"cfg": 1.0, "positive": ["3", 0]}},
            "8": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {
                    "noise": ["4", 0],
                    "guider": ["7", 0],
                    "sampler": ["5", 0],
                    "sigmas": ["6", 0],
                },
            },
        }

        result = parse_comfy_prompt(prompt)
        self.assertTrue(result["has_metadata"])
        s = result["samplers"][0]
        self.assertEqual(s["node_type"], "SamplerCustomAdvanced")
        self.assertEqual(s["seed"], 424242)
        self.assertEqual(s["sampler"], "euler")
        self.assertEqual(s["scheduler"], "simple")
        self.assertEqual(s["steps"], 24)
        self.assertEqual(s["cfg"], 1.0)
        self.assertEqual(s["guidance"], 3.5)
        self.assertEqual(result["positive"], "cyberpunk alley at night")

    def test_png_without_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = Path(tmp) / "plain.png"
            _write_test_png(png_path, 512, 512, {})
            result = extract_file_metadata(png_path)
        self.assertFalse(result["has_metadata"])
        self.assertEqual(result["width"], 512)
        self.assertEqual(result["height"], 512)


if __name__ == "__main__":
    unittest.main()
