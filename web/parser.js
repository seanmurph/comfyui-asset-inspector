/**
 * Client-side parser for ComfyUI API-format `prompt` JSON.
 * Used as fallback for /history lookups and client-side PNG reads.
 */

function isLink(val) {
  return Array.isArray(val) && val.length === 2 && (typeof val[0] === "string" || typeof val[0] === "number") && typeof val[1] === "number";
}

function getNode(prompt, ref) {
  if (!isLink(ref)) return null;
  const nid = String(ref[0]);
  const node = prompt[nid];
  return node && typeof node === "object" ? [nid, node] : null;
}

function resolveScalar(prompt, val, depth = 0) {
  if (depth > 6 || val === undefined || val === null) return null;
  if (!isLink(val)) return val;
  const found = getNode(prompt, val);
  if (!found) return null;
  const inputs = found[1].inputs || {};
  for (const k of ["value", "int", "float", "number", "seed", "noise_seed", "steps", "cfg", "text", "string", "sampler_name", "scheduler"]) {
    if (k in inputs && !isLink(inputs[k])) return inputs[k];
  }
  for (const v of Object.values(inputs)) {
    if (isLink(v)) {
      const resolved = resolveScalar(prompt, v, depth + 1);
      if (resolved !== null) return resolved;
    }
  }
  return null;
}

function shortModelName(name) {
  let base = String(name).replace(/\\/g, "/").split("/").pop() || name;
  for (const ext of [".safetensors", ".ckpt", ".pt", ".pth", ".gguf", ".bin"]) {
    if (base.toLowerCase().endsWith(ext)) {
      base = base.slice(0, -ext.length);
      break;
    }
  }
  return base;
}

function tracePromptText(prompt, ref, visited = new Set()) {
  const found = getNode(prompt, ref);
  if (!found) return { text: null, guidance: null };
  const [nid, node] = found;
  if (visited.has(nid)) return { text: null, guidance: null };
  visited.add(nid);

  const ctype = String(node.class_type || "");
  const inputs = node.inputs || {};
  let guidance = null;

  if (ctype.includes("FluxGuidance") || "guidance" in inputs) {
    const g = resolveScalar(prompt, inputs.guidance);
    if (typeof g === "number") guidance = g;
  }
  if (ctype.includes("ConditioningZeroOut")) return { text: null, guidance };

  for (const key of ["text", "clip_l", "t5xxl", "text_g", "text_l", "prompt", "positive", "string"]) {
    if (key in inputs) {
      const v = inputs[key];
      if (typeof v === "string" && v.trim()) return { text: v.trim(), guidance };
      if (isLink(v)) {
        const resolved = resolveScalar(prompt, v);
        if (typeof resolved === "string" && resolved.trim()) return { text: resolved.trim(), guidance };
      }
    }
  }

  for (const key of ["conditioning", "conditioning_1", "conditioning_to", "positive", "negative"]) {
    if (key in inputs && isLink(inputs[key])) {
      const sub = tracePromptText(prompt, inputs[key], visited);
      if (guidance === null) guidance = sub.guidance;
      if (sub.text) return { text: sub.text, guidance };
    }
  }

  return { text: null, guidance };
}

function extractSigmasInfo(prompt, ref, info, depth = 0) {
  if (depth > 5) return;
  const found = getNode(prompt, ref);
  if (!found) return;
  const node = found[1];
  const ctype = String(node.class_type || "");
  const inputs = node.inputs || {};

  if (info.steps === null && "steps" in inputs) info.steps = resolveScalar(prompt, inputs.steps);
  if (info.scheduler === null) {
    if ("scheduler" in inputs) info.scheduler = resolveScalar(prompt, inputs.scheduler);
    else if (ctype.includes("Scheduler")) info.scheduler = ctype.replace("Scheduler", "");
  }
  if (info.denoise === null && "denoise" in inputs) info.denoise = resolveScalar(prompt, inputs.denoise);

  if ("sigmas" in inputs && isLink(inputs.sigmas)) {
    extractSigmasInfo(prompt, inputs.sigmas, info, depth + 1);
  }
}

export function parseComfyPrompt(prompt, dimensions = null) {
  if (!prompt || typeof prompt !== "object") {
    return { has_metadata: false };
  }

  const samplers = [];
  const models = [];
  const loras = [];
  const seenModels = new Set();
  const seenLoras = new Set();

  for (const [nid, node] of Object.entries(prompt)) {
    if (!node || typeof node !== "object") continue;
    const ctype = String(node.class_type || "");
    const lower = ctype.toLowerCase();
    const inputs = node.inputs || {};

    // Models
    for (const key of ["ckpt_name", "unet_name", "model_name", "diffusion_model", "checkpoint"]) {
      const val = inputs[key];
      if (typeof val === "string" && val.trim()) {
        const short = shortModelName(val.trim());
        if (!seenModels.has(short)) {
          seenModels.add(short);
          models.push(short);
        }
      }
    }

    // Standard LoRAs
    if (typeof inputs.lora_name === "string" && inputs.lora_name.trim() && inputs.lora_name.toLowerCase() !== "none") {
      const short = shortModelName(inputs.lora_name.trim());
      const strength = resolveScalar(prompt, inputs.strength_model ?? inputs.strength);
      const id = `${short}|${strength}`;
      if (!seenLoras.has(id)) {
        seenLoras.add(id);
        const entry = { name: short };
        if (typeof strength === "number") entry.strength = Math.round(strength * 100) / 100;
        loras.push(entry);
      }
    }

    // Power Lora Loader (rgthree)
    for (const [k, v] of Object.entries(inputs)) {
      if (/^lora_\d+$/.test(k) && v && typeof v === "object" && v.on !== false && typeof v.lora === "string" && v.lora.trim()) {
        const short = shortModelName(v.lora.trim());
        const strength = typeof v.strength === "number" ? Math.round(v.strength * 100) / 100 : undefined;
        const id = `${short}|${strength}`;
        if (!seenLoras.has(id)) {
          seenLoras.add(id);
          loras.push(strength !== undefined ? { name: short, strength } : { name: short });
        }
      }
    }

    // Direct samplers (KSampler, KSamplerAdvanced, ClownsharKSampler, SharkSampler, etc.)
    const isDirect =
      (lower.includes("ksampler") ||
        lower.includes("clownshark") ||
        lower.includes("sharksampler") ||
        lower.includes("clownsampler") ||
        (lower.includes("sampler") && ("steps" in inputs || "sampler_name" in inputs))) &&
      !lower.includes("select") &&
      !lower.includes("options") &&
      !lower.includes("custom");

    if (isDirect) {
      const pos = tracePromptText(prompt, inputs.positive);
      const neg = tracePromptText(prompt, inputs.negative);
      const info = {
        node_id: nid,
        node_type: ctype,
        steps: resolveScalar(prompt, inputs.steps),
        cfg: resolveScalar(prompt, inputs.cfg),
        sampler: resolveScalar(prompt, inputs.sampler_name),
        scheduler: resolveScalar(prompt, inputs.scheduler),
        denoise: resolveScalar(prompt, inputs.denoise),
        seed: resolveScalar(prompt, inputs.seed ?? inputs.noise_seed),
      };
      if (pos.guidance !== null) info.guidance = pos.guidance;
      const eta = resolveScalar(prompt, inputs.eta);
      if (eta !== null && eta !== 0.5) info.eta = eta;
      const sNoise = resolveScalar(prompt, inputs.s_noise);
      if (sNoise !== null && sNoise !== 1.0) info.s_noise = sNoise;
      const bongmath = resolveScalar(prompt, inputs.bongmath);
      if (typeof bongmath === "boolean") info.bongmath = bongmath;
      if (pos.text) info.positive = pos.text;
      if (neg.text) info.negative = neg.text;
      samplers.push(info);
    } else if (ctype === "SamplerCustom" || ctype === "SamplerCustomAdvanced" || lower.includes("samplercustom")) {
      const info = {
        node_id: nid,
        node_type: ctype,
        steps: null,
        cfg: resolveScalar(prompt, inputs.cfg),
        sampler: null,
        scheduler: null,
        denoise: null,
        seed: resolveScalar(prompt, inputs.noise_seed),
      };
      const noiseNode = getNode(prompt, inputs.noise);
      if (noiseNode) {
        const seed = resolveScalar(prompt, noiseNode[1].inputs?.noise_seed ?? noiseNode[1].inputs?.seed);
        if (seed !== null) info.seed = seed;
      }
      const samplerNode = getNode(prompt, inputs.sampler);
      if (samplerNode) {
        info.sampler = resolveScalar(prompt, samplerNode[1].inputs?.sampler_name) || samplerNode[1].class_type;
      }
      extractSigmasInfo(prompt, inputs.sigmas, info);
      const guiderNode = getNode(prompt, inputs.guider);
      if (guiderNode) {
        const gi = guiderNode[1].inputs || {};
        const gCfg = resolveScalar(prompt, gi.cfg);
        if (gCfg !== null) info.cfg = gCfg;
        const pos = tracePromptText(prompt, gi.positive ?? gi.conditioning);
        const neg = tracePromptText(prompt, gi.negative);
        if (pos.guidance !== null) info.guidance = pos.guidance;
        if (pos.text) info.positive = pos.text;
        if (neg.text) info.negative = neg.text;
      } else {
        const pos = tracePromptText(prompt, inputs.positive);
        const neg = tracePromptText(prompt, inputs.negative);
        if (pos.guidance !== null) info.guidance = pos.guidance;
        if (pos.text) info.positive = pos.text;
        if (neg.text) info.negative = neg.text;
      }
      samplers.push(info);
    }
  }

  samplers.sort((a, b) => (Number(a.node_id) || 999999) - (Number(b.node_id) || 999999));

  let width = dimensions ? dimensions[0] : null;
  let height = dimensions ? dimensions[1] : null;
  if (width === null || height === null) {
    for (const node of Object.values(prompt)) {
      if (node && typeof node === "object" && String(node.class_type || "").toLowerCase().includes("latent")) {
        const w = resolveScalar(prompt, node.inputs?.width);
        const h = resolveScalar(prompt, node.inputs?.height);
        if (typeof w === "number" && typeof h === "number") {
          width = w;
          height = h;
          break;
        }
      }
    }
  }

  const positive = samplers.find((s) => s.positive)?.positive || null;
  const negative = samplers.find((s) => s.negative)?.negative || null;

  return {
    has_metadata: Boolean(samplers.length || models.length || positive),
    width,
    height,
    models,
    loras,
    samplers,
    positive,
    negative,
  };
}
