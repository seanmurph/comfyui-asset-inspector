import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { parseComfyPrompt } from "./parser.js";
import { readPngChunksFromBuffer } from "./png_reader.js";

const EXTENSION_NAME = "Comfy.AssetInspector";
const SETTING_ENABLED = "AssetInspector.Enabled";
const SETTING_DELAY = "AssetInspector.HoverDelay";
const SETTING_SHOW_PROMPT = "AssetInspector.ShowPrompt";

const MAX_CACHE_ENTRIES = 200;

function loadStylesheet() {
  const id = "comfyui-asset-inspector-css";
  if (document.getElementById(id)) return;
  const link = document.createElement("link");
  link.id = id;
  link.rel = "stylesheet";
  link.href = new URL("./inspector.css", import.meta.url).href;
  document.head.appendChild(link);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function parseAssetUrl(rawUrl) {
  if (!rawUrl) return null;
  try {
    const url = new URL(rawUrl, window.location.origin);
    if (!url.pathname.endsWith("/view")) return null;
    const filename = url.searchParams.get("filename");
    if (!filename) return null;
    const subfolder = url.searchParams.get("subfolder") || "";
    const type = url.searchParams.get("type") || "output";
    return { filename, subfolder, type };
  } catch {
    return null;
  }
}

function assetCacheKey(asset) {
  return `${asset.type}/${asset.subfolder}/${asset.filename}`;
}

/**
 * Find the asset media element associated with a hovered DOM target inside a sidebar/panel.
 * Ignores elements inside the main LiteGraph canvas.
 */
function findHoveredAsset(target) {
  if (!(target instanceof Element)) return null;
  if (target.closest("#graph-canvas, .litegraph, .cai-popover")) return null;

  // 1. Direct hit on <img> or <video> pointing to /view?
  if (target.matches('img[src*="/view?"], video[src*="/view?"]')) {
    const asset = parseAssetUrl(target.getAttribute("src"));
    if (asset) return { asset, anchor: target };
  }

  // 2. Walk up a few ancestors to find a card/tile wrapping a single /view? media item.
  // This handles ComfyUI's hover overlays and action button bars rendered on top of thumbnails.
  let el = target;
  for (let depth = 0; depth < 6 && el && el !== document.body; depth++) {
    const media = el.querySelectorAll('img[src*="/view?"], video[src*="/view?"]');
    if (media.length === 1) {
      const rect = el.getBoundingClientRect();
      // Guard against huge containers that happen to have only 1 image in the whole list
      if (rect.width > 0 && rect.width <= 520 && rect.height > 0 && rect.height <= 520) {
        const asset = parseAssetUrl(media[0].getAttribute("src"));
        if (asset) return { asset, anchor: el };
      }
      break;
    }
    if (media.length > 1) break;
    el = el.parentElement;
  }

  return null;
}

class AssetInspector {
  constructor() {
    this.cache = new Map();
    this.inflight = new Map();
    this.serverRouteAvailable = true;
    this.popover = null;
    this.hoverTimer = null;
    this.activeKey = null;
    this.activeAnchor = null;
  }

  getSetting(id, fallback) {
    try {
      const val = app.extensionManager?.setting?.get(id) ?? app.ui?.settings?.getSettingValue(id);
      return val !== undefined && val !== null ? val : fallback;
    } catch {
      return fallback;
    }
  }

  ensurePopover() {
    if (!this.popover) {
      const el = document.createElement("div");
      el.className = "cai-popover";
      el.setAttribute("role", "tooltip");
      document.body.appendChild(el);
      this.popover = el;
    }
    return this.popover;
  }

  cacheSet(key, value) {
    if (this.cache.has(key)) this.cache.delete(key);
    this.cache.set(key, value);
    if (this.cache.size > MAX_CACHE_ENTRIES) {
      const oldest = this.cache.keys().next().value;
      this.cache.delete(oldest);
    }
  }

  async fetchMetadata(asset) {
    const key = assetCacheKey(asset);
    if (this.cache.has(key)) return this.cache.get(key);
    if (this.inflight.has(key)) return this.inflight.get(key);

    const promise = this._resolveMetadata(asset)
      .then((data) => {
        this.cacheSet(key, data);
        return data;
      })
      .finally(() => {
        this.inflight.delete(key);
      });

    this.inflight.set(key, promise);
    return promise;
  }

  async _resolveMetadata(asset) {
    const params = new URLSearchParams({
      filename: asset.filename,
      subfolder: asset.subfolder,
      type: asset.type,
    });

    // Tier 1: Fast server-side header/chunk route (1-2 KB JSON over WAN, <1ms on GPU host)
    if (this.serverRouteAvailable) {
      try {
        const res = await api.fetchApi(`/asset-inspector/metadata?${params.toString()}`);
        if (res.ok) {
          return await res.json();
        }
        if (res.status === 404 && !res.headers.get("content-type")?.includes("application/json")) {
          // Route not mounted on server; fall back to client-side strategies
          this.serverRouteAvailable = false;
        }
      } catch {
        // Network error — fall through to client-side fallback
      }
    }

    // Tier 2: Check /history for recent generations
    try {
      const histRes = await api.fetchApi("/history?max_items=64");
      if (histRes.ok) {
        const history = await histRes.json();
        for (const item of Object.values(history)) {
          const outputs = item?.outputs || {};
          for (const out of Object.values(outputs)) {
            const imgs = [...(out.images || []), ...(out.gifs || [])];
            const match = imgs.find(
              (img) =>
                img.filename === asset.filename &&
                (img.subfolder || "") === asset.subfolder &&
                (img.type || "output") === asset.type
            );
            if (match && item?.prompt?.[2]) {
              const summary = parseComfyPrompt(item.prompt[2]);
              summary.filename = asset.filename;
              return summary;
            }
          }
        }
      }
    } catch {
      // Ignore and try PNG fetch
    }

    // Tier 3: Client-side PNG chunk read fallback
    if (asset.filename.toLowerCase().endsWith(".png")) {
      try {
        const imgRes = await api.fetchApi(`/view?${params.toString()}`);
        if (imgRes.ok) {
          const buf = await imgRes.arrayBuffer();
          const { chunks, dimensions } = readPngChunksFromBuffer(buf);
          if (chunks.prompt) {
            const promptJson = JSON.parse(chunks.prompt);
            const summary = parseComfyPrompt(promptJson, dimensions);
            summary.filename = asset.filename;
            return summary;
          }
          return {
            has_metadata: false,
            filename: asset.filename,
            width: dimensions ? dimensions[0] : null,
            height: dimensions ? dimensions[1] : null,
          };
        }
      } catch {
        // Ignore
      }
    }

    return { has_metadata: false, filename: asset.filename };
  }

  positionPopover(anchor) {
    const pop = this.ensurePopover();
    const rect = anchor.getBoundingClientRect();
    const gap = 10;
    const margin = 10;

    // Measure after content is set
    const popRect = pop.getBoundingClientRect();
    const popW = popRect.width || 310;
    const popH = popRect.height || 180;

    let left = rect.right + gap;
    if (left + popW > window.innerWidth - margin) {
      left = rect.left - popW - gap;
    }
    if (left < margin) {
      left = Math.max(margin, window.innerWidth - popW - margin);
    }

    let top = rect.top;
    if (top + popH > window.innerHeight - margin) {
      top = Math.max(margin, window.innerHeight - popH - margin);
    }
    if (top < margin) top = margin;

    pop.style.left = `${Math.round(left)}px`;
    pop.style.top = `${Math.round(top)}px`;
  }

  renderLoading(asset) {
    const pop = this.ensurePopover();
    pop.innerHTML = `
      <div class="cai-header">
        <span class="cai-filename">${escapeHtml(asset.filename)}</span>
      </div>
      <div class="cai-status">Inspecting workflow…</div>
    `;
  }

  renderSummary(asset, data) {
    const pop = this.ensurePopover();
    const dims = data.width && data.height ? `${data.width}×${data.height}` : "";
    const parts = [];

    parts.push(`
      <div class="cai-header">
        <span class="cai-filename" title="${escapeHtml(asset.filename)}">${escapeHtml(asset.filename)}</span>
        ${dims ? `<span class="cai-dims">${escapeHtml(dims)}</span>` : ""}
      </div>
    `);

    if (!data.has_metadata) {
      parts.push(`<div class="cai-status">No embedded ComfyUI workflow metadata</div>`);
      pop.innerHTML = parts.join("");
      return;
    }

    // Models
    if (data.models?.length) {
      const badges = data.models
        .map((m) => `<span class="cai-badge">${escapeHtml(m)}</span>`)
        .join("");
      parts.push(`
        <div class="cai-section">
          <div class="cai-label">Model</div>
          <div class="cai-model-list">${badges}</div>
        </div>
      `);
    }

    // LoRAs
    if (data.loras?.length) {
      const badges = data.loras
        .map((l) => {
          const strength = l.strength !== undefined && l.strength !== null ? `<span class="cai-badge-strength">${escapeHtml(l.strength)}</span>` : "";
          return `<span class="cai-badge cai-badge-lora">${escapeHtml(l.name)}${strength}</span>`;
        })
        .join("");
      parts.push(`
        <div class="cai-section">
          <div class="cai-label">LoRAs</div>
          <div class="cai-model-list">${badges}</div>
        </div>
      `);
    }

    // Samplers
    if (data.samplers?.length) {
      const multi = data.samplers.length > 1;
      const passesHtml = data.samplers
        .map((s, idx) => {
          const rows = [];
          const add = (k, v) => {
            if (v !== undefined && v !== null && v !== "") {
              rows.push(`<div class="cai-kv"><span class="cai-k">${k}</span><span class="cai-v">${escapeHtml(v)}</span></div>`);
            }
          };

          add("Steps", s.steps);
          add("CFG", s.cfg);
          add("Sampler", s.sampler);
          add("Scheduler", s.scheduler);
          add("Seed", s.seed);
          if (s.denoise !== undefined && s.denoise !== null) add("Denoise", s.denoise);
          if (s.guidance !== undefined && s.guidance !== null) add("Guidance", s.guidance);
          if (s.eta !== undefined && s.eta !== null) add("Eta", s.eta);
          if (s.s_noise !== undefined && s.s_noise !== null) add("s_noise", s.s_noise);
          if (s.bongmath !== undefined && s.bongmath !== null) add("Bongmath", s.bongmath ? "on" : "off");

          const title = multi ? `Pass ${idx + 1} · ${s.node_type}` : s.node_type;
          return `
            <div class="cai-pass">
              <div class="cai-pass-title"><span>${escapeHtml(title)}</span></div>
              <div class="cai-grid">${rows.join("")}</div>
            </div>
          `;
        })
        .join("");
      parts.push(`<div class="cai-section">${passesHtml}</div>`);
    }

    // Positive prompt snippet
    const showPrompt = this.getSetting(SETTING_SHOW_PROMPT, true);
    if (showPrompt && data.positive) {
      parts.push(`
        <div class="cai-section">
          <div class="cai-label">Prompt</div>
          <div class="cai-prompt">${escapeHtml(data.positive)}</div>
        </div>
      `);
    }

    pop.innerHTML = parts.join("");
  }

  hide() {
    clearTimeout(this.hoverTimer);
    this.hoverTimer = null;
    this.activeKey = null;
    this.activeAnchor = null;
    if (this.popover) {
      this.popover.classList.remove("cai-visible");
    }
  }

  handlePointerOver(event) {
    if (!this.getSetting(SETTING_ENABLED, true)) return;

    const hit = findHoveredAsset(event.target);
    if (!hit) return;

    const key = assetCacheKey(hit.asset);
    if (this.activeKey === key && this.activeAnchor === hit.anchor) return;

    clearTimeout(this.hoverTimer);
    this.activeKey = key;
    this.activeAnchor = hit.anchor;

    const delay = Number(this.getSetting(SETTING_DELAY, 160));
    const show = async () => {
      if (this.activeKey !== key || !document.contains(hit.anchor)) return;

      const pop = this.ensurePopover();
      if (this.cache.has(key)) {
        this.renderSummary(hit.asset, this.cache.get(key));
        this.positionPopover(hit.anchor);
        pop.classList.add("cai-visible");
        return;
      }

      this.renderLoading(hit.asset);
      this.positionPopover(hit.anchor);
      pop.classList.add("cai-visible");

      const data = await this.fetchMetadata(hit.asset);
      if (this.activeKey !== key || !document.contains(hit.anchor)) return;

      this.renderSummary(hit.asset, data);
      this.positionPopover(hit.anchor);
    };

    if (delay <= 0) {
      show();
    } else {
      this.hoverTimer = setTimeout(show, delay);
    }
  }

  handlePointerOut(event) {
    if (!this.activeAnchor) return;
    const related = event.relatedTarget;
    if (related instanceof Node && this.activeAnchor.contains(related)) return;
    this.hide();
  }

  attach() {
    loadStylesheet();
    document.addEventListener("pointerover", (e) => this.handlePointerOver(e), true);
    document.addEventListener("pointerout", (e) => this.handlePointerOut(e), true);
    document.addEventListener("pointerdown", () => this.hide(), true);
    document.addEventListener("scroll", () => this.hide(), true);
    window.addEventListener("blur", () => this.hide());
  }
}

app.registerExtension({
  name: EXTENSION_NAME,
  settings: [
    {
      id: SETTING_ENABLED,
      name: "Enable Asset Hover Inspector",
      type: "boolean",
      defaultValue: true,
      category: ["Asset Inspector", "General", "Enabled"],
    },
    {
      id: SETTING_DELAY,
      name: "Hover delay (ms)",
      type: "slider",
      defaultValue: 160,
      attrs: { min: 0, max: 600, step: 20 },
      category: ["Asset Inspector", "General", "Hover Delay"],
    },
    {
      id: SETTING_SHOW_PROMPT,
      name: "Show positive prompt snippet",
      type: "boolean",
      defaultValue: true,
      category: ["Asset Inspector", "Display", "Show Prompt"],
    },
  ],
  async setup() {
    const inspector = new AssetInspector();
    inspector.attach();
  },
});
