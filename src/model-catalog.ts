import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  FALLBACK_MODELS,
  type AcpAvailableModel,
  type AcpConfigOption,
  type AcpSessionNewResult,
  type AgyModelSpec,
} from "./types.ts";

const CACHE_TTL_MS = 6 * 60 * 60 * 1000; // 6 hours
const KNOWN_EFFORTS = new Set(["none", "low", "medium", "high", "xhigh", "max"]);

interface CachedCatalog {
  updatedAt: number;
  models: AgyModelSpec[];
}

function getCacheFilePath(): string {
  const xdgCache = process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache");
  return path.join(xdgCache, "opencode", "opencode-agy-models.json");
}

function inferFamily(modelId: string): string {
  if (modelId.startsWith("claude")) return "claude";
  if (modelId.startsWith("gemini")) return "gemini";
  return "antigravity";
}

function stripEffortSuffix(modelId: string): { baseId: string; effort?: string } {
  const idx = modelId.lastIndexOf("-");
  if (idx <= 0) return { baseId: modelId };
  const suffix = modelId.slice(idx + 1);
  if (KNOWN_EFFORTS.has(suffix)) {
    return { baseId: modelId.slice(0, idx), effort: suffix };
  }
  return { baseId: modelId };
}

function stripNameEffort(name: string): string {
  return name.replace(/\s*\((Low|Medium|High|XHigh|Extra|Max|None)\)\s*$/i, "").trim();
}

export function parseAcpModelCatalog(result: AcpSessionNewResult): AgyModelSpec[] {
  const availableModels: AcpAvailableModel[] = result.models?.availableModels ?? [];
  const configOptions: AcpConfigOption[] = result.configOptions ?? [];
  const modelOption = configOptions.find((c) => c.id === "model" || c.category === "model");

  if (availableModels.length === 0 && (!modelOption?.options || modelOption.options.length === 0)) {
    return FALLBACK_MODELS;
  }

  const displayNames = new Map<string, string>();
  for (const opt of modelOption?.options ?? []) {
    displayNames.set(opt.value, opt.name);
  }

  const grouped = new Map<string, AgyModelSpec>();

  for (const m of availableModels) {
    const { baseId, effort } = stripEffortSuffix(m.modelId);
    let spec = grouped.get(baseId);
    if (!spec) {
      spec = {
        id: baseId,
        name: displayNames.get(baseId) || stripNameEffort(m.name) || baseId,
        family: inferFamily(baseId),
        variants: [],
        variantModelIds: {},
        defaultAcpModelId: m.modelId,
        contextWindow: 1_048_576,
        maxOutput: 65_536,
      };
      grouped.set(baseId, spec);
    }

    if (effort) {
      if (!spec.variantModelIds[effort]) {
        spec.variants.push({ id: effort });
        spec.variantModelIds[effort] = m.modelId;
      }
      if (effort === "high") {
        spec.defaultAcpModelId = m.modelId;
      }
    } else {
      spec.defaultAcpModelId = m.modelId;
    }
  }

  // Order variants cleanly: low, medium, high, xhigh, max
  const effortRank: Record<string, number> = {
    none: 0,
    low: 1,
    medium: 2,
    high: 3,
    xhigh: 4,
    max: 5,
  };
  for (const spec of grouped.values()) {
    spec.variants.sort((a, b) => (effortRank[a.id] ?? 99) - (effortRank[b.id] ?? 99));
  }

  return grouped.size > 0 ? [...grouped.values()] : FALLBACK_MODELS;
}

export class ModelCatalog {
  private models: AgyModelSpec[] = FALLBACK_MODELS;
  private updatedAt = 0;
  private readonly persist: boolean;
  private readonly cachePath: string;

  constructor(options?: { persist?: boolean; cacheFilePath?: string }) {
    this.persist = options?.persist ?? true;
    this.cachePath = options?.cacheFilePath || getCacheFilePath();
  }

  getModels(): AgyModelSpec[] {
    return this.models;
  }

  loadFromDisk(): { stale: boolean } {
    if (!this.persist) return { stale: true };
    try {
      const raw = fs.readFileSync(this.cachePath, "utf8");
      const parsed = JSON.parse(raw) as CachedCatalog;
      if (Array.isArray(parsed.models) && parsed.models.length > 0) {
        this.models = parsed.models;
        this.updatedAt = typeof parsed.updatedAt === "number" ? parsed.updatedAt : 0;
        return { stale: Date.now() - this.updatedAt > CACHE_TTL_MS };
      }
    } catch {
      // Cache missing or unreadable
    }
    return { stale: true };
  }

  updateFromSessionNew(result: AcpSessionNewResult): boolean {
    const next = parseAcpModelCatalog(result);
    const changed = JSON.stringify(next) !== JSON.stringify(this.models);
    this.models = next;
    this.updatedAt = Date.now();
    if (this.persist) {
      this.saveToDisk();
    }
    return changed;
  }

  /**
   * Resolves an OpenCode modelId + optional thinking variant into the exact ACP modelId.
   * Accepts both base IDs ("gemini-4-neon" + variant "xhigh" -> "gemini-4-neon-xhigh")
   * and direct full ACP IDs ("gemini-helium-low" -> "gemini-helium-low").
   */
  resolveAcpModelId(modelId: string, variant?: string): string {
    const cleanVariant = variant?.trim() || undefined;
    const spec = this.models.find((m) => m.id === modelId);
    if (spec) {
      if (cleanVariant && spec.variantModelIds[cleanVariant]) {
        return spec.variantModelIds[cleanVariant];
      }
      return spec.defaultAcpModelId;
    }

    // Check if caller passed a full ACP modelId directly (e.g. "gemini-helium-low")
    for (const m of this.models) {
      if (m.defaultAcpModelId === modelId || Object.values(m.variantModelIds).includes(modelId)) {
        if (cleanVariant && m.variantModelIds[cleanVariant]) {
          return m.variantModelIds[cleanVariant];
        }
        return modelId;
      }
    }

    // Fallback: if variant specified and not already suffixed, append it
    if (cleanVariant && !modelId.endsWith(`-${cleanVariant}`)) {
      return `${modelId}-${cleanVariant}`;
    }
    return modelId;
  }

  /**
   * Picks the fastest lightweight ACP model available for short auxiliary title requests
   * (prefers `gemini-helium` at `low` thinking effort, otherwise the requested model at `low`).
   */
  resolveTitleAcpModelId(fallbackModelId: string): string {
    const fast = this.models.find((m) => m.id === "gemini-helium");
    if (fast) {
      return fast.variantModelIds["low"] ?? fast.defaultAcpModelId;
    }
    return this.resolveAcpModelId(fallbackModelId, "low");
  }

  private saveToDisk(): void {
    try {
      const filePath = this.cachePath;
      fs.mkdirSync(path.dirname(filePath), { recursive: true });
      const payload: CachedCatalog = {
        updatedAt: this.updatedAt,
        models: this.models,
      };
      fs.writeFileSync(filePath, JSON.stringify(payload, null, 2), "utf8");
    } catch {
      // Non-fatal
    }
  }
}
