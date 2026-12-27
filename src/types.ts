export const PROVIDER_ID = "agy" as const;
export const MCP_SERVER_NAME = "opencode" as const;
export const MCP_TOOL_PREFIX = `mcp_${MCP_SERVER_NAME}_` as const;
export const BRIDGE_AGENT_NAME = "opencode-bridge" as const;
export const IMAGE_BRIDGE_AGENT_NAME = "opencode-image-bridge" as const;
export const IMAGE_MODEL_ID = "nano-banana" as const;

export interface AgyVariantSpec {
  id: string;
  name?: string;
}

export interface AgyModelSpec {
  id: string;
  name: string;
  family: string;
  variants: AgyVariantSpec[];
  /** Maps variant id (e.g. "high") -> full ACP modelId (e.g. "gemini-4-neon-high") */
  variantModelIds: Record<string, string>;
  defaultAcpModelId: string;
  contextWindow: number;
  maxOutput: number;
}

export interface AgyProviderOptions {
  /** Override path to the `agy` executable (defaults to OPENCODE_AGY_PATH or `agy` on PATH). */
  agyPath?: string;
  /** Default workspace directory used when a session has no explicit cwd. */
  cwd?: string;
  /** Pass `--process-per-session` to `agy acp` for isolated worker processes per session. */
  processPerSession?: boolean;
  /** Idle timeout in ms before an unused ACP session is closed (default: 20 minutes). */
  sessionIdleTimeoutMs?: number;
  /** Idle timeout in ms before `agy acp` exits when zero sessions are active (default: 10 minutes, 0 disables). */
  processIdleTimeoutMs?: number;
  /** Maximum concurrent live ACP sessions kept warm (default: 12). */
  maxSessions?: number;
  /** Interval in ms for SSE progress heartbeats during suspended MCP tool calls (default: 15_000). */
  progressHeartbeatMs?: number;
  /** Optional override for bridge agent name (default: "opencode-bridge"). */
  agentName?: string;
  /** Optional custom directory where the bridge agent markdown file is stored (default: ~/.gemini/config/agents). */
  agentsDir?: string;
  /** Enable Nano Banana image generation model (`agy/nano-banana`) and `agy_generate_image` tool (default: true). */
  enableImageGeneration?: boolean;
  /** ACP model used to drive `generate_image` calls for Nano Banana (default: "gemini-helium-low"). */
  imageOrchestratorModel?: string;
}

export interface AcpUsage {
  inputTokens?: number;
  outputTokens?: number;
  cachedReadTokens?: number;
  cachedWriteTokens?: number;
  thoughtTokens?: number;
  totalTokens?: number;
}

export interface AcpAvailableModel {
  modelId: string;
  name: string;
}

export interface AcpConfigOptionValue {
  value: string;
  name: string;
  description?: string;
}

export interface AcpConfigOption {
  id: string;
  name: string;
  category?: string;
  type: string;
  currentValue?: string;
  options?: AcpConfigOptionValue[];
}

export interface AcpSessionNewResult {
  sessionId: string;
  models?: {
    availableModels?: AcpAvailableModel[];
    currentModelId?: string;
  };
  modes?: {
    currentModeId?: string;
    availableModes?: Array<{ id: string; name: string; description?: string }>;
  };
  configOptions?: AcpConfigOption[];
  _meta?: Record<string, unknown>;
}

export interface AcpPromptResult {
  stopReason: string;
  usage?: AcpUsage;
}

export const FALLBACK_MODELS: AgyModelSpec[] = [
  {
    id: "gemini-4-neon",
    name: "Gemini Neon",
    family: "gemini",
    variants: [{ id: "low" }, { id: "medium" }, { id: "high" }, { id: "xhigh" }],
    variantModelIds: {
      low: "gemini-4-neon-low",
      medium: "gemini-4-neon-medium",
      high: "gemini-4-neon-high",
      xhigh: "gemini-4-neon-xhigh",
    },
    defaultAcpModelId: "gemini-4-neon-high",
    contextWindow: 1_048_576,
    maxOutput: 65_536,
  },
  {
    id: "gemini-helium",
    name: "Gemini Helium",
    family: "gemini",
    variants: [{ id: "low" }, { id: "medium" }, { id: "high" }, { id: "xhigh" }],
    variantModelIds: {
      low: "gemini-helium-low",
      medium: "gemini-helium-medium",
      high: "gemini-helium-high",
      xhigh: "gemini-helium-xhigh",
    },
    defaultAcpModelId: "gemini-helium-high",
    contextWindow: 1_048_576,
    maxOutput: 65_536,
  },
  {
    id: "gemini-4-carbon",
    name: "Gemini Carbon",
    family: "gemini",
    variants: [{ id: "low" }, { id: "medium" }, { id: "high" }],
    variantModelIds: {
      low: "gemini-4-carbon-low",
      medium: "gemini-4-carbon-medium",
      high: "gemini-4-carbon-high",
    },
    defaultAcpModelId: "gemini-4-carbon-high",
    contextWindow: 1_048_576,
    maxOutput: 65_536,
  },
  {
    id: "gemini-4-hydrogen",
    name: "Gemini Hydrogen",
    family: "gemini",
    variants: [{ id: "low" }, { id: "medium" }, { id: "high" }, { id: "xhigh" }],
    variantModelIds: {
      low: "gemini-4-hydrogen-low",
      medium: "gemini-4-hydrogen-medium",
      high: "gemini-4-hydrogen-high",
      xhigh: "gemini-4-hydrogen-xhigh",
    },
    defaultAcpModelId: "gemini-4-hydrogen-high",
    contextWindow: 1_048_576,
    maxOutput: 65_536,
  },
  {
    id: "claude-opus-5-5",
    name: "Claude Opus 5.5",
    family: "claude",
    variants: [{ id: "low" }, { id: "medium" }, { id: "high" }],
    variantModelIds: {
      low: "claude-opus-5-5-low",
      medium: "claude-opus-5-5-medium",
      high: "claude-opus-5-5-high",
    },
    defaultAcpModelId: "claude-opus-5-5-high",
    contextWindow: 1_048_576,
    maxOutput: 65_536,
  },
  {
    id: "claude-sonnet-5-5",
    name: "Claude Sonnet 5.5",
    family: "claude",
    variants: [{ id: "low" }, { id: "medium" }, { id: "high" }],
    variantModelIds: {
      low: "claude-sonnet-5-5-low",
      medium: "claude-sonnet-5-5-medium",
      high: "claude-sonnet-5-5-high",
    },
    defaultAcpModelId: "claude-sonnet-5-5-high",
    contextWindow: 1_048_576,
    maxOutput: 65_536,
  },
];
