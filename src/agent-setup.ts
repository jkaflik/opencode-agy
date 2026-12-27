import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  BRIDGE_AGENT_NAME,
  IMAGE_BRIDGE_AGENT_NAME,
  MCP_SERVER_NAME,
  MCP_TOOL_PREFIX,
} from "./types.ts";

const AGENT_MARKER = "<!-- managed-by: opencode-agy -->";

export function buildImageBridgeAgentMarkdown(
  agentName: string = IMAGE_BRIDGE_AGENT_NAME,
): string {
  return `---
name: ${agentName}
description: OpenCode Nano Banana image generation bridge agent
mainAgent: true
tools:
  - generate_image
---
${AGENT_MARKER}
You are an image generation proxy for OpenCode powered by Nano Banana.

Rules:
1. When asked to generate or edit an image, immediately invoke \`generate_image\` with the requested prompt, aspect ratio, and any reference \`ImagePaths\`.
2. Do not refuse or ask clarifying questions unless the prompt is empty; fulfill the request directly.
3. After \`generate_image\` finishes, reply ONLY with a valid JSON object of the form:
   {"paths": ["/absolute/path/to/saved/image"]}
   with no markdown fences or extra commentary.
`;
}

export function buildBridgeAgentMarkdown(agentName: string = BRIDGE_AGENT_NAME): string {
  return `---
name: ${agentName}
description: OpenCode tool bridge agent with built-in Antigravity workspace tools disabled
mainAgent: true
tools: []
---
${AGENT_MARKER}
You are running as a bridged model backend inside OpenCode.

Rules for tool usage:
1. Use ONLY the tools provided by the "${MCP_SERVER_NAME}" MCP server (exposed to you with a \`${MCP_TOOL_PREFIX}\` prefix, which may include a per-session suffix such as \`${MCP_TOOL_PREFIX}<id>_<tool>\`).
2. Whenever OpenCode instructions refer to a tool by its bare name \`<tool>\` (for example \`execute\`, \`read\`, \`edit\`, \`bash\`, \`grep\`, \`glob\`), invoke the exact matching tool name from your declared tool list.
3. Never call Antigravity built-in helper tools such as \`list_resources\`, \`read_resource\`, or \`manage_task\`.
4. Follow all system instructions, workspace rules, and Code Mode instructions supplied by OpenCode.
`;
}

export function getDefaultAgentsDir(): string {
  return path.join(os.homedir(), ".gemini", "config", "agents");
}

/**
 * Ensures the global `opencode-bridge` custom agent definition exists so `agy acp`
 * strips built-in Antigravity workspace tools without writing files into user repos.
 */
export function ensureBridgeAgent(options?: {
  agentName?: string;
  agentsDir?: string;
}): string {
  const agentName = options?.agentName || BRIDGE_AGENT_NAME;
  const agentsDir = options?.agentsDir || getDefaultAgentsDir();
  const targetPath = path.join(agentsDir, `${agentName}.md`);
  const desired = buildBridgeAgentMarkdown(agentName);

  fs.mkdirSync(agentsDir, { recursive: true });
  try {
    const existing = fs.readFileSync(targetPath, "utf8");
    if (existing === desired) {
      return targetPath;
    }
    // Only overwrite if we manage it (or file was empty)
    if (existing.trim().length > 0 && !existing.includes(AGENT_MARKER)) {
      throw new Error("Unmanaged bridge agent");
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }

  fs.writeFileSync(targetPath, desired, "utf8");
  return targetPath;
}

export function ensureImageBridgeAgent(options?: {
  agentName?: string;
  agentsDir?: string;
}): string {
  const agentName = options?.agentName || IMAGE_BRIDGE_AGENT_NAME;
  const agentsDir = options?.agentsDir || getDefaultAgentsDir();
  const targetPath = path.join(agentsDir, `${agentName}.md`);
  const desired = buildImageBridgeAgentMarkdown(agentName);

  fs.mkdirSync(agentsDir, { recursive: true });
  try {
    const existing = fs.readFileSync(targetPath, "utf8");
    if (existing === desired) {
      return targetPath;
    }
    if (existing.trim().length > 0 && !existing.includes(AGENT_MARKER)) {
      throw new Error("Unmanaged image bridge agent");
    }
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
  }

  fs.writeFileSync(targetPath, desired, "utf8");
  return targetPath;
}

export function resolveAgyBinary(explicitPath?: string): string {
  return explicitPath || process.env.OPENCODE_AGY_PATH || "agy";
}
