import crypto from "node:crypto";
import type {
  LanguageModelV3FilePart,
  LanguageModelV3FunctionTool,
  LanguageModelV3Message,
  LanguageModelV3Prompt,
  LanguageModelV3ToolResultOutput,
} from "@ai-sdk/provider";
import type { AcpContentBlock } from "./acp-client.ts";
import type { McpToolContentBlock, McpToolResult } from "./mcp-bridge.ts";
import { MCP_TOOL_PREFIX } from "./types.ts";

export function sha256Short(input: string): string {
  return crypto.createHash("sha256").update(input).digest("hex").slice(0, 16);
}

export function extractSystemAndMessages(prompt: LanguageModelV3Prompt): {
  systemText: string;
  nonSystemMessages: LanguageModelV3Message[];
} {
  const systemParts: string[] = [];
  const nonSystemMessages: LanguageModelV3Message[] = [];

  for (const msg of prompt) {
    if (msg.role === "system") {
      if (msg.content.trim()) {
        systemParts.push(msg.content);
      }
    } else {
      nonSystemMessages.push(msg);
    }
  }

  return {
    systemText: systemParts.join("\n\n"),
    nonSystemMessages,
  };
}

export function buildSystemPromptAppend(
  openCodeSystemText: string,
  tools: readonly LanguageModelV3FunctionTool[],
  options?: { isAuxiliary?: boolean },
): string {
  const sections: string[] = [];

  if (options?.isAuxiliary) {
    sections.push(
      [
        "[OpenCode Auxiliary Request]",
        "This is a text-only request (for example compaction, summarization, or title generation). No tools are provided or needed.",
        "Do NOT complain about missing tools; follow the instructions and exact output format/template requested below.",
      ].join("\n"),
    );
  } else if (tools.length > 0) {
    const bareNames = tools.map((t) => `\`${t.name}\``).join(", ");
    sections.push(
      [
        "[OpenCode Tool Bridge]",
        `All OpenCode tools are exposed via the "opencode" MCP server with a \`${MCP_TOOL_PREFIX}\` prefix (which may include a per-session suffix such as \`${MCP_TOOL_PREFIX}<id>_<tool>\`).`,
        `Bridged OpenCode tools: ${bareNames}.`,
        "When instructions below refer to a tool by its bare name, always invoke the exact matching tool name from your declared tool list (do not guess un-suffixed names).",
      ].join("\n"),
    );
  }

  if (openCodeSystemText.trim()) {
    sections.push(openCodeSystemText.trim());
  }

  return sections.join("\n\n");
}

export function hashTools(tools: readonly LanguageModelV3FunctionTool[]): string {
  const stable = tools.map((t) => ({
    name: t.name,
    description: t.description ?? "",
    inputSchema: t.inputSchema ?? null,
  }));
  return sha256Short(JSON.stringify(stable));
}

function filePartToAcpImage(part: LanguageModelV3FilePart): AcpContentBlock | null {
  if (!part.mediaType.startsWith("image/")) {
    return null;
  }
  if (part.data instanceof Uint8Array) {
    return {
      type: "image",
      data: Buffer.from(part.data).toString("base64"),
      mimeType: part.mediaType,
    };
  }
  if (typeof part.data === "string") {
    // Strip data URL prefix if present
    const base64 = part.data.includes(",") && part.data.startsWith("data:")
      ? part.data.slice(part.data.indexOf(",") + 1)
      : part.data;
    return {
      type: "image",
      data: base64,
      mimeType: part.mediaType,
    };
  }
  return null;
}

export function userMessageToAcpBlocks(msg: LanguageModelV3Message): AcpContentBlock[] {
  if (msg.role !== "user") {
    return [{ type: "text", text: formatMessageAsTranscript(msg) }];
  }

  const blocks: AcpContentBlock[] = [];
  for (const part of msg.content) {
    if (part.type === "text") {
      if (part.text.length > 0) {
        blocks.push({ type: "text", text: part.text });
      }
    } else if (part.type === "file") {
      const img = filePartToAcpImage(part);
      if (img) {
        blocks.push(img);
      } else {
        const label = part.filename || part.mediaType;
        blocks.push({ type: "text", text: `[Attached file: ${label}]` });
      }
    }
  }

  if (blocks.length === 0) {
    blocks.push({ type: "text", text: "" });
  }
  return blocks;
}

export function convertToolResultOutput(output: LanguageModelV3ToolResultOutput): McpToolResult {
  switch (output.type) {
    case "text":
      return { content: [{ type: "text", text: output.value }] };
    case "json":
      return {
        content: [
          {
            type: "text",
            text: typeof output.value === "string" ? output.value : JSON.stringify(output.value),
          },
        ],
      };
    case "error-text":
      return {
        content: [{ type: "text", text: output.value }],
        isError: true,
      };
    case "error-json":
      return {
        content: [
          {
            type: "text",
            text: typeof output.value === "string" ? output.value : JSON.stringify(output.value),
          },
        ],
        isError: true,
      };
    case "execution-denied":
      return {
        content: [
          {
            type: "text",
            text: output.reason
              ? `Tool execution denied by user: ${output.reason}`
              : "Tool execution denied by user.",
          },
        ],
        isError: true,
      };
    case "content": {
      const blocks: McpToolContentBlock[] = [];
      for (const item of output.value) {
        if (item.type === "text") {
          blocks.push({ type: "text", text: item.text });
        } else if (item.type === "image-data") {
          blocks.push({
            type: "image",
            data: item.data,
            mimeType: item.mediaType,
          });
        } else if (item.type === "file-data" && item.mediaType.startsWith("image/")) {
          blocks.push({
            type: "image",
            data: item.data,
            mimeType: item.mediaType,
          });
        } else if (item.type === "image-url" || item.type === "file-url") {
          blocks.push({ type: "text", text: `[Resource URL: ${item.url}]` });
        } else if (item.type === "file-data") {
          blocks.push({
            type: "text",
            text: `[Binary file: ${item.filename || item.mediaType}]`,
          });
        }
      }
      return {
        content: blocks.length > 0 ? blocks : [{ type: "text", text: "" }],
      };
    }
  }
}

const MAX_REPLAY_TOTAL_CHARS = 140_000;
const MAX_CHECKPOINT_CHARS = 24_000;
const MAX_HISTORICAL_TOOL_RESULT_CHARS = 2_000;
const MAX_HISTORICAL_MESSAGE_CHARS = 8_000;

function truncateMiddle(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const omitted = text.length - maxChars;
  const headLen = Math.floor(maxChars * 0.65);
  const tailLen = Math.max(0, maxChars - headLen - 48);
  return `${text.slice(0, headLen)}\n[... ${omitted} chars truncated ...]\n${text.slice(text.length - tailLen)}`;
}

function summarizeToolResultOutput(
  output: LanguageModelV3ToolResultOutput,
  maxChars?: number,
): string {
  const mcp = convertToolResultOutput(output);
  const raw = mcp.content
    .map((c) => (c.type === "text" ? c.text || "" : `[image: ${c.mimeType || "image"}]`))
    .join("\n");
  const text = maxChars ? truncateMiddle(raw, maxChars) : raw;
  return mcp.isError ? `[ERROR] ${text}` : text;
}

export function formatMessageAsTranscript(
  msg: LanguageModelV3Message,
  options?: { maxToolResultChars?: number; maxMessageChars?: number },
): string {
  const maxTool = options?.maxToolResultChars;
  let formatted = "";

  if (msg.role === "system") {
    formatted = `[System]\n${msg.content}`;
  } else if (msg.role === "user") {
    const parts = msg.content.map((p) =>
      p.type === "text" ? p.text : `[Attached ${p.mediaType}: ${p.filename || "file"}]`,
    );
    formatted = `[User]\n${parts.join("\n")}`;
  } else if (msg.role === "assistant") {
    const parts: string[] = [];
    for (const p of msg.content) {
      if (p.type === "text" && p.text) {
        parts.push(p.text);
      } else if (p.type === "tool-call") {
        const rawInput = typeof p.input === "string" ? p.input : JSON.stringify(p.input);
        const inputStr = maxTool ? truncateMiddle(rawInput, maxTool) : rawInput;
        parts.push(`[Tool Call: ${p.toolName}(${inputStr})]`);
      } else if (p.type === "tool-result") {
        parts.push(`[Tool Result (${p.toolName})]: ${summarizeToolResultOutput(p.output, maxTool)}`);
      }
    }
    formatted = `[Assistant]\n${parts.join("\n")}`;
  } else {
    // role === "tool"
    const parts: string[] = [];
    for (const p of msg.content) {
      if (p.type === "tool-result") {
        parts.push(
          `[Tool Result (${p.toolName}, id=${p.toolCallId})]:\n${summarizeToolResultOutput(p.output, maxTool)}`,
        );
      }
    }
    formatted = parts.join("\n");
  }

  return options?.maxMessageChars ? truncateMiddle(formatted, options.maxMessageChars) : formatted;
}

export const SYSTEM_UPDATE_PREFIX = "[OpenCode System Instruction Update]";

/**
 * OpenCode v2's AISDK message adapter (`ff`) drops mid-conversation `role: "system"`
 * messages (Plan/Build agent switches, AGENTS.md diffs, Code Mode catalog updates)
 * before `LanguageModelV3.doStream()` receives `options.prompt`.
 *
 * Converting them to `role: "user"` messages inside `ctx.session.hook("context")`
 * preserves them intact for `opencode-agy` without mutating the initial system prompt.
 */
export function preserveMidConversationSystemMessages<T extends { role?: string; content?: unknown }>(
  messages: readonly T[],
): T[] {
  let changed = false;
  const result = messages.map((msg) => {
    if (msg?.role !== "system") return msg;
    let text = "";
    if (typeof msg.content === "string") {
      text = msg.content;
    } else if (Array.isArray(msg.content)) {
      text = msg.content
        .filter((p: any) => p?.type === "text" && typeof p.text === "string")
        .map((p: any) => p.text)
        .join("\n");
    }
    text = text.trim();
    if (!text) return msg;
    changed = true;
    const base: Record<string, unknown> = {
      role: "user",
      content: [{ type: "text", text: `${SYSTEM_UPDATE_PREFIX}\n${text}` }],
    };
    if ("id" in msg && (msg as any).id !== undefined) {
      base.id = (msg as any).id;
    }
    return base as unknown as T;
  });
  return changed ? result : (messages as T[]);
}

export function buildActiveAgentModeNotice(agent: string): string {
  const normalized = agent.trim();
  if (!normalized) return "";
  if (normalized.toLowerCase() === "plan") {
    return [
      "<opencode_active_agent>",
      "Active OpenCode agent: plan (Plan mode).",
      "Stay read-only and do not modify workspace files or ask subagents to modify files until the user switches agents.",
      "</opencode_active_agent>",
    ].join("\n");
  }
  return [
    "<opencode_active_agent>",
    `Active OpenCode agent: ${normalized} (NOT Plan mode).`,
    `Any Plan mode instructions or read-only restrictions from the initial system prompt or earlier history are no longer active. Proceed with full ${normalized} capabilities.`,
    "</opencode_active_agent>",
  ].join("\n");
}

/**
 * Serializes a multi-turn OpenCode conversation into ACP content blocks when
 * starting a fresh ACP session mid-conversation (e.g. after cross-model switching,
 * session restart, PsychoScript pause/resume, or background compaction).
 *
 * Enforces a strict character budget well below Antigravity's ~190 KB single-input
 * truncation limit so the latest user/compaction instruction is NEVER truncated away.
 */
export function buildHistoryReplayBlocks(
  messages: readonly LanguageModelV3Message[],
  options?: { isAuxiliary?: boolean; maxTotalChars?: number; currentAgent?: string },
): AcpContentBlock[] {
  if (messages.length === 0) {
    return [{ type: "text", text: "" }];
  }
  if (messages.length === 1 && messages[0]!.role === "user") {
    return userMessageToAcpBlocks(messages[0]!);
  }

  const maxTotalChars = options?.maxTotalChars ?? MAX_REPLAY_TOTAL_CHARS;
  const last = messages[messages.length - 1]!;
  const prior = messages.slice(0, -1);

  const lastBlocks: AcpContentBlock[] =
    last.role === "user"
      ? userMessageToAcpBlocks(last)
      : [
          {
            type: "text",
            text: options?.isAuxiliary
              ? formatMessageAsTranscript(last, {
                  maxToolResultChars: MAX_HISTORICAL_TOOL_RESULT_CHARS,
                })
              : `${formatMessageAsTranscript(last, {
                  maxToolResultChars: MAX_HISTORICAL_TOOL_RESULT_CHARS * 2,
                })}\n\nPlease continue from this latest tool result.`,
          },
        ];

  const lastChars = lastBlocks.reduce((acc, b) => acc + (b.text?.length ?? 0), 0);
  const overheadChars = 512;
  let remainingBudget = Math.max(4_000, maxTotalChars - lastChars - overheadChars);

  // Preserve leading checkpoint/summary message if present, then pack newest prior messages first
  const keptHead: string[] = [];
  let startIdx = 0;
  if (prior.length > 0) {
    const firstFormatted = formatMessageAsTranscript(prior[0]!, {
      maxToolResultChars: MAX_HISTORICAL_TOOL_RESULT_CHARS,
      maxMessageChars: MAX_CHECKPOINT_CHARS,
    });
    if (firstFormatted.includes("<conversation-checkpoint>") || firstFormatted.includes("<summary>")) {
      const capped = truncateMiddle(firstFormatted, Math.min(MAX_CHECKPOINT_CHARS, remainingBudget));
      keptHead.push(capped);
      remainingBudget = Math.max(0, remainingBudget - capped.length);
      startIdx = 1;
    }
  }

  const keptTail: string[] = [];
  let omittedCount = 0;
  for (let i = prior.length - 1; i >= startIdx; i--) {
    const entry = formatMessageAsTranscript(prior[i]!, {
      maxToolResultChars: MAX_HISTORICAL_TOOL_RESULT_CHARS,
      maxMessageChars: MAX_HISTORICAL_MESSAGE_CHARS,
    });
    if (!entry) continue;
    if (entry.length + 10 <= remainingBudget) {
      keptTail.push(entry);
      remainingBudget -= entry.length + 10;
    } else {
      omittedCount += i - startIdx + 1;
      break;
    }
  }
  keptTail.reverse();

  const sections: string[] = [...keptHead];
  if (omittedCount > 0) {
    sections.push(`[... ${omittedCount} earlier messages omitted to fit context budget ...]`);
  }
  sections.push(...keptTail);

  const transcript = sections.filter(Boolean).join("\n\n---\n\n");
  const blocks: AcpContentBlock[] = [];
  if (transcript) {
    const footer = options?.isAuxiliary
      ? "Follow the instruction below using the conversation history above."
      : "Continue the conversation naturally based on the history above and the latest message below.";
    blocks.push({
      type: "text",
      text: `<conversation_history>\n${transcript}\n</conversation_history>\n\n${footer}`,
    });
  }

  if (!options?.isAuxiliary && options?.currentAgent) {
    const modeNotice = buildActiveAgentModeNotice(options.currentAgent);
    if (modeNotice) {
      blocks.push({ type: "text", text: modeNotice });
    }
  }

  blocks.push(...lastBlocks);
  return blocks;
}

export function digestMessage(msg: LanguageModelV3Message): string {
  return sha256Short(formatMessageAsTranscript(msg));
}
