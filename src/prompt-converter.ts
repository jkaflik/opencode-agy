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
): string {
  const sections: string[] = [];

  if (tools.length > 0) {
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

function summarizeToolResultOutput(output: LanguageModelV3ToolResultOutput): string {
  const mcp = convertToolResultOutput(output);
  const text = mcp.content
    .map((c) => (c.type === "text" ? c.text || "" : `[image: ${c.mimeType || "image"}]`))
    .join("\n");
  return mcp.isError ? `[ERROR] ${text}` : text;
}

export function formatMessageAsTranscript(msg: LanguageModelV3Message): string {
  if (msg.role === "system") {
    return `[System]\n${msg.content}`;
  }
  if (msg.role === "user") {
    const parts = msg.content.map((p) =>
      p.type === "text" ? p.text : `[Attached ${p.mediaType}: ${p.filename || "file"}]`,
    );
    return `[User]\n${parts.join("\n")}`;
  }
  if (msg.role === "assistant") {
    const parts: string[] = [];
    for (const p of msg.content) {
      if (p.type === "text" && p.text) {
        parts.push(p.text);
      } else if (p.type === "tool-call") {
        const inputStr = typeof p.input === "string" ? p.input : JSON.stringify(p.input);
        parts.push(`[Tool Call: ${p.toolName}(${inputStr})]`);
      } else if (p.type === "tool-result") {
        parts.push(`[Tool Result (${p.toolName})]: ${summarizeToolResultOutput(p.output)}`);
      }
    }
    return `[Assistant]\n${parts.join("\n")}`;
  }
  // role === "tool"
  const parts: string[] = [];
  for (const p of msg.content) {
    if (p.type === "tool-result") {
      parts.push(`[Tool Result (${p.toolName}, id=${p.toolCallId})]:\n${summarizeToolResultOutput(p.output)}`);
    }
  }
  return parts.join("\n");
}

/**
 * Serializes a multi-turn OpenCode conversation into ACP content blocks when
 * starting a fresh ACP session mid-conversation (e.g. after cross-model switching,
 * session restart, or PsychoScript pause/resume).
 */
export function buildHistoryReplayBlocks(messages: readonly LanguageModelV3Message[]): AcpContentBlock[] {
  if (messages.length === 0) {
    return [{ type: "text", text: "" }];
  }
  if (messages.length === 1 && messages[0]!.role === "user") {
    return userMessageToAcpBlocks(messages[0]!);
  }

  const last = messages[messages.length - 1]!;
  const prior = messages.slice(0, -1);
  const transcript = prior.map(formatMessageAsTranscript).filter(Boolean).join("\n\n---\n\n");

  const blocks: AcpContentBlock[] = [];
  if (transcript) {
    blocks.push({
      type: "text",
      text: `<conversation_history>\n${transcript}\n</conversation_history>\n\nContinue the conversation naturally based on the history above and the latest message below.`,
    });
  }

  if (last.role === "user") {
    blocks.push(...userMessageToAcpBlocks(last));
  } else {
    blocks.push({
      type: "text",
      text: `${formatMessageAsTranscript(last)}\n\nPlease continue from this latest tool result.`,
    });
  }

  return blocks;
}

export function digestMessage(msg: LanguageModelV3Message): string {
  return sha256Short(formatMessageAsTranscript(msg));
}
