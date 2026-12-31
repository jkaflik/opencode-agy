import crypto from "node:crypto";
import http from "node:http";
import type { AddressInfo } from "node:net";
import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3FunctionTool,
  LanguageModelV3Message,
  LanguageModelV3StreamPart,
  LanguageModelV3ToolResultOutput,
  LanguageModelV3Usage,
} from "@ai-sdk/provider";
import { AgyLanguageModel } from "./language-model.ts";
import type { SessionManager } from "./session-manager.ts";

const MAX_RESPONSES_BODY_BYTES = 40 * 1024 * 1024;

type JsonObject = Record<string, unknown>;

function asObject(value: unknown): JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as JsonObject)
    : {};
}

function asString(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function parseDataUrl(url: string): { mediaType: string; data: string } | null {
  const match = /^data:([^;,]+);base64,(.+)$/s.exec(url);
  if (!match) return null;
  return {
    mediaType: match[1]!.trim() || "application/octet-stream",
    data: match[2]!,
  };
}

function parseJsonValue(raw: unknown): unknown {
  if (typeof raw !== "string") return raw ?? {};
  const trimmed = raw.trim();
  if (!trimmed) return {};
  try {
    return JSON.parse(trimmed);
  } catch {
    return { raw: trimmed };
  }
}

function extractPlainText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const parts: string[] = [];
  for (const part of content) {
    if (typeof part === "string") {
      parts.push(part);
      continue;
    }
    const obj = asObject(part);
    const text = asString(obj.text);
    if (text) parts.push(text);
  }
  return parts.join("\n");
}

function convertUserContent(
  content: unknown,
): Array<
  | { type: "text"; text: string }
  | { type: "file"; data: string | URL; mediaType: string; filename?: string }
> {
  if (typeof content === "string") {
    return [{ type: "text", text: content }];
  }
  if (!Array.isArray(content)) {
    return [{ type: "text", text: "" }];
  }

  const parts: Array<
    | { type: "text"; text: string }
    | { type: "file"; data: string | URL; mediaType: string; filename?: string }
  > = [];

  for (const rawPart of content) {
    if (typeof rawPart === "string") {
      parts.push({ type: "text", text: rawPart });
      continue;
    }
    const part = asObject(rawPart);
    const type = asString(part.type);

    if (type === "input_text" || type === "text" || type === "output_text") {
      parts.push({ type: "text", text: asString(part.text) });
      continue;
    }

    if (type === "input_image" || type === "image_url") {
      const imageUrl =
        typeof part.image_url === "string"
          ? part.image_url
          : asString(asObject(part.image_url).url);
      if (!imageUrl) continue;
      const parsed = parseDataUrl(imageUrl);
      if (parsed) {
        parts.push({
          type: "file",
          data: parsed.data,
          mediaType: parsed.mediaType,
        });
      } else {
        try {
          parts.push({
            type: "file",
            data: new URL(imageUrl),
            mediaType: "image/png",
          });
        } catch {
          parts.push({ type: "text", text: `[Image: ${imageUrl}]` });
        }
      }
      continue;
    }

    if (type === "input_file" || type === "file") {
      const filename = asString(part.filename) || undefined;
      const fileData = asString(part.file_data);
      const fileUrl = asString(part.file_url);
      if (fileData) {
        const parsed = parseDataUrl(fileData);
        if (parsed) {
          parts.push({
            type: "file",
            data: parsed.data,
            mediaType: parsed.mediaType,
            filename,
          });
        } else {
          parts.push({
            type: "file",
            data: fileData,
            mediaType: filename?.toLowerCase().endsWith(".pdf")
              ? "application/pdf"
              : "application/octet-stream",
            filename,
          });
        }
      } else if (fileUrl) {
        try {
          parts.push({
            type: "file",
            data: new URL(fileUrl),
            mediaType: "application/pdf",
            filename,
          });
        } catch {
          parts.push({ type: "text", text: `[File: ${filename || fileUrl}]` });
        }
      }
    }
  }

  return parts.length > 0 ? parts : [{ type: "text", text: "" }];
}

function convertToolOutput(output: unknown): LanguageModelV3ToolResultOutput {
  if (typeof output === "string") {
    return { type: "text", value: output };
  }
  if (!Array.isArray(output)) {
    return {
      type: "text",
      value: output === undefined || output === null ? "" : JSON.stringify(output),
    };
  }

  const items: Extract<LanguageModelV3ToolResultOutput, { type: "content" }>["value"] = [];
  for (const rawItem of output) {
    if (typeof rawItem === "string") {
      items.push({ type: "text", text: rawItem });
      continue;
    }
    const item = asObject(rawItem);
    const type = asString(item.type);

    if (type === "input_text" || type === "text" || type === "output_text") {
      items.push({ type: "text", text: asString(item.text) });
      continue;
    }

    if (type === "input_image" || type === "image_url") {
      const imageUrl =
        typeof item.image_url === "string"
          ? item.image_url
          : asString(asObject(item.image_url).url);
      if (!imageUrl) continue;
      const parsed = parseDataUrl(imageUrl);
      if (parsed) {
        items.push({
          type: "image-data",
          data: parsed.data,
          mediaType: parsed.mediaType,
        });
      } else {
        items.push({ type: "image-url", url: imageUrl });
      }
      continue;
    }

    if (type === "input_file" || type === "file") {
      const filename = asString(item.filename) || undefined;
      const fileData = asString(item.file_data);
      const fileUrl = asString(item.file_url);
      if (fileData) {
        const parsed = parseDataUrl(fileData);
        items.push({
          type: "file-data",
          data: parsed ? parsed.data : fileData,
          mediaType: parsed ? parsed.mediaType : "application/octet-stream",
          filename,
        });
      } else if (fileUrl) {
        items.push({ type: "file-url", url: fileUrl });
      }
    }
  }

  return {
    type: "content",
    value: items.length > 0 ? items : [{ type: "text", text: "" }],
  };
}

export function responsesBodyToCallOptions(
  payload: JsonObject,
  reqHeaders: http.IncomingHttpHeaders,
  abortSignal: AbortSignal,
): { modelId: string; options: LanguageModelV3CallOptions; stream: boolean } {
  const modelId = asString(payload.model).trim();
  const prompt: LanguageModelV3Message[] = [];
  const toolNames = new Map<string, string>();

  const instructions = asString(payload.instructions).trim();
  if (instructions) {
    prompt.push({ role: "system", content: instructions });
  }

  const pushAssistantPart = (
    part: Extract<LanguageModelV3Message, { role: "assistant" }>["content"][number],
  ) => {
    const last = prompt[prompt.length - 1];
    if (last && last.role === "assistant") {
      last.content.push(part);
    } else {
      prompt.push({ role: "assistant", content: [part] });
    }
  };

  const pushToolPart = (
    part: Extract<LanguageModelV3Message, { role: "tool" }>["content"][number],
  ) => {
    const last = prompt[prompt.length - 1];
    if (last && last.role === "tool") {
      last.content.push(part);
    } else {
      prompt.push({ role: "tool", content: [part] });
    }
  };

  const input = payload.input;
  if (typeof input === "string") {
    prompt.push({ role: "user", content: [{ type: "text", text: input }] });
  } else if (Array.isArray(input)) {
    for (const rawItem of input) {
      const item = asObject(rawItem);
      const type = asString(item.type);
      const role = asString(item.role);

      if (role === "system" || role === "developer") {
        const text = extractPlainText(item.content);
        if (text) {
          prompt.push({ role: "system", content: text });
        }
        continue;
      }

      if (role === "user") {
        prompt.push({ role: "user", content: convertUserContent(item.content) });
        continue;
      }

      if (role === "assistant") {
        const text = extractPlainText(item.content);
        if (text) {
          pushAssistantPart({ type: "text", text });
        }
        continue;
      }

      if (type === "reasoning") {
        const summary = Array.isArray(item.summary)
          ? item.summary
              .map((s) => asString(asObject(s).text))
              .filter(Boolean)
              .join("\n\n")
          : "";
        if (summary) {
          pushAssistantPart({ type: "reasoning", text: summary });
        }
        continue;
      }

      if (type === "function_call" || type === "custom_tool_call") {
        const callId = asString(item.call_id) || asString(item.id) || `call_${crypto.randomUUID().slice(0, 8)}`;
        const name = asString(item.name);
        if (name) {
          toolNames.set(callId, name);
        }
        pushAssistantPart({
          type: "tool-call",
          toolCallId: callId,
          toolName: name || "tool",
          input: type === "custom_tool_call" ? { input: asString(item.input) } : parseJsonValue(item.arguments),
        });
        continue;
      }

      if (type === "function_call_output" || type === "custom_tool_call_output") {
        const callId = asString(item.call_id);
        pushToolPart({
          type: "tool-result",
          toolCallId: callId,
          toolName: toolNames.get(callId) ?? "tool",
          output: convertToolOutput(item.output),
        });
        continue;
      }
    }
  }

  let tools: LanguageModelV3FunctionTool[] = [];
  if (Array.isArray(payload.tools)) {
    for (const rawTool of payload.tools) {
      const tool = asObject(rawTool);
      if (tool.type !== "function") continue;
      const name = asString(tool.name);
      if (!name) continue;
      tools.push({
        type: "function",
        name,
        description: asString(tool.description) || undefined,
        inputSchema:
          typeof tool.parameters === "object" && tool.parameters !== null
            ? (tool.parameters as Record<string, any>)
            : { type: "object", properties: {} },
      });
    }
  }

  const toolChoice = payload.tool_choice;
  if (toolChoice === "none") {
    tools = [];
  } else if (typeof toolChoice === "object" && toolChoice !== null) {
    const choiceObj = asObject(toolChoice);
    const chosenName = asString(choiceObj.name).trim();
    if (choiceObj.type === "function" && chosenName) {
      tools = tools.filter((t) => t.name === chosenName);
    }
  }

  const headerValue = (name: string): string => {
    const raw = reqHeaders[name];
    if (Array.isArray(raw)) return raw[0]?.trim() ?? "";
    return typeof raw === "string" ? raw.trim() : "";
  };

  const sessionId =
    headerValue("x-opencode-session-id") ||
    headerValue("x-opencode-session") ||
    asString(payload.prompt_cache_key).trim();

  const reasoningObj = asObject(payload.reasoning);
  const variant = headerValue("x-opencode-variant") || asString(reasoningObj.effort).trim();

  const headers: Record<string, string> = {};
  if (sessionId) headers["x-opencode-session-id"] = sessionId;
  if (variant) headers["x-opencode-variant"] = variant;
  const requestKind = headerValue("x-opencode-request-kind");
  if (requestKind) headers["x-opencode-request-kind"] = requestKind;
  const agent = headerValue("x-opencode-agent");
  if (agent) headers["x-opencode-agent"] = agent;

  return {
    modelId,
    stream: payload.stream === true,
    options: {
      prompt,
      tools: tools.length > 0 ? tools : undefined,
      headers,
      abortSignal,
    },
  };
}

export function classifyAgyError(err: unknown): {
  status: number;
  type: string;
  code: string;
  message: string;
} {
  const raw = err instanceof Error ? err.message : String(err);

  if (/\b401\b|unauthenticated|not logged in|please log ?in|unauthorized|invalid.*credential|token.*expired|agy login/i.test(raw)) {
    return {
      status: 401,
      type: "authentication_error",
      code: "invalid_api_key",
      message: "Antigravity authentication required",
    };
  }

  if (/context.*length|prompt.*too long|token.*limit|maximum.*context/i.test(raw)) {
    return {
      status: 400,
      type: "invalid_request_error",
      code: "context_length_exceeded",
      message: "Prompt exceeds the model context length",
    };
  }

  if (/rate[ _-]?limit|too many requests/i.test(raw)) {
    return {
      status: 429,
      type: "rate_limit_error",
      code: "rate_limit_exceeded",
      message: "Antigravity rate limit exceeded",
    };
  }

  if (/resource_exhausted|quota|usage[ _-]?limit|daily.*limit|limit reached/i.test(raw)) {
    return {
      status: 429,
      type: "insufficient_quota",
      code: "provider_limit_reached",
      message: "Antigravity quota limit reached",
    };
  }

  if (/\b429\b/.test(raw)) {
    return {
      status: 429,
      type: "rate_limit_error",
      code: "rate_limit_exceeded",
      message: "Antigravity rate limit exceeded",
    };
  }

  if (/\b400\b|invalid_argument/i.test(raw)) {
    return {
      status: 400,
      type: "invalid_request_error",
      code: "invalid_request",
      message: "Antigravity rejected the request",
    };
  }

  if (/\b503\b|no capacity|overloaded|unavailable|ENOENT|exited unexpectedly/i.test(raw)) {
    return {
      status: 503,
      type: "server_error",
      code: "server_error",
      message: "Antigravity service temporarily unavailable",
    };
  }

  return {
    status: 502,
    type: "server_error",
    code: "server_error",
    message: "Antigravity bridge request failed",
  };
}

function toResponsesUsage(usage?: LanguageModelV3Usage) {
  const inputTokens = usage?.inputTokens?.total ?? 0;
  const cachedTokens = usage?.inputTokens?.cacheRead ?? 0;
  const outputTokens = usage?.outputTokens?.total ?? 0;
  const reasoningTokens = usage?.outputTokens?.reasoning ?? 0;
  return {
    input_tokens: inputTokens,
    input_tokens_details: { cached_tokens: cachedTokens },
    output_tokens: outputTokens,
    output_tokens_details: { reasoning_tokens: reasoningTokens },
    total_tokens: inputTokens + outputTokens,
  };
}

function normalizeId(prefix: string, raw: string): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9_-]/g, "");
  return cleaned.includes("_") ? cleaned : `${prefix}_${cleaned || crypto.randomUUID().slice(0, 8)}`;
}

/**
 * Localhost OpenAI Responses API server (`127.0.0.1:0`) backed by `SessionManager` / `AgyLanguageModel`.
 * Lets OpenCode (and plugins such as `gateway`) talk to `agy/*` chat models over the standard
 * `@opencode/ai/providers/openai-compatible/responses` protocol without any `aisdk:*` hook.
 */
export class ResponsesBridgeServer {
  private readonly createModel: (modelId: string) => LanguageModelV3;
  private readonly token: string;
  private readonly activeControllers = new Set<AbortController>();
  private server: http.Server | null = null;
  private startPromise: Promise<{ baseUrl: string; token: string }> | null = null;
  private port = 0;

  constructor(managerOrFactory: SessionManager | ((modelId: string) => LanguageModelV3)) {
    this.createModel =
      typeof managerOrFactory === "function"
        ? managerOrFactory
        : (modelId: string) => new AgyLanguageModel(modelId, managerOrFactory);
    this.token = crypto.randomBytes(24).toString("hex");
  }

  async start(): Promise<{ baseUrl: string; token: string }> {
    if (this.server && this.port > 0) {
      return { baseUrl: `http://127.0.0.1:${this.port}/v1`, token: this.token };
    }
    if (this.startPromise) {
      return this.startPromise;
    }

    this.startPromise = (async () => {
      const server = http.createServer((req, res) => {
        void this.handleRequest(req, res).catch(() => {
          if (!res.headersSent && !res.writableEnded) {
            this.sendJson(res, 500, {
              error: {
                type: "server_error",
                code: "server_error",
                message: "Antigravity bridge request failed",
              },
            });
          } else if (!res.writableEnded) {
            res.end();
          }
        });
      });

      await new Promise<void>((resolve, reject) => {
        server.once("error", reject);
        server.listen(0, "127.0.0.1", () => {
          server.off("error", reject);
          resolve();
        });
      });

      const address = server.address() as AddressInfo | null;
      if (!address) {
        server.close();
        throw new Error("Failed to bind local ResponsesBridgeServer");
      }

      server.unref();
      this.server = server;
      this.port = address.port;
      return { baseUrl: `http://127.0.0.1:${this.port}/v1`, token: this.token };
    })().finally(() => {
      this.startPromise = null;
    });

    return this.startPromise;
  }

  private verifyAuth(req: http.IncomingMessage): boolean {
    const authHeader = req.headers.authorization;
    const bearer =
      typeof authHeader === "string" && authHeader.startsWith("Bearer ")
        ? authHeader.slice(7).trim()
        : "";
    const tokenHeader = req.headers["x-agy-token"];
    const supplied = typeof tokenHeader === "string" ? tokenHeader.trim() : bearer;
    if (!supplied) return false;
    const expected = Buffer.from(this.token);
    const actual = Buffer.from(supplied);
    return expected.length === actual.length && crypto.timingSafeEqual(expected, actual);
  }

  private async handleRequest(
    req: http.IncomingMessage,
    res: http.ServerResponse,
  ): Promise<void> {
    if (!this.verifyAuth(req)) {
      this.sendJson(res, 401, {
        error: { type: "authentication_error", code: "invalid_api_key", message: "Unauthorized" },
      });
      return;
    }

    let pathname = "";
    try {
      pathname = new URL(req.url || "/", "http://127.0.0.1").pathname;
    } catch {
      this.sendJson(res, 400, {
        error: { type: "invalid_request_error", code: "invalid_request", message: "Invalid request URL" },
      });
      return;
    }

    if (req.method !== "POST" || (pathname !== "/v1/responses" && pathname !== "/responses")) {
      this.sendJson(res, 404, { error: { type: "invalid_request_error", code: "not_found", message: "Not found" } });
      return;
    }

    const contentLength = Number(req.headers["content-length"]);
    if (Number.isFinite(contentLength) && contentLength > MAX_RESPONSES_BODY_BYTES) {
      req.resume();
      this.sendJson(res, 413, {
        error: {
          type: "invalid_request_error",
          code: "request_too_large",
          message: "Request body exceeds maximum size",
        },
      });
      return;
    }

    let rawBody = "";
    try {
      rawBody = await this.readBody(req);
    } catch (err) {
      const tooLarge = (err as { code?: string })?.code === "PAYLOAD_TOO_LARGE";
      this.sendJson(res, tooLarge ? 413 : 400, {
        error: {
          type: "invalid_request_error",
          code: tooLarge ? "request_too_large" : "invalid_request",
          message: tooLarge
            ? "Request body exceeds maximum size"
            : "Failed to read request body",
        },
      });
      return;
    }

    let payload: JsonObject;
    try {
      const parsed: unknown = JSON.parse(rawBody);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        this.sendJson(res, 400, {
          error: { type: "invalid_request_error", code: "invalid_json", message: "Request body must be a JSON object" },
        });
        return;
      }
      payload = parsed as JsonObject;
    } catch {
      this.sendJson(res, 400, {
        error: { type: "invalid_request_error", code: "invalid_json", message: "Invalid JSON body" },
      });
      return;
    }

    const abortController = new AbortController();
    this.activeControllers.add(abortController);
    const onClose = () => {
      if (!res.writableEnded) {
        abortController.abort();
      }
    };
    res.once("close", onClose);

    let reader: ReadableStreamDefaultReader<LanguageModelV3StreamPart> | null = null;
    const responseId = `resp_${crypto.randomUUID().replaceAll("-", "")}`;
    const createdAt = Math.floor(Date.now() / 1000);
    let sequenceNumber = 0;
    let wantStream = false;
    let modelId = "";

    const emit = (event: JsonObject) => {
      if (!wantStream || res.writableEnded) return;
      const type = asString(event.type);
      const frame = { ...event, sequence_number: sequenceNumber++ };
      res.write(`event: ${type}\ndata: ${JSON.stringify(frame)}\n\n`);
    };

    try {
      const converted = responsesBodyToCallOptions(
        payload,
        req.headers,
        abortController.signal,
      );
      modelId = converted.modelId;
      wantStream = converted.stream;
      const options = converted.options;

      if (!modelId) {
        this.sendJson(res, 400, {
          error: { type: "invalid_request_error", code: "invalid_request", message: "Missing model" },
        });
        return;
      }

      const model = this.createModel(modelId);
      const { stream } = await model.doStream(options);
      reader = stream.getReader();

      // Wait for the first meaningful part past stream-start/response-metadata so early errors
      // (auth, quota, missing binary, capacity) return a proper non-200 HTTP status before headers flush.
      let firstMeaningful: LanguageModelV3StreamPart | null = null;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (!value) continue;
        if (value.type === "stream-start" || value.type === "response-metadata") {
          continue;
        }
        firstMeaningful = value;
        break;
      }

      if (firstMeaningful?.type === "error") {
        const classified = classifyAgyError(firstMeaningful.error);
        this.sendJson(res, classified.status, {
          error: {
            type: classified.type,
            code: classified.code,
            message: classified.message,
          },
        });
        return;
      }

      if (!firstMeaningful) {
        this.sendJson(res, 502, {
          error: {
            type: "server_error",
            code: "server_error",
            message: "Upstream stream ended before producing output",
          },
        });
        return;
      }

      const outputItems: JsonObject[] = [];
      let nextOutputIndex = 0;

      let activeReasoning: { itemId: string; outputIndex: number; text: string } | null = null;
      let activeText: { itemId: string; outputIndex: number; text: string } | null = null;
      let finalUsage = toResponsesUsage();
      let finalStatus: "completed" | "incomplete" | "failed" = "completed";
      let incompleteReason: string | undefined;
      let midStreamError: { type: string; code: string; message: string } | null = null;
      let sawFinish = false;
      let failureStatus = 502;

      if (wantStream) {
        res.writeHead(200, {
          "content-type": "text/event-stream; charset=utf-8",
          "cache-control": "no-cache, no-transform",
          connection: "keep-alive",
        });
        emit({
          type: "response.created",
          response: {
            id: responseId,
            object: "response",
            created_at: createdAt,
            status: "in_progress",
            model: modelId,
            output: [],
          },
        });
      }

      const handlePart = (part: LanguageModelV3StreamPart) => {
        switch (part.type) {
          case "reasoning-start": {
            const itemId = normalizeId("rs", part.id);
            const outputIndex = nextOutputIndex++;
            activeReasoning = { itemId, outputIndex, text: "" };
            emit({
              type: "response.output_item.added",
              output_index: outputIndex,
              item: { type: "reasoning", id: itemId, summary: [] },
            });
            break;
          }
          case "reasoning-delta": {
            if (!activeReasoning) {
              const itemId = normalizeId("rs", part.id);
              const outputIndex = nextOutputIndex++;
              activeReasoning = { itemId, outputIndex, text: "" };
              emit({
                type: "response.output_item.added",
                output_index: outputIndex,
                item: { type: "reasoning", id: itemId, summary: [] },
              });
            }
            activeReasoning.text += part.delta;
            emit({
              type: "response.reasoning_summary_text.delta",
              item_id: activeReasoning.itemId,
              output_index: activeReasoning.outputIndex,
              summary_index: 0,
              delta: part.delta,
            });
            break;
          }
          case "reasoning-end": {
            if (!activeReasoning) break;
            const { itemId, outputIndex, text } = activeReasoning;
            activeReasoning = null;
            emit({
              type: "response.reasoning_summary_text.done",
              item_id: itemId,
              output_index: outputIndex,
              summary_index: 0,
              text,
            });
            const item: JsonObject = {
              type: "reasoning",
              id: itemId,
              summary: text ? [{ type: "summary_text", text }] : [],
            };
            outputItems.push(item);
            emit({
              type: "response.output_item.done",
              output_index: outputIndex,
              item,
            });
            break;
          }
          case "text-start": {
            const itemId = normalizeId("msg", part.id);
            const outputIndex = nextOutputIndex++;
            activeText = { itemId, outputIndex, text: "" };
            emit({
              type: "response.output_item.added",
              output_index: outputIndex,
              item: {
                type: "message",
                id: itemId,
                role: "assistant",
                status: "in_progress",
                content: [],
              },
            });
            emit({
              type: "response.content_part.added",
              item_id: itemId,
              output_index: outputIndex,
              content_index: 0,
              part: { type: "output_text", text: "", annotations: [] },
            });
            break;
          }
          case "text-delta": {
            if (!activeText) {
              const itemId = normalizeId("msg", part.id);
              const outputIndex = nextOutputIndex++;
              activeText = { itemId, outputIndex, text: "" };
              emit({
                type: "response.output_item.added",
                output_index: outputIndex,
                item: {
                  type: "message",
                  id: itemId,
                  role: "assistant",
                  status: "in_progress",
                  content: [],
                },
              });
              emit({
                type: "response.content_part.added",
                item_id: itemId,
                output_index: outputIndex,
                content_index: 0,
                part: { type: "output_text", text: "", annotations: [] },
              });
            }
            activeText.text += part.delta;
            emit({
              type: "response.output_text.delta",
              item_id: activeText.itemId,
              output_index: activeText.outputIndex,
              content_index: 0,
              delta: part.delta,
            });
            break;
          }
          case "text-end": {
            if (!activeText) break;
            const { itemId, outputIndex, text } = activeText;
            activeText = null;
            emit({
              type: "response.output_text.done",
              item_id: itemId,
              output_index: outputIndex,
              content_index: 0,
              text,
            });
            emit({
              type: "response.content_part.done",
              item_id: itemId,
              output_index: outputIndex,
              content_index: 0,
              part: { type: "output_text", text, annotations: [] },
            });
            const item: JsonObject = {
              type: "message",
              id: itemId,
              role: "assistant",
              status: "completed",
              content: [{ type: "output_text", text, annotations: [] }],
            };
            outputItems.push(item);
            emit({
              type: "response.output_item.done",
              output_index: outputIndex,
              item,
            });
            break;
          }
          case "tool-call": {
            const itemId = `fc_${crypto.randomUUID().replaceAll("-", "").slice(0, 16)}`;
            const outputIndex = nextOutputIndex++;
            const args = typeof part.input === "string" ? part.input : JSON.stringify(part.input ?? {});
            emit({
              type: "response.output_item.added",
              output_index: outputIndex,
              item: {
                type: "function_call",
                id: itemId,
                call_id: part.toolCallId,
                name: part.toolName,
                arguments: "",
                status: "in_progress",
              },
            });
            if (args) {
              emit({
                type: "response.function_call_arguments.delta",
                item_id: itemId,
                output_index: outputIndex,
                delta: args,
              });
            }
            emit({
              type: "response.function_call_arguments.done",
              item_id: itemId,
              output_index: outputIndex,
              arguments: args,
            });
            const item: JsonObject = {
              type: "function_call",
              id: itemId,
              call_id: part.toolCallId,
              name: part.toolName,
              arguments: args,
              status: "completed",
            };
            outputItems.push(item);
            emit({
              type: "response.output_item.done",
              output_index: outputIndex,
              item,
            });
            break;
          }
          case "error": {
            const classified = classifyAgyError(part.error);
            failureStatus = classified.status;
            midStreamError = {
              type: classified.type,
              code: classified.code,
              message: classified.message,
            };
            finalStatus = "failed";
            break;
          }
          case "finish": {
            sawFinish = true;
            finalUsage = toResponsesUsage(part.usage);
            if (part.finishReason.unified === "error") {
              finalStatus = "failed";
            } else if (part.finishReason.unified === "length") {
              finalStatus = "incomplete";
              incompleteReason = "max_output_tokens";
            } else if (part.finishReason.unified === "content-filter") {
              finalStatus = "incomplete";
              incompleteReason = "content_filter";
            } else if (finalStatus !== "failed") {
              finalStatus = "completed";
            }
            break;
          }
        }
      };

      if (firstMeaningful) {
        handlePart(firstMeaningful);
      }

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (!value) continue;
        handlePart(value);
      }

      if (!sawFinish && !abortController.signal.aborted && (finalStatus as string) !== "failed") {
        finalStatus = "failed";
        midStreamError = {
          type: "server_error",
          code: "server_error",
          message: "Upstream stream ended unexpectedly",
        };
      }

      const status = finalStatus as "completed" | "incomplete" | "failed";
      const streamError = midStreamError as { type: string; code: string; message: string } | null;

      const responseObject: JsonObject = {
        id: responseId,
        object: "response",
        created_at: createdAt,
        status,
        model: modelId,
        output: outputItems,
        usage: finalUsage,
        ...(incompleteReason ? { incomplete_details: { reason: incompleteReason } } : {}),
        ...(streamError ? { error: streamError } : {}),
      };

      if (wantStream) {
        if (status === "failed") {
          emit({
            type: "response.failed",
            response: responseObject,
            ...(streamError ? { error: streamError } : {}),
          });
        } else if (status === "incomplete") {
          emit({
            type: "response.incomplete",
            response: responseObject,
          });
        } else {
          emit({
            type: "response.completed",
            response: responseObject,
          });
        }
        if (!res.writableEnded) {
          res.end();
        }
      } else if (status === "failed") {
        this.sendJson(res, failureStatus, { error: streamError ?? classifyAgyError("failed") });
      } else {
        this.sendJson(res, 200, responseObject);
      }
    } catch (err) {
      const classified = classifyAgyError(err);
      if (!res.headersSent) {
        this.sendJson(res, classified.status, {
          error: {
            type: classified.type,
            code: classified.code,
            message: classified.message,
          },
        });
      } else if (!res.writableEnded) {
        if (wantStream) {
          const errorObj = {
            type: classified.type,
            code: classified.code,
            message: classified.message,
          };
          emit({
            type: "response.failed",
            response: {
              id: responseId,
              object: "response",
              created_at: createdAt,
              status: "failed",
              model: modelId,
              output: [],
              error: errorObj,
            },
            error: errorObj,
          });
        }
        res.end();
      }
    } finally {
      this.activeControllers.delete(abortController);
      res.off("close", onClose);
      if (reader) {
        try {
          reader.releaseLock();
        } catch {
          // ignore
        }
      }
    }
  }

  private readBody(req: http.IncomingMessage): Promise<string> {
    return new Promise((resolve, reject) => {
      const chunks: Buffer[] = [];
      let total = 0;
      let overflow = false;
      req.on("data", (chunk: Buffer) => {
        if (overflow) return;
        total += chunk.length;
        if (total > MAX_RESPONSES_BODY_BYTES) {
          overflow = true;
          chunks.length = 0;
          return;
        }
        chunks.push(chunk);
      });
      req.on("end", () => {
        if (overflow) {
          const err = new Error("Request body exceeds maximum size") as Error & { code?: string };
          err.code = "PAYLOAD_TOO_LARGE";
          reject(err);
          return;
        }
        resolve(Buffer.concat(chunks).toString("utf8"));
      });
      req.on("error", reject);
    });
  }

  private sendJson(res: http.ServerResponse, status: number, body: unknown): void {
    if (res.writableEnded) return;
    const json = JSON.stringify(body);
    res.writeHead(status, {
      "content-type": "application/json; charset=utf-8",
      "content-length": Buffer.byteLength(json),
    });
    res.end(json);
  }

  async close(): Promise<void> {
    for (const ac of this.activeControllers) {
      ac.abort();
    }
    this.activeControllers.clear();
    const server = this.server;
    this.server = null;
    this.port = 0;
    if (!server) return;
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
    });
  }
}
