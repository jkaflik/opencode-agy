import crypto from "node:crypto";
import http, { type IncomingMessage, type ServerResponse } from "node:http";
import type { LanguageModelV3FunctionTool } from "@ai-sdk/provider";

export interface McpToolContentBlock {
  type: "text" | "image";
  text?: string;
  data?: string;
  mimeType?: string;
}

export interface McpToolResult {
  content: McpToolContentBlock[];
  isError?: boolean;
}

export interface IncomingBridgeToolCall {
  /** Unique call ID emitted to OpenCode as LanguageModelV3ToolCall.toolCallId. */
  toolCallId: string;
  /** Bare OpenCode tool name (already stripped of mcp_opencode_ prefix by agy). */
  toolName: string;
  /** Parsed arguments object. */
  args: Record<string, unknown>;
  /** JSON-encoded arguments string for AI SDK v3 tool-call. */
  inputJson: string;
}

interface DeferredToolCall {
  toolCallId: string;
  toolName: string;
  resolve: (result: McpToolResult) => void;
  reject: (err: Error) => void;
}

interface RouteState {
  tools: McpExposedTool[];
  onToolCall?: (call: IncomingBridgeToolCall) => void;
  pendingCalls: Map<string, DeferredToolCall>;
}

interface McpExposedTool {
  name: string;
  description: string;
  inputSchema: Record<string, unknown>;
  _meta: {
    "antigravity/alwaysLoad": true;
  };
}

function sanitizeSchemaMap(raw: unknown): Record<string, unknown> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const out: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(raw as Record<string, unknown>)) {
    out[key] = sanitizeSchemaNode(val);
  }
  return out;
}

function sanitizeSchemaNode(schema: unknown): unknown {
  if (!schema || typeof schema !== "object" || Array.isArray(schema)) {
    return schema;
  }

  const copy: Record<string, unknown> = { ...(schema as Record<string, unknown>) };
  delete copy.$schema;

  // Gemini rejects empty string (and null) elements in `enum`, as well as empty `enum` arrays.
  if (Array.isArray(copy.enum)) {
    const hadEmptyString = copy.enum.some((v) => v === "");
    const filtered = copy.enum.filter((v) => v !== "" && v !== null);
    if (filtered.length > 0) {
      copy.enum = filtered;
    } else {
      delete copy.enum;
    }
    if (hadEmptyString && copy.default === "") {
      delete copy.default;
    }
  }

  if (copy.const === "") {
    delete copy.const;
  }

  for (const mapKey of ["properties", "patternProperties", "$defs", "definitions", "dependentSchemas"] as const) {
    if (copy[mapKey] && typeof copy[mapKey] === "object" && !Array.isArray(copy[mapKey])) {
      copy[mapKey] = sanitizeSchemaMap(copy[mapKey]);
    }
  }

  if (Array.isArray(copy.items)) {
    copy.items = copy.items.map((item) => sanitizeSchemaNode(item));
  } else if (copy.items && typeof copy.items === "object") {
    copy.items = sanitizeSchemaNode(copy.items);
  }

  for (const arrKey of ["prefixItems", "anyOf", "oneOf", "allOf"] as const) {
    if (Array.isArray(copy[arrKey])) {
      copy[arrKey] = (copy[arrKey] as unknown[]).map((item) => sanitizeSchemaNode(item));
    }
  }

  if (copy.additionalProperties && typeof copy.additionalProperties === "object" && !Array.isArray(copy.additionalProperties)) {
    copy.additionalProperties = sanitizeSchemaNode(copy.additionalProperties);
  }

  for (const subKey of ["not", "if", "then", "else"] as const) {
    if (copy[subKey] && typeof copy[subKey] === "object" && !Array.isArray(copy[subKey])) {
      copy[subKey] = sanitizeSchemaNode(copy[subKey]);
    }
  }

  return copy;
}

export function sanitizeInputSchema(schema: unknown): Record<string, unknown> {
  if (schema && typeof schema === "object" && !Array.isArray(schema)) {
    const copy = sanitizeSchemaNode(schema) as Record<string, unknown>;
    if (!copy.type) {
      copy.type = "object";
    }
    if (copy.type === "object" && !copy.properties) {
      copy.properties = {};
    }
    return copy;
  }
  return { type: "object", properties: {} };
}

export function toMcpExposedTools(tools: readonly LanguageModelV3FunctionTool[]): McpExposedTool[] {
  return tools.map((tool) => ({
    name: tool.name,
    description: tool.description || `OpenCode tool: ${tool.name}`,
    inputSchema: sanitizeInputSchema(tool.inputSchema),
    _meta: {
      "antigravity/alwaysLoad": true,
    },
  }));
}

export class McpBridgeServer {
  private server: http.Server | null = null;
  private startPromise: Promise<number> | null = null;
  private port = 0;
  private readonly routes = new Map<string, RouteState>();
  private readonly progressHeartbeatMs: number;

  constructor(options?: { progressHeartbeatMs?: number }) {
    this.progressHeartbeatMs = options?.progressHeartbeatMs ?? 15_000;
  }

  async ensureStarted(): Promise<number> {
    if (this.server && this.port > 0) return this.port;
    if (this.startPromise) return this.startPromise;

    this.startPromise = new Promise<number>((resolve, reject) => {
      const server = http.createServer((req, res) => {
        void this.handleHttpRequest(req, res);
      });
      server.on("error", (err) => {
        this.startPromise = null;
        reject(err);
      });
      server.listen(0, "127.0.0.1", () => {
        const addr = server.address();
        if (!addr || typeof addr === "string") {
          reject(new Error("Failed to bind MCP bridge server to ephemeral port"));
          return;
        }
        this.server = server;
        this.port = addr.port;
        // Do not keep short-lived CLI processes (like `opencode run`) alive when idle
        server.unref();
        resolve(this.port);
      });
    });

    return this.startPromise;
  }

  async registerRoute(
    routeKey: string,
    tools: readonly LanguageModelV3FunctionTool[],
    onToolCall: (call: IncomingBridgeToolCall) => void,
  ): Promise<string> {
    const port = await this.ensureStarted();
    const existing = this.routes.get(routeKey);
    if (existing) {
      existing.tools = toMcpExposedTools(tools);
      existing.onToolCall = onToolCall;
    } else {
      this.routes.set(routeKey, {
        tools: toMcpExposedTools(tools),
        onToolCall,
        pendingCalls: new Map(),
      });
    }
    return `http://127.0.0.1:${port}/mcp/${encodeURIComponent(routeKey)}`;
  }

  updateTools(routeKey: string, tools: readonly LanguageModelV3FunctionTool[]): void {
    const route = this.routes.get(routeKey);
    if (route) {
      route.tools = toMcpExposedTools(tools);
    }
  }

  setToolCallHandler(
    routeKey: string,
    onToolCall: ((call: IncomingBridgeToolCall) => void) | undefined,
  ): void {
    const route = this.routes.get(routeKey);
    if (route) {
      route.onToolCall = onToolCall;
    }
  }

  hasPendingToolCall(routeKey: string, toolCallId: string): boolean {
    return this.routes.get(routeKey)?.pendingCalls.has(toolCallId) ?? false;
  }

  getPendingToolCallIds(routeKey: string): string[] {
    const route = this.routes.get(routeKey);
    return route ? [...route.pendingCalls.keys()] : [];
  }

  resolveToolCall(routeKey: string, toolCallId: string, result: McpToolResult): boolean {
    const route = this.routes.get(routeKey);
    const deferred = route?.pendingCalls.get(toolCallId);
    if (!deferred) return false;
    route!.pendingCalls.delete(toolCallId);
    deferred.resolve(result);
    return true;
  }

  rejectAllPending(routeKey: string, reason: Error): void {
    const route = this.routes.get(routeKey);
    if (!route) return;
    for (const [id, deferred] of route.pendingCalls) {
      route.pendingCalls.delete(id);
      deferred.reject(reason);
    }
  }

  unregisterRoute(routeKey: string, reason = new Error("MCP bridge route closed")): void {
    this.rejectAllPending(routeKey, reason);
    this.routes.delete(routeKey);
  }

  async dispose(): Promise<void> {
    const err = new Error("MCP bridge server disposed");
    for (const key of [...this.routes.keys()]) {
      this.unregisterRoute(key, err);
    }
    const server = this.server;
    this.server = null;
    this.port = 0;
    this.startPromise = null;
    if (server) {
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
      });
    }
  }

  private async handleHttpRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    const urlPath = (req.url || "/").split("?")[0] || "/";

    // Standard MCP Streamable HTTP methods
    if (req.method === "GET") {
      res.writeHead(405);
      res.end();
      return;
    }
    if (req.method === "DELETE") {
      res.writeHead(200);
      res.end();
      return;
    }
    if (req.method !== "POST") {
      res.writeHead(405);
      res.end();
      return;
    }

    const match = /^\/mcp\/([^/]+)$/.exec(urlPath);
    if (!match) {
      res.writeHead(404);
      res.end("Not Found");
      return;
    }

    const routeKey = decodeURIComponent(match[1]!);
    const route = this.routes.get(routeKey);
    if (!route) {
      res.writeHead(404);
      res.end("Unknown MCP session route");
      return;
    }

    const chunks: Buffer[] = [];
    let size = 0;
    for await (const chunk of req) {
      size += Buffer.byteLength(chunk);
      if (size > 16 * 1024 * 1024) {
        res.writeHead(413, { Connection: "close" });
        res.end();
        return;
      }
      chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
    }

    let msg: {
      jsonrpc?: string;
      id?: string | number | null;
      method?: string;
      params?: Record<string, unknown>;
    };
    try {
      msg = JSON.parse(Buffer.concat(chunks).toString("utf8"));
    } catch {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: "Parse error" },
        }),
      );
      return;
    }

    // Notifications (no id) -> 202 Accepted
    if (msg.id === undefined) {
      res.writeHead(202);
      res.end();
      return;
    }

    const sessionHeader = { "Mcp-Session-Id": routeKey };

    if (msg.method === "initialize") {
      const clientProto =
        typeof msg.params?.protocolVersion === "string"
          ? msg.params.protocolVersion
          : "2025-03-26";
      this.sendJsonRpcResult(res, msg.id, sessionHeader, {
        protocolVersion: clientProto,
        capabilities: {
          tools: { listChanged: true },
        },
        serverInfo: {
          name: "opencode-agy-bridge",
          version: "0.1.0",
        },
      });
      return;
    }

    if (msg.method === "ping") {
      this.sendJsonRpcResult(res, msg.id, sessionHeader, {});
      return;
    }

    if (msg.method === "tools/list") {
      this.sendJsonRpcResult(res, msg.id, sessionHeader, {
        tools: route.tools,
      });
      return;
    }

    if (msg.method === "tools/call") {
      await this.handleToolsCall(req, res, routeKey, route, msg.id, msg.params || {}, sessionHeader);
      return;
    }

    res.writeHead(200, { "Content-Type": "application/json", ...sessionHeader });
    res.end(
      JSON.stringify({
        jsonrpc: "2.0",
        id: msg.id,
        error: { code: -32601, message: `Method not found: ${msg.method ?? ""}` },
      }),
    );
  }

  private async handleToolsCall(
    req: IncomingMessage,
    res: ServerResponse,
    routeKey: string,
    route: RouteState,
    rpcId: string | number | null,
    params: Record<string, unknown>,
    sessionHeader: Record<string, string>,
  ): Promise<void> {
    const toolName = typeof params.name === "string" ? params.name : "";
    if (!route.tools.some((tool) => tool.name === toolName)) {
      res.writeHead(200, { "Content-Type": "application/json", ...sessionHeader });
      res.end(JSON.stringify({ jsonrpc: "2.0", id: rpcId, error: { code: -32602, message: "Unknown tool" } }));
      return;
    }
    const rawArgs =
      params.arguments && typeof params.arguments === "object" && !Array.isArray(params.arguments)
        ? (params.arguments as Record<string, unknown>)
        : {};
    const toolCallId = `call_${crypto.randomUUID().replace(/-/g, "").slice(0, 20)}`;
    const inputJson = JSON.stringify(rawArgs);

    const meta = params._meta as { progressToken?: string | number } | undefined;
    const accept = String(req.headers.accept || "");
    const useSseHeartbeat =
      this.progressHeartbeatMs > 0 &&
      accept.includes("text/event-stream") &&
      meta?.progressToken !== undefined;

    let heartbeatTimer: ReturnType<typeof setInterval> | null = null;
    let sseStarted = false;
    let progressCount = 0;

    const resultPromise = new Promise<McpToolResult>((resolve, reject) => {
      route.pendingCalls.set(toolCallId, {
        toolCallId,
        toolName,
        resolve,
        reject,
      });
    });

    // If agy aborts/drops the HTTP connection, clean up the deferred entry
    req.on("close", () => {
      if (heartbeatTimer) {
        clearInterval(heartbeatTimer);
        heartbeatTimer = null;
      }
      if (!res.writableEnded) {
        route.pendingCalls.delete(toolCallId);
      }
    });

    if (useSseHeartbeat) {
      heartbeatTimer = setInterval(() => {
        if (res.writableEnded || res.destroyed) {
          if (heartbeatTimer) clearInterval(heartbeatTimer);
          return;
        }
        if (!sseStarted) {
          sseStarted = true;
          res.writeHead(200, {
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            Connection: "keep-alive",
            ...sessionHeader,
          });
        }
        progressCount += 1;
        const notif = {
          jsonrpc: "2.0",
          method: "notifications/progress",
          params: {
            progressToken: meta!.progressToken,
            progress: progressCount,
            message: `Waiting for OpenCode tool "${toolName}"...`,
          },
        };
        res.write(`event: message\ndata: ${JSON.stringify(notif)}\n\n`);
      }, this.progressHeartbeatMs);
      heartbeatTimer.unref();
    }

    // Notify the active LanguageModelV3 turn so OpenCode immediately executes the tool
    if (route.onToolCall) {
      route.onToolCall({
        toolCallId,
        toolName,
        args: rawArgs,
        inputJson,
      });
    } else {
      route.pendingCalls.delete(toolCallId);
      if (heartbeatTimer) clearInterval(heartbeatTimer);
      this.sendJsonRpcResult(res, rpcId, sessionHeader, {
        content: [
          {
            type: "text",
            text: `OpenCode bridge has no active turn listener for tool "${toolName}".`,
          },
        ],
        isError: true,
      });
      return;
    }

    try {
      const toolResult = await resultPromise;
      if (heartbeatTimer) {
        clearInterval(heartbeatTimer);
        heartbeatTimer = null;
      }
      if (res.writableEnded || res.destroyed) return;

      const payload = {
        jsonrpc: "2.0",
        id: rpcId,
        result: {
          content:
            toolResult.content.length > 0
              ? toolResult.content
              : [{ type: "text", text: "" }],
          ...(toolResult.isError ? { isError: true } : {}),
        },
      };

      if (sseStarted) {
        res.write(`event: message\ndata: ${JSON.stringify(payload)}\n\n`);
        res.end();
      } else {
        res.writeHead(200, { "Content-Type": "application/json", ...sessionHeader });
        res.end(JSON.stringify(payload));
      }
    } catch (err) {
      if (heartbeatTimer) {
        clearInterval(heartbeatTimer);
        heartbeatTimer = null;
      }
      if (res.writableEnded || res.destroyed) return;

      const errorText = err instanceof Error ? err.message : String(err);
      const payload = {
        jsonrpc: "2.0",
        id: rpcId,
        result: {
          content: [{ type: "text", text: `Tool execution cancelled/failed: ${errorText}` }],
          isError: true,
        },
      };
      if (sseStarted) {
        res.write(`event: message\ndata: ${JSON.stringify(payload)}\n\n`);
        res.end();
      } else {
        res.writeHead(200, { "Content-Type": "application/json", ...sessionHeader });
        res.end(JSON.stringify(payload));
      }
    }
  }

  private sendJsonRpcResult(
    res: ServerResponse,
    id: string | number | null,
    extraHeaders: Record<string, string>,
    result: unknown,
  ): void {
    res.writeHead(200, { "Content-Type": "application/json", ...extraHeaders });
    res.end(JSON.stringify({ jsonrpc: "2.0", id, result }));
  }
}
