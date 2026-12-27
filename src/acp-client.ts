import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface, type Interface as ReadlineInterface } from "node:readline";
import { ensureBridgeAgent, ensureImageBridgeAgent, resolveAgyBinary } from "./agent-setup.ts";
import {
  BRIDGE_AGENT_NAME,
  IMAGE_BRIDGE_AGENT_NAME,
  MCP_TOOL_PREFIX,
  type AcpPromptResult,
  type AcpSessionNewResult,
} from "./types.ts";

export interface AcpClientOptions {
  agyPath?: string;
  agentName?: string;
  agentsDir?: string;
  processPerSession?: boolean;
  /** Working directory for spawning the `agy acp` process itself (individual sessions pass their own cwd). */
  spawnCwd?: string;
  /** Optional predicate controlling which ACP tool permission requests are auto-approved (default: only mcp_opencode_*). */
  allowTool?: (toolName: string) => boolean;
}

export interface AcpMcpHttpServer {
  type: "http";
  name: string;
  url: string;
  headers: Array<{ name: string; value: string }>;
}

export interface AcpContentBlock {
  type: "text" | "image";
  text?: string;
  data?: string;
  mimeType?: string;
}

export interface AcpSessionUpdate {
  sessionUpdate: string;
  [key: string]: unknown;
}

interface PendingRpc {
  method: string;
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
}

type UpdateListener = (update: AcpSessionUpdate) => void;

export class AcpClient {
  private readonly options: AcpClientOptions;
  private proc: ChildProcessWithoutNullStreams | null = null;
  private rl: ReadlineInterface | null = null;
  private startPromise: Promise<void> | null = null;
  private nextId = 1;
  private readonly pending = new Map<number, PendingRpc>();
  private readonly updateListeners = new Map<string, Set<UpdateListener>>();
  private readonly stderrTail: string[] = [];
  private disposed = false;

  constructor(options: AcpClientOptions = {}) {
    this.options = options;
  }

  isRunning(): boolean {
    return this.proc !== null && this.proc.exitCode === null && !this.proc.killed;
  }

  onSessionUpdate(sessionId: string, listener: UpdateListener): () => void {
    let set = this.updateListeners.get(sessionId);
    if (!set) {
      set = new Set();
      this.updateListeners.set(sessionId, set);
    }
    set.add(listener);
    return () => {
      set?.delete(listener);
      if (set && set.size === 0) {
        this.updateListeners.delete(sessionId);
      }
    };
  }

  async ensureStarted(): Promise<void> {
    if (this.disposed) {
      throw new Error("AcpClient has been disposed");
    }
    if (this.isRunning() && !this.startPromise) {
      return;
    }
    if (this.startPromise) {
      return this.startPromise;
    }

    this.startPromise = this.spawnAndInitialize().finally(() => {
      this.startPromise = null;
    });
    return this.startPromise;
  }

  private async spawnAndInitialize(): Promise<void> {
    const agentName = this.options.agentName || BRIDGE_AGENT_NAME;
    if (agentName === IMAGE_BRIDGE_AGENT_NAME) {
      ensureImageBridgeAgent({
        agentName,
        agentsDir: this.options.agentsDir,
      });
    } else {
      ensureBridgeAgent({
        agentName,
        agentsDir: this.options.agentsDir,
      });
    }

    const agyBin = resolveAgyBinary(this.options.agyPath);
    const args = [
      "acp",
      "--agent",
      agentName,
      "--include-default-customizations=false",
    ];
    if (this.options.processPerSession) {
      args.push("--process-per-session");
    }

    const proc = spawn(agyBin, args, {
      cwd: this.options.spawnCwd || process.cwd(),
      stdio: ["pipe", "pipe", "pipe"],
      detached: false,
    });

    this.proc = proc;
    this.stderrTail.length = 0;

    proc.stderr.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8");
      for (const line of text.split(/\r?\n/)) {
        if (!line.trim()) continue;
        this.stderrTail.push(line);
        if (this.stderrTail.length > 40) {
          this.stderrTail.shift();
        }
      }
    });

    const rl = createInterface({ input: proc.stdout });
    this.rl = rl;
    rl.on("line", (line) => this.handleLine(line));

    proc.on("error", (err) => {
      const wrapped =
        (err as NodeJS.ErrnoException).code === "ENOENT"
          ? new Error(
              `Antigravity CLI ("${agyBin}") not found. Install agy or set OPENCODE_AGY_PATH.`,
            )
          : err;
      this.handleProcessExit(wrapped);
    });

    proc.on("exit", (code, signal) => {
      const tail = this.stderrTail.slice(-6).join("\n");
      const reason = new Error(
        `agy acp exited unexpectedly (code=${code ?? "null"}, signal=${signal ?? "null"})${
          tail ? `\n${tail}` : ""
        }`,
      );
      this.handleProcessExit(reason);
    });

    await this.request("initialize", {
      protocolVersion: 1,
      clientCapabilities: {
        fs: { readTextFile: false, writeTextFile: false },
        terminal: false,
      },
      clientInfo: {
        name: "opencode-agy",
        version: "0.1.0",
      },
    });
  }

  private handleProcessExit(reason: Error): void {
    if (this.rl) {
      this.rl.close();
      this.rl = null;
    }
    this.proc = null;

    for (const [id, entry] of this.pending) {
      this.pending.delete(id);
      entry.reject(reason);
    }
  }

  private handleLine(line: string): void {
    const trimmed = line.trim();
    if (!trimmed) return;

    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(trimmed) as Record<string, unknown>;
    } catch {
      return;
    }

    // Response to one of our outgoing JSON-RPC requests
    if (msg.id !== undefined && msg.method === undefined) {
      const id = Number(msg.id);
      const entry = this.pending.get(id);
      if (!entry) return;
      this.pending.delete(id);
      if (msg.error) {
        const errObj = msg.error as { code?: number; message?: string };
        entry.reject(
          new Error(
            `ACP ${entry.method} failed (${errObj.code ?? "error"}): ${
              errObj.message ?? JSON.stringify(msg.error)
            }`,
          ),
        );
      } else {
        entry.resolve(msg.result);
      }
      return;
    }

    // Server-initiated request (e.g., session/request_permission)
    if (msg.id !== undefined && typeof msg.method === "string") {
      this.handleServerRequest(msg.id, msg.method, msg.params as Record<string, unknown> | undefined);
      return;
    }

    // Server notification (e.g., session/update)
    if (msg.method === "session/update" && msg.params && typeof msg.params === "object") {
      const params = msg.params as { sessionId?: string; update?: AcpSessionUpdate };
      if (params.sessionId && params.update) {
        const listeners = this.updateListeners.get(params.sessionId);
        if (listeners) {
          for (const listener of listeners) {
            try {
              listener(params.update);
            } catch {
              // Listener errors should not break the RPC loop
            }
          }
        }
      }
    }
  }

  private handleServerRequest(
    id: unknown,
    method: string,
    params?: Record<string, unknown>,
  ): void {
    if (method === "session/request_permission") {
      const toolCall = params?.toolCall as
        | { name?: string; title?: string }
        | undefined;
      const options = (params?.options as Array<{ optionId: string; kind?: string }>) || [];
      const toolName = String(toolCall?.name || "");

      // Fail-closed guard: ONLY approve explicitly permitted tools (default: OpenCode MCP bridge tools).
      const isAllowed = this.options.allowTool
        ? this.options.allowTool(toolName)
        : toolName.startsWith(MCP_TOOL_PREFIX);
      const allowOpt = options.find(
        (o) => o.kind === "allow_once" || o.kind === "allow_always" || o.optionId === "allow",
      );
      const rejectOpt = options.find(
        (o) => o.kind === "reject_once" || o.kind === "reject_always" || o.optionId === "deny",
      );

      const selected = isAllowed ? allowOpt ?? options[0] : rejectOpt ?? options[0];
      this.sendRaw({
        jsonrpc: "2.0",
        id,
        result: {
          outcome: selected
            ? { outcome: "selected", optionId: selected.optionId }
            : { outcome: "cancelled" },
        },
      });
      return;
    }

    this.sendRaw({
      jsonrpc: "2.0",
      id,
      error: {
        code: -32601,
        message: `Unsupported client RPC method: ${method}`,
      },
    });
  }

  private sendRaw(payload: Record<string, unknown>): void {
    if (!this.proc || !this.proc.stdin.writable) {
      throw new Error("agy acp stdin is not writable");
    }
    this.proc.stdin.write(`${JSON.stringify(payload)}\n`);
  }

  async request<T = unknown>(method: string, params: Record<string, unknown>): Promise<T> {
    if (method !== "initialize") {
      await this.ensureStarted();
    }
    if (!this.proc || !this.proc.stdin.writable) {
      throw new Error(`Cannot send ACP request "${method}": process not running`);
    }

    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        method,
        resolve: (val) => resolve(val as T),
        reject,
      });
      try {
        this.sendRaw({ jsonrpc: "2.0", id, method, params });
      } catch (err) {
        this.pending.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  notify(method: string, params: Record<string, unknown>): void {
    if (!this.proc || !this.proc.stdin.writable) return;
    try {
      this.sendRaw({ jsonrpc: "2.0", method, params });
    } catch {
      // Ignore notification write errors on teardown
    }
  }

  async newSession(params: {
    cwd: string;
    mcpServers: AcpMcpHttpServer[];
    systemPromptAppend?: string;
  }): Promise<AcpSessionNewResult> {
    const reqParams: Record<string, unknown> = {
      cwd: params.cwd,
      mcpServers: params.mcpServers,
    };
    if (params.systemPromptAppend && params.systemPromptAppend.trim().length > 0) {
      reqParams._meta = {
        antigravity: {
          systemPrompt: {
            append: params.systemPromptAppend,
          },
        },
      };
    }
    return this.request<AcpSessionNewResult>("session/new", reqParams);
  }

  async setModel(sessionId: string, modelId: string): Promise<void> {
    await this.request("session/set_model", { sessionId, modelId });
  }

  async setConfigOption(sessionId: string, configId: string, value: string): Promise<void> {
    await this.request("session/set_config_option", { sessionId, configId, value });
  }

  async prompt(sessionId: string, prompt: AcpContentBlock[]): Promise<AcpPromptResult> {
    return this.request<AcpPromptResult>("session/prompt", { sessionId, prompt });
  }

  cancel(sessionId: string): void {
    this.notify("session/cancel", { sessionId });
  }

  async closeSession(sessionId: string): Promise<void> {
    this.updateListeners.delete(sessionId);
    if (!this.isRunning()) return;
    try {
      await this.request("session/close", { sessionId });
    } catch {
      // Session may already be closed
    }
  }

  async stopProcess(): Promise<void> {
    const proc = this.proc;
    if (!proc) return;

    this.handleProcessExit(new Error("agy acp stopped"));

    try {
      proc.stdin.end();
    } catch {
      // ignore
    }

    if (proc.exitCode === null && !proc.killed) {
      proc.kill("SIGTERM");
      await new Promise<void>((resolve) => {
        const timer = setTimeout(() => {
          if (proc.exitCode === null) {
            try {
              proc.kill("SIGKILL");
            } catch {
              // ignore
            }
          }
          resolve();
        }, 1500);
        timer.unref();
        proc.once("exit", () => {
          clearTimeout(timer);
          resolve();
        });
      });
    }
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    this.updateListeners.clear();
    await this.stopProcess();
  }
}
