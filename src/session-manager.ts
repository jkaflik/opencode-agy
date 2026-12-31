import crypto from "node:crypto";
import type {
  LanguageModelV3CallOptions,
  LanguageModelV3FunctionTool,
  LanguageModelV3Message,
  LanguageModelV3ToolResultPart,
} from "@ai-sdk/provider";
import { AcpClient, type AcpSessionUpdate } from "./acp-client.ts";
import {
  McpBridgeServer,
  type IncomingBridgeToolCall,
  type McpToolContentBlock,
  type McpToolResult,
} from "./mcp-bridge.ts";
import { ModelCatalog } from "./model-catalog.ts";
import {
  SYSTEM_UPDATE_PREFIX,
  buildActiveAgentModeNotice,
  buildHistoryReplayBlocks,
  buildSystemPromptAppend,
  convertToolResultOutput,
  digestMessage,
  extractSystemAndMessages,
  hashTools,
  sha256Short,
  userMessageToAcpBlocks,
} from "./prompt-converter.ts";
import {
  MCP_SERVER_NAME,
  type AcpPromptResult,
  type AcpUsage,
  type AgyProviderOptions,
} from "./types.ts";

export interface TurnSink {
  onThought(delta: string): void;
  onText(delta: string): void;
  onUsage(usage: AcpUsage): void;
  onToolCall(call: IncomingBridgeToolCall): void;
  onFinish(stopReason: string, usage?: AcpUsage): void;
  onError(err: Error): void;
}

type BufferedEvent =
  | { kind: "thought"; delta: string }
  | { kind: "text"; delta: string }
  | { kind: "usage"; usage: AcpUsage }
  | { kind: "tool_call"; call: IncomingBridgeToolCall }
  | { kind: "finish"; stopReason: string; usage?: AcpUsage }
  | { kind: "error"; err: Error };

interface CumulativeUsageSnapshot {
  inputTokens: number;
  outputTokens: number;
  cachedReadTokens: number;
  cachedWriteTokens: number;
  thoughtTokens: number;
}

function emptyUsageSnapshot(): CumulativeUsageSnapshot {
  return {
    inputTokens: 0,
    outputTokens: 0,
    cachedReadTokens: 0,
    cachedWriteTokens: 0,
    thoughtTokens: 0,
  };
}

/**
 * Antigravity's `turnUsage` is cumulative across all internal LLM calls inside a single
 * ACP `session/prompt`, and its `inputTokens` field holds non-cached input tokens (separate
 * from `cachedReadTokens` / `cachedWriteTokens`). Convert each snapshot into an exact
 * per-step delta so OpenCode measures real context window occupancy instead of summing
 * every tool step together.
 */
export function computeStepUsageDelta(
  prev: CumulativeUsageSnapshot,
  raw?: AcpUsage,
): { delta?: AcpUsage; next: CumulativeUsageSnapshot } {
  if (!raw) return { next: prev };

  const curInput = Math.max(prev.inputTokens, raw.inputTokens ?? prev.inputTokens);
  const curOutput = Math.max(prev.outputTokens, raw.outputTokens ?? prev.outputTokens);
  const curCacheRead = Math.max(prev.cachedReadTokens, raw.cachedReadTokens ?? prev.cachedReadTokens);
  const curCacheWrite = Math.max(prev.cachedWriteTokens, raw.cachedWriteTokens ?? prev.cachedWriteTokens);
  const curThought = Math.max(prev.thoughtTokens, raw.thoughtTokens ?? prev.thoughtTokens);

  const deltaNoCache = curInput - prev.inputTokens;
  const deltaOutput = curOutput - prev.outputTokens;
  const deltaCacheRead = curCacheRead - prev.cachedReadTokens;
  const deltaCacheWrite = curCacheWrite - prev.cachedWriteTokens;
  const deltaThought = curThought - prev.thoughtTokens;

  const next: CumulativeUsageSnapshot = {
    inputTokens: curInput,
    outputTokens: curOutput,
    cachedReadTokens: curCacheRead,
    cachedWriteTokens: curCacheWrite,
    thoughtTokens: curThought,
  };

  const totalInput = deltaNoCache + deltaCacheRead + deltaCacheWrite;
  if (totalInput === 0 && deltaOutput === 0 && deltaThought === 0) {
    return { next };
  }

  return {
    next,
    delta: {
      inputTokens: totalInput,
      cachedReadTokens: deltaCacheRead,
      cachedWriteTokens: deltaCacheWrite,
      outputTokens: deltaOutput,
      thoughtTokens: deltaThought,
      totalTokens: totalInput + deltaOutput,
    },
  };
}

export interface MidTurnToolContinuation {
  matchingResults: LanguageModelV3ToolResultPart[];
  trailingUserMessages: LanguageModelV3Message[];
  lastTrailingUserIndex: number;
}

/**
 * Extracts pending MCP tool results from the tail of OpenCode's message list along
 * with any trailing `user` messages OpenCode injected AFTER those tool results
 * (e.g. `<background-result>` synthetic notifications from background shells/images/subagents,
 * or mid-turn user steering messages).
 */
export function extractMidTurnToolContinuation(
  messages: readonly LanguageModelV3Message[],
  pendingIds: readonly string[],
): MidTurnToolContinuation {
  if (pendingIds.length === 0) {
    return { matchingResults: [], trailingUserMessages: [], lastTrailingUserIndex: -1 };
  }

  const wanted = new Set(pendingIds);
  const matched: LanguageModelV3ToolResultPart[] = [];
  let highestMatchedToolIndex = -1;

  for (let i = messages.length - 1; i >= 0; i--) {
    const msg = messages[i]!;
    if (msg.role === "tool") {
      for (const part of msg.content) {
        if (part.type === "tool-result" && wanted.has(part.toolCallId)) {
          matched.push(part);
          wanted.delete(part.toolCallId);
          if (highestMatchedToolIndex === -1) {
            highestMatchedToolIndex = i;
          }
        }
      }
    } else if (msg.role === "user" && matched.length === 0) {
      // Allow trailing synthetic/user notifications after the tool result(s)
      continue;
    } else {
      break;
    }
  }

  if (matched.length === 0 || highestMatchedToolIndex === -1) {
    return { matchingResults: [], trailingUserMessages: [], lastTrailingUserIndex: -1 };
  }

  const trailingUserMessages: LanguageModelV3Message[] = [];
  let lastTrailingUserIndex = -1;
  for (let i = highestMatchedToolIndex + 1; i < messages.length; i++) {
    const msg = messages[i]!;
    if (msg.role === "user") {
      trailingUserMessages.push(msg);
      lastTrailingUserIndex = i;
    }
  }

  // Preserve chronological order for multi-tool batches
  matched.reverse();

  return {
    matchingResults: matched,
    trailingUserMessages,
    lastTrailingUserIndex,
  };
}

/**
 * Appends trailing mid-turn OpenCode user/synthetic messages to a resolved MCP tool result
 * so the live ACP session sees background shell/image completions and mid-turn steering
 * immediately without resetting the ACP session or losing prompt cache.
 */
export function appendTrailingUserMessagesToToolResult(
  result: McpToolResult,
  trailingUsers: readonly LanguageModelV3Message[],
): McpToolResult {
  if (trailingUsers.length === 0) return result;

  const extraBlocks: McpToolContentBlock[] = [
    {
      type: "text",
      text: "\n\n[OpenCode message(s) received while executing this tool — read and act on them immediately]\n",
    },
  ];

  for (let i = 0; i < trailingUsers.length; i++) {
    if (i > 0) {
      extraBlocks.push({ type: "text", text: "\n---\n" });
    }
    const acpBlocks = userMessageToAcpBlocks(trailingUsers[i]!);
    for (const block of acpBlocks) {
      if (block.type === "text" && block.text !== undefined) {
        extraBlocks.push({ type: "text", text: block.text });
      } else if (block.type === "image" && block.data && block.mimeType) {
        extraBlocks.push({
          type: "image",
          data: block.data,
          mimeType: block.mimeType,
        });
      }
    }
  }

  return {
    ...result,
    content: [...result.content, ...extraBlocks],
  };
}

/**
 * Antigravity CLI sometimes surfaces upstream Gemini/Claude transport errors as a plain
 * `agent_message_chunk` starting with `⚠ <STATUS> (code <HTTP>): ...` and then resolves
 * `session/prompt` with `end_turn` and zero token usage. Recognize those before treating
 * them as normal assistant text so callers receive a real error (and gateway can fall back).
 */
const INLINE_ACP_ERROR_RE =
  /^\s*⚠\s+(?:[A-Z][A-Z0-9_]*\s*\(code\s+\d{3}\)|(?:INVALID_ARGUMENT|RESOURCE_EXHAUSTED|UNAUTHENTICATED|PERMISSION_DENIED|UNAVAILABLE|INTERNAL|DEADLINE_EXCEEDED|FAILED_PRECONDITION|ABORTED|OUT_OF_RANGE|UNKNOWN)\s*:)/;

export function detectAgyInlineError(text: string): string | null {
  if (!INLINE_ACP_ERROR_RE.test(text)) return null;
  return text.trim().replace(/^⚠\s*/, "");
}

interface BridgedSession {
  openCodeSessionId: string;
  ephemeral: boolean;
  routeKey: string;
  acpSessionId: string;
  cwd: string;
  systemHash: string;
  toolsHash: string;
  currentAcpModelId: string;
  currentAgent: string;
  unsubscribeUpdates: () => void;
  lastActivityAt: number;

  /** Tracks messages already present inside the live ACP session for warm follow-up detection. */
  pendingNonSystemLen: number;
  pendingLastUserIndex: number;
  pendingLastUserDigest: string;
  lastSyncedNonSystemLen: number;
  lastSyncedUserIndex: number;
  lastSyncedUserDigest: string;

  /** High-water mark of cumulative `turnUsage` already emitted within the active ACP prompt. */
  reportedTurnUsage: CumulativeUsageSnapshot;
  /** Whether the active ACP prompt has emitted any real assistant thought, text, or tool call. */
  promptHasContent: boolean;
  /** Non-null when `agy acp` emitted an inline `⚠ ...` backend error instead of assistant output. */
  promptInlineError: Error | null;

  /** Currently running ACP session/prompt promise (spans across suspended MCP tool turns!). */
  activePrompt: Promise<void> | null;
  /** Currently attached OpenCode doStream() consumer (one per OpenCode model step). */
  activeTurn: TurnSink | null;
  /** Events emitted between OpenCode doStream() turns, flushed as soon as the next turn attaches. */
  bufferedEvents: BufferedEvent[];
}

export class SessionManager {
  readonly acpClient: AcpClient;
  readonly mcpBridge: McpBridgeServer;
  readonly catalog: ModelCatalog;

  private readonly options: Required<
    Pick<
      AgyProviderOptions,
      "sessionIdleTimeoutMs" | "processIdleTimeoutMs" | "maxSessions"
    >
  > &
    AgyProviderOptions;
  private readonly sessions = new Map<string, BridgedSession>();
  private readonly onCatalogChanged?: () => void;
  private cleanupTimer: ReturnType<typeof setInterval> | null = null;
  private lastProcessActivityAt = Date.now();
  private disposed = false;

  constructor(
    options: AgyProviderOptions = {},
    hooks?: { onCatalogChanged?: () => void },
  ) {
    this.options = {
      ...options,
      sessionIdleTimeoutMs: options.sessionIdleTimeoutMs ?? 20 * 60 * 1000,
      processIdleTimeoutMs: options.processIdleTimeoutMs ?? 10 * 60 * 1000,
      maxSessions: options.maxSessions ?? 12,
    };
    this.onCatalogChanged = hooks?.onCatalogChanged;
    this.acpClient = new AcpClient({
      agyPath: options.agyPath,
      agentName: options.agentName,
      agentsDir: options.agentsDir,
      processPerSession: options.processPerSession,
      spawnCwd: options.cwd,
    });
    this.mcpBridge = new McpBridgeServer({
      progressHeartbeatMs: options.progressHeartbeatMs,
    });
    this.catalog = new ModelCatalog();

    this.startCleanupLoop();
  }

  hasSession(openCodeSessionId: string): boolean {
    return this.sessions.has(openCodeSessionId);
  }

  private startCleanupLoop(): void {
    this.cleanupTimer = setInterval(() => {
      void this.sweepIdle();
    }, 60_000);
    this.cleanupTimer.unref();
  }

  private async sweepIdle(): Promise<void> {
    if (this.disposed) return;
    const now = Date.now();

    for (const [key, session] of this.sessions) {
      if (session.activePrompt || session.activeTurn) continue;
      if (now - session.lastActivityAt > this.options.sessionIdleTimeoutMs) {
        await this.closeBridgedSession(key);
      }
    }

    if (
      this.options.processIdleTimeoutMs > 0 &&
      this.sessions.size === 0 &&
      this.acpClient.isRunning() &&
      now - this.lastProcessActivityAt > this.options.processIdleTimeoutMs
    ) {
      await this.acpClient.stopProcess();
    }
  }

  async refreshModels(): Promise<boolean> {
    await this.acpClient.ensureStarted();
    const res = await this.acpClient.newSession({
      cwd: this.options.cwd || process.cwd(),
      mcpServers: [],
    });
    const changed = this.catalog.updateFromSessionNew(res);
    await this.acpClient.closeSession(res.sessionId);
    this.lastProcessActivityAt = Date.now();
    if (changed) {
      this.onCatalogChanged?.();
    }
    return changed;
  }

  /**
   * Executes one OpenCode `LanguageModelV3.doStream()` step, either:
   *  1. Continuing a suspended MCP tool call inside an active ACP `session/prompt`,
   *  2. Sending a warm follow-up user turn on an existing ACP session, or
   *  3. Creating a fresh ACP session (with history replay if mid-conversation).
   */
  async executeTurn(
    modelId: string,
    callOptions: LanguageModelV3CallOptions,
    sink: TurnSink,
  ): Promise<() => void> {
    const headers = callOptions.headers || {};
    const rawSessionId =
      headers["x-opencode-session-id"] ||
      headers["X-OpenCode-Session-Id"] ||
      `ephemeral-${crypto.randomUUID()}`;
    const requestKind = (
      headers["x-opencode-request-kind"] ||
      headers["X-OpenCode-Request-Kind"] ||
      "primary"
    ).toLowerCase();
    const isAuxiliary = requestKind !== "primary";
    // Auxiliary requests (compaction, title, generate) share x-opencode-session-id with the
    // primary agent loop, so they MUST run in isolated ephemeral ACP sessions with no tools.
    const openCodeSessionId = isAuxiliary
      ? `aux:${requestKind}:${rawSessionId}:${crypto.randomUUID().slice(0, 8)}`
      : rawSessionId;
    const variant = headers["x-opencode-variant"] || headers["X-OpenCode-Variant"] || undefined;
    const currentAgent = (
      headers["x-opencode-agent"] ||
      headers["X-OpenCode-Agent"] ||
      ""
    ).trim();
    const targetAcpModelId =
      requestKind === "title"
        ? this.catalog.resolveTitleAcpModelId(modelId)
        : this.catalog.resolveAcpModelId(modelId, variant);

    const functionTools: LanguageModelV3FunctionTool[] = isAuxiliary
      ? []
      : (callOptions.tools || []).filter(
          (t): t is LanguageModelV3FunctionTool => t.type === "function",
        );
    const { systemText, nonSystemMessages } = extractSystemAndMessages(callOptions.prompt);
    const systemPromptAppend = buildSystemPromptAppend(systemText, functionTools, {
      isAuxiliary,
      currentAgent: isAuxiliary ? undefined : currentAgent || undefined,
    });
    const systemHash = sha256Short(systemPromptAppend);
    const toolsHash = hashTools(functionTools);
    const cwd = this.options.cwd || process.cwd();

    this.lastProcessActivityAt = Date.now();

    const existing = this.sessions.get(openCodeSessionId);

    // ------------------------------------------------------------------
    // PATH 1: Continue suspended MCP tool call(s) on the live ACP session
    // ------------------------------------------------------------------
    if (existing && existing.activePrompt) {
      const pendingIds = this.mcpBridge.getPendingToolCallIds(existing.routeKey);
      const continuation = extractMidTurnToolContinuation(nonSystemMessages, pendingIds);

      if (continuation.matchingResults.length > 0) {
        existing.lastActivityAt = Date.now();
        existing.pendingNonSystemLen = nonSystemMessages.length;
        if (continuation.lastTrailingUserIndex >= 0) {
          existing.pendingLastUserIndex = continuation.lastTrailingUserIndex;
          existing.pendingLastUserDigest = digestMessage(
            nonSystemMessages[continuation.lastTrailingUserIndex]!,
          );
        }
        this.attachTurn(existing, sink);

        const lastIdx = continuation.matchingResults.length - 1;
        for (let i = 0; i < continuation.matchingResults.length; i++) {
          const part = continuation.matchingResults[i]!;
          let mcpResult = convertToolResultOutput(part.output);
          if (i === lastIdx && continuation.trailingUserMessages.length > 0) {
            mcpResult = appendTrailingUserMessagesToToolResult(
              mcpResult,
              continuation.trailingUserMessages,
            );
          }
          this.mcpBridge.resolveToolCall(
            existing.routeKey,
            part.toolCallId,
            mcpResult,
          );
        }

        return this.makeAbortHandler(existing, sink);
      }

      // If there's an active prompt with no matching tool results, abort/reset it cleanly
      await this.closeBridgedSession(openCodeSessionId);
    }

    // ------------------------------------------------------------------
    // PATH 2: Warm follow-up user message(s) on an existing idle ACP session
    // (supports multiple trailing user messages, e.g. system instruction updates + user prompt)
    // ------------------------------------------------------------------
    const current = this.sessions.get(openCodeSessionId);
    const trailingNewMessages =
      current !== undefined && nonSystemMessages.length > current.lastSyncedNonSystemLen
        ? nonSystemMessages.slice(current.lastSyncedNonSystemLen)
        : [];
    const canReuseWarm =
      current !== undefined &&
      this.acpClient.isRunning() &&
      current.activePrompt === null &&
      current.systemHash === systemHash &&
      current.toolsHash === toolsHash &&
      trailingNewMessages.length > 0 &&
      trailingNewMessages.every((m) => m.role === "user") &&
      current.lastSyncedUserIndex >= 0 &&
      current.lastSyncedUserIndex < nonSystemMessages.length &&
      digestMessage(nonSystemMessages[current.lastSyncedUserIndex]!) ===
        current.lastSyncedUserDigest;

    if (canReuseWarm && current) {
      current.lastActivityAt = Date.now();
      if (current.currentAcpModelId !== targetAcpModelId) {
        await this.acpClient.setModel(current.acpSessionId, targetAcpModelId);
        current.currentAcpModelId = targetAcpModelId;
      }

      const blocks = trailingNewMessages.flatMap((m) => userMessageToAcpBlocks(m));
      const agentChanged =
        !isAuxiliary &&
        Boolean(currentAgent) &&
        Boolean(current.currentAgent) &&
        currentAgent !== current.currentAgent;
      const hasSystemUpdateBlock = blocks.some(
        (b) => b.type === "text" && typeof b.text === "string" && b.text.includes(SYSTEM_UPDATE_PREFIX),
      );
      if (agentChanged && !hasSystemUpdateBlock) {
        const modeNotice = buildActiveAgentModeNotice(currentAgent);
        if (modeNotice) {
          blocks.unshift({ type: "text", text: modeNotice });
        }
      }
      if (currentAgent) {
        current.currentAgent = currentAgent;
      }

      const lastMsg = nonSystemMessages[nonSystemMessages.length - 1]!;
      this.attachTurn(current, sink);
      this.startAcpPrompt(
        current,
        blocks,
        nonSystemMessages.length,
        nonSystemMessages.length - 1,
        digestMessage(lastMsg),
      );
      return this.makeAbortHandler(current, sink);
    }

    // ------------------------------------------------------------------
    // PATH 3: Fresh ACP session (initial turn, tool/system change, cross-model handoff, or restart recovery)
    // ------------------------------------------------------------------
    if (current) {
      await this.closeBridgedSession(openCodeSessionId);
    }

    await this.evictIfAtCapacity();

    const session = await this.createBridgedSession({
      openCodeSessionId,
      ephemeral: isAuxiliary,
      cwd,
      functionTools,
      systemPromptAppend,
      systemHash,
      toolsHash,
      targetAcpModelId,
      currentAgent,
    });

    const blocks = buildHistoryReplayBlocks(nonSystemMessages, {
      isAuxiliary,
      currentAgent: isAuxiliary ? undefined : currentAgent || undefined,
    });
    let lastUserIndex = -1;
    let lastUserDigest = "";
    for (let i = nonSystemMessages.length - 1; i >= 0; i--) {
      if (nonSystemMessages[i]!.role === "user") {
        lastUserIndex = i;
        lastUserDigest = digestMessage(nonSystemMessages[i]!);
        break;
      }
    }

    this.attachTurn(session, sink);
    this.startAcpPrompt(
      session,
      blocks,
      nonSystemMessages.length,
      lastUserIndex,
      lastUserDigest,
    );
    return this.makeAbortHandler(session, sink);
  }

  private async createBridgedSession(params: {
    openCodeSessionId: string;
    ephemeral: boolean;
    cwd: string;
    functionTools: LanguageModelV3FunctionTool[];
    systemPromptAppend: string;
    systemHash: string;
    toolsHash: string;
    targetAcpModelId: string;
    currentAgent: string;
  }): Promise<BridgedSession> {
    const routeKey = `${params.openCodeSessionId}-${crypto.randomUUID().slice(0, 8)}`;

    // Placeholder session reference so MCP callback can dispatch immediately
    let sessionRef: BridgedSession | null = null;

    const mcpUrl = await this.mcpBridge.registerRoute(
      routeKey,
      params.functionTools,
      (call) => {
        if (!sessionRef) return;
        sessionRef.promptHasContent = true;
        this.emitToSession(sessionRef, { kind: "tool_call", call });
      },
    );

    let sessionRes;
    try {
      sessionRes = await this.acpClient.newSession({
        cwd: params.cwd,
        mcpServers:
          params.functionTools.length > 0
            ? [
                {
                  type: "http",
                  name: MCP_SERVER_NAME,
                  url: mcpUrl,
                  headers: [],
                },
              ]
            : [],
        systemPromptAppend: params.systemPromptAppend,
      });
    } catch (err) {
      this.mcpBridge.unregisterRoute(routeKey);
      throw err;
    }

    const catalogChanged = this.catalog.updateFromSessionNew(sessionRes);
    if (catalogChanged) {
      this.onCatalogChanged?.();
    }

    const currentModelId = sessionRes.models?.currentModelId || "";
    if (params.targetAcpModelId && params.targetAcpModelId !== currentModelId) {
      await this.acpClient.setModel(sessionRes.sessionId, params.targetAcpModelId);
    }

    const session: BridgedSession = {
      openCodeSessionId: params.openCodeSessionId,
      ephemeral: params.ephemeral,
      routeKey,
      acpSessionId: sessionRes.sessionId,
      cwd: params.cwd,
      systemHash: params.systemHash,
      toolsHash: params.toolsHash,
      currentAcpModelId: params.targetAcpModelId || currentModelId,
      currentAgent: params.currentAgent,
      unsubscribeUpdates: () => {},
      lastActivityAt: Date.now(),
      pendingNonSystemLen: 0,
      pendingLastUserIndex: -1,
      pendingLastUserDigest: "",
      lastSyncedNonSystemLen: 0,
      lastSyncedUserIndex: -1,
      lastSyncedUserDigest: "",
      reportedTurnUsage: emptyUsageSnapshot(),
      promptHasContent: false,
      promptInlineError: null,
      activePrompt: null,
      activeTurn: null,
      bufferedEvents: [],
    };
    sessionRef = session;

    session.unsubscribeUpdates = this.acpClient.onSessionUpdate(
      session.acpSessionId,
      (update) => this.handleSessionUpdate(session, update),
    );

    this.sessions.set(params.openCodeSessionId, session);
    return session;
  }

  private handleSessionUpdate(session: BridgedSession, update: AcpSessionUpdate): void {
    session.lastActivityAt = Date.now();
    this.lastProcessActivityAt = Date.now();

    if (update.sessionUpdate === "agent_message_chunk") {
      const content = update.content as { type?: string; text?: string } | undefined;
      if (content?.type === "text" && typeof content.text === "string" && content.text.length > 0) {
        if (session.promptInlineError) {
          return;
        }
        if (
          !session.promptHasContent &&
          session.reportedTurnUsage.inputTokens === 0 &&
          session.reportedTurnUsage.outputTokens === 0
        ) {
          const inlineError = detectAgyInlineError(content.text);
          if (inlineError) {
            const err = new Error(inlineError);
            session.promptInlineError = err;
            this.emitToSession(session, { kind: "error", err });
            return;
          }
        }
        session.promptHasContent = true;
        this.emitToSession(session, { kind: "text", delta: content.text });
      }
      return;
    }

    if (update.sessionUpdate === "agent_thought_chunk") {
      const content = update.content as { type?: string; text?: string } | undefined;
      if (content?.type === "text" && typeof content.text === "string" && content.text.length > 0) {
        if (session.promptInlineError) {
          return;
        }
        session.promptHasContent = true;
        this.emitToSession(session, { kind: "thought", delta: content.text });
      }
      return;
    }

    if (update.sessionUpdate === "usage_update") {
      const meta = update._meta as { antigravity?: { turnUsage?: AcpUsage } } | undefined;
      if (meta?.antigravity?.turnUsage) {
        const { delta, next } = computeStepUsageDelta(
          session.reportedTurnUsage,
          meta.antigravity.turnUsage,
        );
        session.reportedTurnUsage = next;
        if (delta) {
          this.emitToSession(session, { kind: "usage", usage: delta });
        }
      }
    }
  }

  private emitToSession(session: BridgedSession, event: BufferedEvent): void {
    const turn = session.activeTurn;
    if (!turn) {
      session.bufferedEvents.push(event);
      return;
    }

    switch (event.kind) {
      case "thought":
        turn.onThought(event.delta);
        break;
      case "text":
        turn.onText(event.delta);
        break;
      case "usage":
        turn.onUsage(event.usage);
        break;
      case "tool_call":
        // Detach turn BEFORE calling onToolCall so any subsequent events buffer cleanly until OpenCode's next doStream()
        session.activeTurn = null;
        turn.onToolCall(event.call);
        break;
      case "finish":
        session.activeTurn = null;
        turn.onFinish(event.stopReason, event.usage);
        break;
      case "error":
        session.activeTurn = null;
        turn.onError(event.err);
        break;
    }
  }

  private attachTurn(session: BridgedSession, sink: TurnSink): void {
    session.activeTurn = sink;
    while (session.bufferedEvents.length > 0 && session.activeTurn === sink) {
      const next = session.bufferedEvents.shift()!;
      this.emitToSession(session, next);
    }
  }

  private startAcpPrompt(
    session: BridgedSession,
    blocks: ReturnType<typeof buildHistoryReplayBlocks>,
    nonSystemLenBeforeReply: number,
    lastUserIndex: number,
    lastUserDigest: string,
  ): void {
    session.pendingNonSystemLen = nonSystemLenBeforeReply;
    session.pendingLastUserIndex = lastUserIndex;
    session.pendingLastUserDigest = lastUserDigest;
    session.reportedTurnUsage = emptyUsageSnapshot();
    session.promptHasContent = false;
    session.promptInlineError = null;
    const promptPromise = this.acpClient
      .prompt(session.acpSessionId, blocks)
      .then((res: AcpPromptResult) => {
        session.activePrompt = null;
        session.lastActivityAt = Date.now();
        this.lastProcessActivityAt = Date.now();
        if (session.promptInlineError) {
          session.promptInlineError = null;
          void this.closeBridgedSession(session.openCodeSessionId);
          return;
        }
        // Account for the assistant message OpenCode will append after finish
        session.lastSyncedNonSystemLen = session.pendingNonSystemLen + 1;
        session.lastSyncedUserIndex = session.pendingLastUserIndex;
        session.lastSyncedUserDigest = session.pendingLastUserDigest;

        const { delta, next } = computeStepUsageDelta(session.reportedTurnUsage, res.usage);
        session.reportedTurnUsage = next;

        this.emitToSession(session, {
          kind: "finish",
          stopReason: res.stopReason || "end_turn",
          usage: delta,
        });
        if (session.ephemeral) {
          void this.closeBridgedSession(session.openCodeSessionId);
        }
      })
      .catch((err: unknown) => {
        session.activePrompt = null;
        const error = err instanceof Error ? err : new Error(String(err));
        this.mcpBridge.rejectAllPending(session.routeKey, error);
        if (!session.promptInlineError) {
          this.emitToSession(session, { kind: "error", err: error });
        }
        session.promptInlineError = null;
        if (session.ephemeral) {
          void this.closeBridgedSession(session.openCodeSessionId);
        }
      });

    session.activePrompt = promptPromise;
  }

  private makeAbortHandler(session: BridgedSession, sink: TurnSink): () => void {
    return () => {
      if (session.activeTurn === sink) {
        session.activeTurn = null;
      }
      this.acpClient.cancel(session.acpSessionId);
      this.mcpBridge.rejectAllPending(session.routeKey, new Error("Aborted by OpenCode"));
      if (session.ephemeral) {
        void this.closeBridgedSession(session.openCodeSessionId);
      }
    };
  }

  async interruptSession(openCodeSessionId: string, reason = "Interrupted"): Promise<void> {
    const session = this.sessions.get(openCodeSessionId);
    if (!session) return;
    this.acpClient.cancel(session.acpSessionId);
    this.mcpBridge.rejectAllPending(session.routeKey, new Error(reason));
    if (session.activeTurn) {
      const turn = session.activeTurn;
      session.activeTurn = null;
      turn.onError(new Error(reason));
    }
  }

  async closeBridgedSession(
    openCodeSessionId: string,
    reason = "ACP session closed",
  ): Promise<void> {
    const session = this.sessions.get(openCodeSessionId);
    if (!session) return;
    this.sessions.delete(openCodeSessionId);
    session.unsubscribeUpdates();
    const activeTurn = session.activeTurn;
    session.activeTurn = null;
    session.bufferedEvents.length = 0;
    const err = new Error(reason);
    this.mcpBridge.unregisterRoute(session.routeKey, err);
    if (activeTurn) {
      activeTurn.onError(err);
    }
    await this.acpClient.closeSession(session.acpSessionId);
  }

  private async evictIfAtCapacity(): Promise<void> {
    while (this.sessions.size >= this.options.maxSessions) {
      let oldestKey: string | null = null;
      let oldestTs = Infinity;
      for (const [key, session] of this.sessions) {
        if (session.activePrompt || session.activeTurn) continue;
        if (session.lastActivityAt < oldestTs) {
          oldestTs = session.lastActivityAt;
          oldestKey = key;
        }
      }
      if (!oldestKey) break;
      await this.closeBridgedSession(oldestKey);
    }
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    if (this.cleanupTimer) {
      clearInterval(this.cleanupTimer);
      this.cleanupTimer = null;
    }
    for (const key of [...this.sessions.keys()]) {
      await this.closeBridgedSession(key, "opencode-agy plugin reloaded or disposed");
    }
    await this.mcpBridge.dispose();
    await this.acpClient.dispose();
  }
}
