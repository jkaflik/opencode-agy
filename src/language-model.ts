import crypto from "node:crypto";
import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Content,
  LanguageModelV3FinishReason,
  LanguageModelV3GenerateResult,
  LanguageModelV3StreamPart,
  LanguageModelV3StreamResult,
  LanguageModelV3Usage,
} from "@ai-sdk/provider";
import type { SessionManager, TurnSink } from "./session-manager.ts";
import { PROVIDER_ID, type AcpUsage } from "./types.ts";

function toV3Usage(usage?: AcpUsage): LanguageModelV3Usage {
  const inputTotal = usage?.inputTokens;
  const cacheRead = usage?.cachedReadTokens;
  const cacheWrite = usage?.cachedWriteTokens;
  const noCache =
    inputTotal !== undefined
      ? Math.max(0, inputTotal - (cacheRead ?? 0) - (cacheWrite ?? 0))
      : undefined;

  const outputTotal = usage?.outputTokens;
  const reasoning = usage?.thoughtTokens;
  const text =
    outputTotal !== undefined
      ? Math.max(0, outputTotal - (reasoning ?? 0))
      : undefined;

  return {
    inputTokens: {
      total: inputTotal,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: outputTotal,
      text,
      reasoning,
    },
  };
}

function mapStopReason(stopReason: string): LanguageModelV3FinishReason {
  switch (stopReason) {
    case "end_turn":
    case "stop_sequence":
      return { unified: "stop", raw: stopReason };
    case "max_tokens":
      return { unified: "length", raw: stopReason };
    case "tool_calls":
      return { unified: "tool-calls", raw: stopReason };
    case "refusal":
      return { unified: "content-filter", raw: stopReason };
    case "cancelled":
      return { unified: "other", raw: stopReason };
    default:
      return { unified: "stop", raw: stopReason };
  }
}

function mergeUsage(prev: AcpUsage | undefined, next: AcpUsage | undefined): AcpUsage | undefined {
  if (!next) return prev;
  if (!prev) return next;
  return {
    inputTokens: next.inputTokens ?? prev.inputTokens,
    cachedReadTokens: next.cachedReadTokens ?? prev.cachedReadTokens,
    cachedWriteTokens: next.cachedWriteTokens ?? prev.cachedWriteTokens,
    outputTokens: (prev.outputTokens ?? 0) + (next.outputTokens ?? 0),
    thoughtTokens: (prev.thoughtTokens ?? 0) + (next.thoughtTokens ?? 0),
    totalTokens:
      (next.inputTokens ?? prev.inputTokens ?? 0) +
      (prev.outputTokens ?? 0) +
      (next.outputTokens ?? 0),
  };
}

export class AgyLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3" as const;
  readonly provider = PROVIDER_ID;
  readonly modelId: string;
  readonly supportedUrls: Record<string, RegExp[]> = {};

  private readonly sessionManager: SessionManager;

  constructor(modelId: string, sessionManager: SessionManager) {
    this.modelId = modelId;
    this.sessionManager = sessionManager;
  }

  async doStream(options: LanguageModelV3CallOptions): Promise<LanguageModelV3StreamResult> {
    const modelId = this.modelId;
    const sessionManager = this.sessionManager;

    let abortFn: (() => void) | null = null;
    let onAbortSignal: (() => void) | null = null;

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start: async (controller) => {
        let closed = false;
        let textId: string | null = null;
        let reasoningId: string | null = null;
        let latestUsage: AcpUsage | undefined;

        const safeEnqueue = (part: LanguageModelV3StreamPart) => {
          if (closed) return;
          try {
            controller.enqueue(part);
          } catch {
            closed = true;
          }
        };

        const closeText = () => {
          if (textId) {
            safeEnqueue({ type: "text-end", id: textId });
            textId = null;
          }
        };

        const closeReasoning = () => {
          if (reasoningId) {
            safeEnqueue({ type: "reasoning-end", id: reasoningId });
            reasoningId = null;
          }
        };

        const finalize = (finishReason: LanguageModelV3FinishReason, usage?: AcpUsage) => {
          if (closed) return;
          closeReasoning();
          closeText();
          safeEnqueue({
            type: "finish",
            finishReason,
            usage: toV3Usage(mergeUsage(latestUsage, usage)),
          });
          closed = true;
          cleanupAbort();
          try {
            controller.close();
          } catch {
            // already closed
          }
        };

        const fail = (err: Error) => {
          if (closed) return;
          closeReasoning();
          closeText();
          safeEnqueue({ type: "error", error: err });
          safeEnqueue({
            type: "finish",
            finishReason: { unified: "error", raw: err.message },
            usage: toV3Usage(latestUsage),
          });
          closed = true;
          cleanupAbort();
          try {
            controller.close();
          } catch {
            // already closed
          }
        };

        const cleanupAbort = () => {
          if (onAbortSignal && options.abortSignal) {
            options.abortSignal.removeEventListener("abort", onAbortSignal);
            onAbortSignal = null;
          }
        };

        safeEnqueue({ type: "stream-start", warnings: [] });
        safeEnqueue({
          type: "response-metadata",
          id: `agy_${crypto.randomUUID().slice(0, 12)}`,
          timestamp: new Date(),
          modelId,
        });

        if (options.abortSignal?.aborted) {
          fail(new Error("Request aborted"));
          return;
        }

        const sink: TurnSink = {
          onThought: (delta) => {
            if (closed) return;
            closeText();
            if (!reasoningId) {
              reasoningId = `reasoning_${crypto.randomUUID().slice(0, 8)}`;
              safeEnqueue({ type: "reasoning-start", id: reasoningId });
            }
            safeEnqueue({ type: "reasoning-delta", id: reasoningId, delta });
          },
          onText: (delta) => {
            if (closed) return;
            closeReasoning();
            if (!textId) {
              textId = `text_${crypto.randomUUID().slice(0, 8)}`;
              safeEnqueue({ type: "text-start", id: textId });
            }
            safeEnqueue({ type: "text-delta", id: textId, delta });
          },
          onUsage: (usage) => {
            latestUsage = mergeUsage(latestUsage, usage);
          },
          onToolCall: (call) => {
            if (closed) return;
            closeReasoning();
            closeText();
            safeEnqueue({
              type: "tool-input-start",
              id: call.toolCallId,
              toolName: call.toolName,
            });
            safeEnqueue({
              type: "tool-input-delta",
              id: call.toolCallId,
              delta: call.inputJson,
            });
            safeEnqueue({
              type: "tool-input-end",
              id: call.toolCallId,
            });
            safeEnqueue({
              type: "tool-call",
              toolCallId: call.toolCallId,
              toolName: call.toolName,
              input: call.inputJson,
            });
            finalize({ unified: "tool-calls", raw: "tool_calls" });
          },
          onFinish: (stopReason, usage) => {
            finalize(mapStopReason(stopReason), usage);
          },
          onError: (err) => {
            fail(err);
          },
        };

        try {
          abortFn = await sessionManager.executeTurn(modelId, options, sink);
          if (options.abortSignal) {
            onAbortSignal = () => {
              abortFn?.();
              fail(new Error("Aborted by signal"));
            };
            if (options.abortSignal.aborted) {
              onAbortSignal();
            } else {
              options.abortSignal.addEventListener("abort", onAbortSignal, { once: true });
            }
          }
        } catch (err) {
          fail(err instanceof Error ? err : new Error(String(err)));
        }
      },
      cancel: () => {
        if (onAbortSignal && options.abortSignal) {
          options.abortSignal.removeEventListener("abort", onAbortSignal);
          onAbortSignal = null;
        }
        abortFn?.();
      },
    });

    return { stream };
  }

  async doGenerate(options: LanguageModelV3CallOptions): Promise<LanguageModelV3GenerateResult> {
    const { stream } = await this.doStream(options);
    const reader = stream.getReader();

    const content: LanguageModelV3Content[] = [];
    const textBuffers = new Map<string, string>();
    const reasoningBuffers = new Map<string, string>();
    let finishReason: LanguageModelV3FinishReason = { unified: "stop", raw: "end_turn" };
    let usage: LanguageModelV3Usage = toV3Usage();
    let streamError: unknown;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (!value) continue;

      switch (value.type) {
        case "text-start":
          textBuffers.set(value.id, "");
          break;
        case "text-delta":
          textBuffers.set(value.id, (textBuffers.get(value.id) ?? "") + value.delta);
          break;
        case "text-end": {
          const text = textBuffers.get(value.id) ?? "";
          textBuffers.delete(value.id);
          if (text) content.push({ type: "text", text });
          break;
        }
        case "reasoning-start":
          reasoningBuffers.set(value.id, "");
          break;
        case "reasoning-delta":
          reasoningBuffers.set(value.id, (reasoningBuffers.get(value.id) ?? "") + value.delta);
          break;
        case "reasoning-end": {
          const text = reasoningBuffers.get(value.id) ?? "";
          reasoningBuffers.delete(value.id);
          if (text) content.push({ type: "reasoning", text });
          break;
        }
        case "tool-call":
          content.push(value);
          break;
        case "finish":
          finishReason = value.finishReason;
          usage = value.usage;
          break;
        case "error":
          streamError = value.error;
          break;
      }
    }

    if (streamError && content.length === 0) {
      throw streamError instanceof Error ? streamError : new Error(String(streamError));
    }

    return {
      content,
      finishReason,
      usage,
      warnings: [],
    };
  }
}
