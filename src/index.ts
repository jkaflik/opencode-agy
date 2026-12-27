import type { LanguageModelV3 } from "@ai-sdk/provider";
import { Plugin } from "@opencode/plugin/effect";
import { Effect, Stream } from "effect";
import { AgyLanguageModel } from "./language-model.ts";
import { SessionManager } from "./session-manager.ts";
import {
  PROVIDER_ID,
  type AgyModelSpec,
  type AgyProviderOptions,
} from "./types.ts";

export { AcpClient } from "./acp-client.ts";
export { ensureBridgeAgent, resolveAgyBinary } from "./agent-setup.ts";
export { AgyLanguageModel } from "./language-model.ts";
export { McpBridgeServer } from "./mcp-bridge.ts";
export { ModelCatalog, parseAcpModelCatalog } from "./model-catalog.ts";
export { SessionManager } from "./session-manager.ts";
export * from "./types.ts";

export interface AgyProvider {
  (modelId: string): LanguageModelV3;
  languageModel(modelId: string): LanguageModelV3;
  readonly manager: SessionManager;
  dispose(): Promise<void>;
}

/**
 * Standalone Vercel AI SDK (LanguageModelV3) factory for Google Antigravity (`agy acp`).
 * Useful for tests, scripts, or direct AI SDK usage outside OpenCode plugins.
 */
export function createAgy(options: AgyProviderOptions = {}): AgyProvider {
  const manager = new SessionManager(options);
  manager.catalog.loadFromDisk();

  const createModel = (modelId: string): LanguageModelV3 =>
    new AgyLanguageModel(modelId, manager);

  const provider = ((modelId: string) => createModel(modelId)) as AgyProvider;
  provider.languageModel = createModel;
  Object.defineProperty(provider, "manager", {
    value: manager,
    enumerable: true,
  });
  provider.dispose = () => manager.dispose();

  return provider;
}

function buildOpenCodeModels(models: readonly AgyModelSpec[], generation: string): any[] {
  return models.map((m) => ({
    id: m.id,
    modelID: m.id,
    providerID: PROVIDER_ID,
    type: "chat",
    family: m.family,
    name: m.name,
    package: `aisdk:${PROVIDER_ID}`,
    // Bust OpenCode's LanguageModelV3 cache cleanly on plugin reload
    settings: { agyBridgeGeneration: generation },
    capabilities: {
      tools: true,
      input: ["text", "image"],
      output: ["text"],
    },
    variants: m.variants.map((v) => ({ id: v.id })),
    time: { released: 0 },
    cost: [],
    status: "active",
    enabled: true,
    limit: {
      context: m.contextWindow,
      output: m.maxOutput,
    },
  }));
}

function deriveTitle(messages: readonly any[]): string | undefined {
  for (const msg of messages) {
    if (msg?.role !== "user" || !Array.isArray(msg.content)) continue;
    const text = msg.content
      .filter((p: any) => p?.type === "text" && typeof p.text === "string")
      .map((p: any) => p.text)
      .join(" ")
      .replace(/\s+/g, " ")
      .trim();
    if (!text) continue;
    return text.length > 60 ? `${text.slice(0, 57)}...` : text;
  }
  return undefined;
}

/**
 * OpenCode v2 plugin registering the `agy` provider with full OpenCode tool bridge
 * and Code Mode support over `agy acp`.
 */
export default Plugin.define({
  id: "opencode-agy",
  effect: (ctx) =>
    Effect.gen(function* () {
      const generation = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
      const opts = ((ctx as any).options ?? {}) as AgyProviderOptions;

      const manager = new SessionManager(
        {
          ...opts,
          cwd: opts.cwd || ctx.location.directory,
        },
        {
          onCatalogChanged: () => {
            Effect.runFork(ctx.provider.reload().pipe(Effect.catch(() => Effect.void)));
          },
        },
      );

      // Ensure `agy acp` and local MCP HTTP bridge shut down cleanly on plugin reload / exit
      yield* Effect.addFinalizer(() => Effect.promise(() => manager.dispose()));

      const cacheStatus = manager.catalog.loadFromDisk();

      yield* ctx.provider.transform((editor) => {
        if (editor.get(PROVIDER_ID as any)) {
          editor.remove(PROVIDER_ID as any);
        }
        editor.add({
          info: {
            id: PROVIDER_ID as any,
            integrationID: PROVIDER_ID as any,
            name: "Antigravity Agent",
            activation: "auto",
            package: `aisdk:${PROVIDER_ID}`,
          } as any,
          models: buildOpenCodeModels(manager.catalog.getModels(), generation) as any,
        });
      });

      yield* ctx.integration.transform((editor) => {
        editor.method.update({
          integrationID: PROVIDER_ID,
          method: {
            id: "agy-login",
            type: "external",
            label: "Antigravity Agent",
          },
        });
        if (editor.get(PROVIDER_ID)) {
          editor.update(PROVIDER_ID, (integration) => {
            integration.name = "Antigravity Agent";
          });
        }
      });

      yield* ctx.aisdk.hook(
        "sdk",
        (input) =>
          Effect.sync(() => {
            input.sdk = {
              languageModel: (id: string) => new AgyLanguageModel(id, manager),
            };
          }),
        { providerID: PROVIDER_ID as any },
      );

      yield* ctx.aisdk.hook(
        "language",
        (input) =>
          Effect.sync(() => {
            const id = String(input.model.modelID ?? input.model.id);
            input.language = new AgyLanguageModel(id, manager);
          }),
        { providerID: PROVIDER_ID as any },
      );

      // Forward session ID & selected thinking variant into LanguageModelV3.doStream via headers
      yield* ctx.session.hook(
        "model.request",
        (input) =>
          Effect.sync(() => {
            input.headers["x-opencode-session-id"] = input.sessionID;
            input.headers["x-opencode-request-kind"] = input.kind;
            input.headers["x-opencode-agent"] = input.agent;
            input.headers["x-opencode-variant"] = input.model.variant ?? "";
          }),
        { providerID: PROVIDER_ID as any },
      );

      // Derive titles locally so new chats do not burn an extra ACP turn
      yield* ctx.session.hook(
        "title",
        (input) =>
          Effect.sync(() => {
            if (input.result) return;
            const title = deriveTitle(input.messages as any[]);
            if (title) input.result = title;
          }),
        { providerID: PROVIDER_ID as any },
      );

      // Refresh model catalog lazily in the background only if stale
      if (cacheStatus.stale) {
        yield* Effect.forkScoped(
          Effect.promise(() => manager.refreshModels()).pipe(
            Effect.catch(() => Effect.void),
          ),
        );
      }

      // Cancel / dispose ACP sessions cleanly when OpenCode interrupts, fails, or deletes a session
      yield* Effect.forkScoped(
        ctx.event
          .subscribe({
            types: [
              "session.execution.interrupted",
              "session.execution.failed",
              "session.deleted",
            ],
          })
          .pipe(
            Stream.runForEach((evt: any) => {
              const sid = evt?.data?.sessionID;
              if (typeof sid !== "string" || sid.length === 0 || !manager.hasSession(sid)) {
                return Effect.void;
              }
              return Effect.promise(async () => {
                if (evt.type === "session.deleted") {
                  await manager.closeBridgedSession(sid);
                  return;
                }
                await manager.interruptSession(
                  sid,
                  evt.type === "session.execution.interrupted"
                    ? "Interrupted by user"
                    : "Session execution failed",
                );
              });
            }),
            Effect.catch(() => Effect.void),
          ),
      );
    }),
});
