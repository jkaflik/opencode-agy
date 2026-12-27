import type { ImageModelV3, LanguageModelV3 } from "@ai-sdk/provider";
import { Plugin } from "@opencode/plugin/effect";
import { Effect, Stream } from "effect";
import {
  AgyImageModel,
  ImageBridgeServer,
  NanoBananaGenerator,
} from "./image-model.ts";
import { AgyLanguageModel } from "./language-model.ts";
import { preserveMidConversationSystemMessages } from "./prompt-converter.ts";
import { SessionManager } from "./session-manager.ts";
import {
  IMAGE_MODEL_ID,
  PROVIDER_ID,
  type AgyModelSpec,
  type AgyProviderOptions,
} from "./types.ts";

export { AcpClient } from "./acp-client.ts";
export {
  buildBridgeAgentMarkdown,
  buildImageBridgeAgentMarkdown,
  ensureBridgeAgent,
  ensureImageBridgeAgent,
  resolveAgyBinary,
} from "./agent-setup.ts";
export {
  AgyImageModel,
  ImageBridgeServer,
  NanoBananaGenerator,
  SUPPORTED_ASPECT_RATIOS,
  detectImageMeta,
  inferAspectRatio,
  pickNonOverwritePath,
  saveImageArtifactToPath,
} from "./image-model.ts";
export { model as createAgyImageProviderModel } from "./image-provider.ts";
export { AgyLanguageModel } from "./language-model.ts";
export { McpBridgeServer } from "./mcp-bridge.ts";
export { ModelCatalog, parseAcpModelCatalog } from "./model-catalog.ts";
export { SessionManager } from "./session-manager.ts";
export * from "./types.ts";

export interface AgyProvider {
  (modelId: string): LanguageModelV3;
  languageModel(modelId: string): LanguageModelV3;
  imageModel(modelId?: string): ImageModelV3;
  readonly manager: SessionManager;
  readonly imageGenerator: NanoBananaGenerator;
  dispose(): Promise<void>;
}

/**
 * Standalone Vercel AI SDK (LanguageModelV3 + ImageModelV3) factory for Google Antigravity (`agy acp`).
 * Useful for tests, scripts, or direct AI SDK usage outside OpenCode plugins.
 */
export function createAgy(options: AgyProviderOptions = {}): AgyProvider {
  const manager = new SessionManager(options);
  manager.catalog.loadFromDisk();
  const imageGenerator = new NanoBananaGenerator(options);

  const createModel = (modelId: string): LanguageModelV3 =>
    new AgyLanguageModel(modelId, manager);
  const createImageModel = (modelId: string = IMAGE_MODEL_ID): ImageModelV3 =>
    new AgyImageModel(modelId, imageGenerator);

  const provider = ((modelId: string) => createModel(modelId)) as AgyProvider;
  provider.languageModel = createModel;
  provider.imageModel = createImageModel;
  Object.defineProperty(provider, "manager", {
    value: manager,
    enumerable: true,
  });
  Object.defineProperty(provider, "imageGenerator", {
    value: imageGenerator,
    enumerable: true,
  });
  provider.dispose = async () => {
    await Promise.all([manager.dispose(), imageGenerator.dispose()]);
  };

  return provider;
}

function buildOpenCodeModels(
  models: readonly AgyModelSpec[],
  generation: string,
  imageBridge: { baseUrl: string; token: string } | null,
): any[] {
  const entries: any[] = models.map((m) => ({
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

  if (imageBridge) {
    entries.push({
      id: IMAGE_MODEL_ID,
      modelID: IMAGE_MODEL_ID,
      providerID: PROVIDER_ID,
      type: "image",
      family: "nano-banana",
      name: "Nano Banana",
      package: new URL("./image-provider.ts", import.meta.url).href,
      settings: {
        baseURL: imageBridge.baseUrl,
        agyBridgeGeneration: generation,
      },
      headers: {
        "x-agy-image-token": imageBridge.token,
      },
      capabilities: {
        tools: false,
        input: ["text", "image/png", "image/jpeg", "image/webp"],
        output: ["image/jpeg", "image/png"],
      },
      variants: [],
      time: { released: 0 },
      cost: [],
      status: "active",
      enabled: true,
      limit: {
        context: 0,
        output: 0,
      },
    });
  }

  return entries;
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
 * OpenCode v2 plugin registering the `agy` provider with full OpenCode tool bridge,
 * Code Mode support, and native Nano Banana image model over `agy acp`.
 */
export default Plugin.define({
  id: "opencode-agy",
  effect: (ctx) =>
    Effect.gen(function* () {
      const generation = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
      const opts = ((ctx as any).options ?? {}) as AgyProviderOptions;
      const enableImageGeneration = opts.enableImageGeneration !== false;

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

      const imageGenerator = enableImageGeneration
        ? new NanoBananaGenerator({
            ...opts,
            cwd: opts.cwd || ctx.location.directory,
          })
        : null;
      const imageBridgeServer = imageGenerator
        ? new ImageBridgeServer(imageGenerator)
        : null;

      // Ensure `agy acp` processes and local HTTP bridges shut down cleanly on plugin reload / exit
      yield* Effect.addFinalizer(() =>
        Effect.promise(async () => {
          await Promise.all([
            manager.dispose(),
            imageBridgeServer ? imageBridgeServer.close() : Promise.resolve(),
            imageGenerator ? imageGenerator.dispose() : Promise.resolve(),
          ]);
        }),
      );

      const imageBridgeEndpoint = imageBridgeServer
        ? yield* Effect.promise(() => imageBridgeServer.start())
        : null;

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
          models: buildOpenCodeModels(
            manager.catalog.getModels(),
            generation,
            imageBridgeEndpoint,
          ) as any,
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
              ...(imageGenerator
                ? { imageModel: (id: string) => new AgyImageModel(id, imageGenerator) }
                : {}),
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

      // Preserve mid-conversation `role: "system"` instruction updates (Plan/Build switches,
      // AGENTS.md diffs, Code Mode catalog updates) before OpenCode's AISDK adapter drops them
      yield* ctx.session.hook(
        "context",
        (input) =>
          Effect.sync(() => {
            input.messages = preserveMidConversationSystemMessages(input.messages);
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
