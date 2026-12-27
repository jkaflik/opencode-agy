import { Effect } from "effect";

interface SerializedInputImage {
  data: string;
  mediaType: string;
}

interface BridgeImageResponse {
  images?: Array<{
    data?: unknown;
    mimeType?: unknown;
    width?: unknown;
    height?: unknown;
  }>;
  usage?: {
    inputTokens?: unknown;
    outputTokens?: unknown;
  };
  warnings?: unknown;
}

function serializeInputImages(images: unknown): SerializedInputImage[] | undefined {
  if (!Array.isArray(images) || images.length === 0) return undefined;
  const serialized: SerializedInputImage[] = [];
  for (const asset of images as any[]) {
    if (typeof asset?.inline === "function") {
      const inlined = asset.inline();
      if (inlined && typeof inlined.base64 === "string") {
        serialized.push({
          data: inlined.base64,
          mediaType:
            typeof inlined.mediaType === "string" && inlined.mediaType
              ? inlined.mediaType
              : "image/png",
        });
        continue;
      }
    }
    const source = asset?.source;
    if (source?.type === "base64" && typeof source.data === "string") {
      serialized.push({
        data: source.data,
        mediaType:
          typeof asset?.mediaType === "string"
            ? asset.mediaType
            : typeof source.mediaType === "string"
              ? source.mediaType
              : "image/png",
      });
    } else if (source?.type === "bytes" && source.data instanceof Uint8Array) {
      serialized.push({
        data: Buffer.from(source.data).toString("base64"),
        mediaType:
          typeof asset?.mediaType === "string"
            ? asset.mediaType
            : typeof source.mediaType === "string"
              ? source.mediaType
              : "image/png",
      });
    }
  }
  return serialized.length > 0 ? serialized : undefined;
}

/**
 * OpenCode `@opencode/ai` native media provider entrypoint for `agy/nano-banana`.
 * Loaded dynamically by OpenCode's `ModelResolver.resolveImage` via `file://` URL.
 */
export function model(modelID: string, settings: Record<string, any> = {}) {
  const baseURL = typeof settings.baseURL === "string" ? settings.baseURL : "";
  if (!baseURL) {
    throw new Error(`agy/${modelID} requires settings.baseURL to reach the local image bridge`);
  }

  const headers =
    settings.headers && typeof settings.headers === "object"
      ? (settings.headers as Record<string, string>)
      : undefined;

  const protocol = {
    kind: "inline" as const,
    id: "agy-images",
    provider: "agy",
    body: {
      from: (request: any) =>
        Effect.sync(() => ({
          type: "json" as const,
          value: {
            model: modelID,
            prompt: typeof request?.prompt === "string" ? request.prompt : "",
            n: typeof request?.n === "number" ? request.n : undefined,
            aspect: typeof request?.aspect === "string" ? request.aspect : undefined,
            resolution:
              typeof request?.resolution === "string" ? request.resolution : undefined,
            images: serializeInputImages(request?.images),
          },
        })),
    },
    response: {
      decode: (response: { json: Effect.Effect<unknown, unknown, never> }) =>
        Effect.gen(function* () {
          const parsed = (yield* response.json) as BridgeImageResponse;
          const items = Array.isArray(parsed?.images) ? parsed.images : [];
          if (items.length === 0) {
            return yield* Effect.fail(new Error("Nano Banana returned no images"));
          }

          const images = items.map((img) => {
            const data = typeof img.data === "string" ? img.data : "";
            const mediaType =
              typeof img.mimeType === "string" && img.mimeType
                ? img.mimeType
                : "image/jpeg";
            const width = typeof img.width === "number" ? img.width : undefined;
            const height = typeof img.height === "number" ? img.height : undefined;
            return {
              source: {
                type: "base64" as const,
                data,
                mediaType,
              },
              mediaType,
              info: width && height ? { width, height } : undefined,
            };
          });

          const rawUsage = parsed?.usage;
          const inputTokens =
            typeof rawUsage?.inputTokens === "number" ? rawUsage.inputTokens : undefined;
          const outputTokens =
            typeof rawUsage?.outputTokens === "number" ? rawUsage.outputTokens : undefined;
          const usage =
            inputTokens !== undefined || outputTokens !== undefined
              ? { inputTokens, outputTokens }
              : undefined;

          const warnings = Array.isArray(parsed?.warnings)
            ? parsed.warnings.filter((w): w is string => typeof w === "string")
            : undefined;

          return {
            images,
            usage,
            warnings: warnings && warnings.length > 0 ? warnings : undefined,
          };
        }),
    },
  };

  return {
    kind: "image" as const,
    id: modelID,
    provider: "agy",
    auth: { type: "none" as const },
    api: {
      name: "agy-images",
      kind: "image" as const,
      baseURL,
      path: "/generate",
      protocol,
    },
    options: headers ? { http: { headers } } : undefined,
  };
}
