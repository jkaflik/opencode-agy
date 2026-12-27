import crypto from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import type {
  ImageModelV3,
  ImageModelV3CallOptions,
  ImageModelV3File,
  ImageModelV3Usage,
  SharedV3Warning,
} from "@ai-sdk/provider";
import { AcpClient, type AcpSessionUpdate } from "./acp-client.ts";
import { classifyAgyError } from "./responses-bridge.ts";
import {
  IMAGE_BRIDGE_AGENT_NAME,
  IMAGE_MODEL_ID,
  PROVIDER_ID,
  type AcpUsage,
  type AgyProviderOptions,
} from "./types.ts";

export const SUPPORTED_ASPECT_RATIOS = [
  "1:1",
  "16:9",
  "9:16",
  "4:3",
  "3:4",
  "3:2",
  "2:3",
  "21:9",
] as const;

export type SupportedAspectRatio = (typeof SUPPORTED_ASPECT_RATIOS)[number];

export interface DetectedImageMeta {
  mimeType: string;
  extension: string;
  width?: number;
  height?: number;
}

export interface GeneratedImageArtifact {
  bytes: Uint8Array;
  sourcePath: string;
  mimeType: string;
  extension: string;
  width?: number;
  height?: number;
}

export interface NanoBananaGenerateInput {
  prompt: string;
  n?: number;
  aspectRatio?: string;
  size?: string;
  inputImagePaths?: string[];
  inputFiles?: ImageModelV3File[];
  cwd?: string;
  abortSignal?: AbortSignal;
}

export interface NanoBananaGenerateResult {
  images: GeneratedImageArtifact[];
  usage?: AcpUsage;
}

export function inferAspectRatio(
  aspectRatio?: string,
  size?: string,
): string | undefined {
  if (aspectRatio && /^\d+:\d+$/.test(aspectRatio.trim())) {
    return aspectRatio.trim();
  }
  if (!size) return undefined;
  const match = /^(\d+)x(\d+)$/i.exec(size.trim());
  if (!match) return undefined;
  const w = Number(match[1]);
  const h = Number(match[2]);
  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return undefined;
  }

  const ratio = w / h;
  const candidates: Array<{ label: SupportedAspectRatio; value: number }> = [
    { label: "1:1", value: 1 },
    { label: "16:9", value: 16 / 9 },
    { label: "9:16", value: 9 / 16 },
    { label: "4:3", value: 4 / 3 },
    { label: "3:4", value: 3 / 4 },
    { label: "3:2", value: 3 / 2 },
    { label: "2:3", value: 2 / 3 },
    { label: "21:9", value: 21 / 9 },
  ];

  let best = candidates[0]!;
  let bestDiff = Math.abs(ratio - best.value);
  for (const c of candidates.slice(1)) {
    const diff = Math.abs(ratio - c.value);
    if (diff < bestDiff) {
      best = c;
      bestDiff = diff;
    }
  }
  return best.label;
}

export function detectImageMeta(buf: Uint8Array, fallbackPath?: string): DetectedImageMeta {
  // PNG: 89 50 4E 47 0D 0A 1A 0A, IHDR width/height at bytes 16..24
  if (
    buf.length >= 24 &&
    buf[0] === 0x89 &&
    buf[1] === 0x50 &&
    buf[2] === 0x4e &&
    buf[3] === 0x47
  ) {
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    return {
      mimeType: "image/png",
      extension: ".png",
      width: view.getUint32(16, false),
      height: view.getUint32(20, false),
    };
  }

  // JPEG: FF D8 FF -> scan for SOF0/SOF1/SOF2 markers (C0/C1/C2)
  if (buf.length >= 4 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
    let width: number | undefined;
    let height: number | undefined;
    let offset = 2;
    while (offset + 8 < buf.length) {
      if (buf[offset] !== 0xff) {
        offset += 1;
        continue;
      }
      const marker = buf[offset + 1]!;
      offset += 2;
      if (marker === 0xd8 || marker === 0xd9 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
        continue;
      }
      if (offset + 2 > buf.length) break;
      const segLen = (buf[offset]! << 8) | buf[offset + 1]!;
      if (segLen < 2 || offset + segLen > buf.length) break;
      if (marker === 0xc0 || marker === 0xc1 || marker === 0xc2) {
        if (offset + 7 < buf.length) {
          height = (buf[offset + 3]! << 8) | buf[offset + 4]!;
          width = (buf[offset + 5]! << 8) | buf[offset + 6]!;
        }
        break;
      }
      offset += segLen;
    }
    return { mimeType: "image/jpeg", extension: ".jpg", width, height };
  }

  // WebP: RIFF....WEBP
  if (
    buf.length >= 12 &&
    buf[0] === 0x52 &&
    buf[1] === 0x49 &&
    buf[2] === 0x46 &&
    buf[3] === 0x46 &&
    buf[8] === 0x57 &&
    buf[9] === 0x45 &&
    buf[10] === 0x42 &&
    buf[11] === 0x50
  ) {
    return { mimeType: "image/webp", extension: ".webp" };
  }

  const ext = fallbackPath ? path.extname(fallbackPath).toLowerCase() : "";
  if (ext === ".png") return { mimeType: "image/png", extension: ".png" };
  if (ext === ".webp") return { mimeType: "image/webp", extension: ".webp" };
  return { mimeType: "image/jpeg", extension: ".jpg" };
}

export async function pickNonOverwritePath(requestedPath: string): Promise<string> {
  try {
    await fsp.access(requestedPath);
  } catch {
    return requestedPath;
  }

  const dir = path.dirname(requestedPath);
  const ext = path.extname(requestedPath);
  const stem = path.basename(requestedPath, ext);
  for (let n = 2; n <= 999; n++) {
    const candidate = path.join(dir, `${stem}-v${n}${ext}`);
    try {
      await fsp.access(candidate);
    } catch {
      return candidate;
    }
  }
  throw new Error(`Could not find a non-conflicting filename for ${requestedPath}`);
}

export async function saveImageArtifactToPath(
  artifact: GeneratedImageArtifact,
  outPath: string,
  baseDir: string,
): Promise<{ savedPath: string; versioned: boolean }> {
  let requested = path.isAbsolute(outPath) ? outPath : path.resolve(baseDir, outPath);
  if (!path.extname(requested)) {
    requested = `${requested}${artifact.extension}`;
  }
  await fsp.mkdir(path.dirname(requested), { recursive: true });
  const savedPath = await pickNonOverwritePath(requested);
  await fsp.writeFile(savedPath, artifact.bytes);
  return {
    savedPath,
    versioned: savedPath !== requested,
  };
}

function extractImagePathsFromText(text: string): string[] {
  const found: string[] = [];

  // 1. Try parsing JSON {"paths": [...]}
  const trimmed = text.trim();
  const jsonStart = trimmed.indexOf("{");
  const jsonEnd = trimmed.lastIndexOf("}");
  if (jsonStart !== -1 && jsonEnd > jsonStart) {
    try {
      const parsed = JSON.parse(trimmed.slice(jsonStart, jsonEnd + 1)) as {
        paths?: unknown;
      };
      if (Array.isArray(parsed.paths)) {
        for (const p of parsed.paths) {
          if (typeof p === "string" && p.trim()) {
            found.push(p.trim());
          }
        }
      }
    } catch {
      // Fall through to regex extraction
    }
  }

  // 2. Regex fallback for absolute image paths
  const regex = /(?:file:\/\/)?(\/[^\s"'`<>|]+\.(?:png|jpe?g|webp))/gi;
  let m: RegExpExecArray | null;
  while ((m = regex.exec(text)) !== null) {
    if (m[1]) found.push(m[1]);
  }

  return [...new Set(found)];
}

function hasValidImageMagic(bytes: Uint8Array): boolean {
  if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return true;
  }
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return true;
  }
  if (
    bytes.length >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return true;
  }
  return false;
}

function getSessionBrainDir(acpSessionId: string): string {
  return path.join(
    os.homedir(),
    ".gemini",
    "antigravity-cli",
    "brain",
    acpSessionId,
  );
}

function resolveVerifiedBrainArtifactPath(candidatePath: string, acpSessionId: string): string | null {
  try {
    const brainDir = getSessionBrainDir(acpSessionId);
    const realBrainDir = fs.realpathSync(brainDir);
    const lstat = fs.lstatSync(candidatePath);
    if (!lstat.isFile() || lstat.isSymbolicLink()) return null;
    const realCandidate = fs.realpathSync(candidatePath);
    if (!realCandidate.startsWith(realBrainDir + path.sep)) return null;
    return realCandidate;
  } catch {
    return null;
  }
}

async function scanBrainDirForImages(acpSessionId: string): Promise<string[]> {
  const brainDir = getSessionBrainDir(acpSessionId);
  try {
    const entries = await fsp.readdir(brainDir, { withFileTypes: true });
    const files: Array<{ fullPath: string; mtimeMs: number }> = [];
    for (const entry of entries) {
      if (!entry.isFile()) continue;
      if (!/\.(png|jpe?g|webp)$/i.test(entry.name)) continue;
      const fullPath = path.join(brainDir, entry.name);
      const st = await fsp.stat(fullPath);
      files.push({ fullPath, mtimeMs: st.mtimeMs });
    }
    files.sort((a, b) => a.mtimeMs - b.mtimeMs);
    return files.map((f) => f.fullPath);
  } catch {
    return [];
  }
}

function extForMime(mimeType: string): string {
  const lower = mimeType.toLowerCase();
  if (lower.includes("png")) return ".png";
  if (lower.includes("webp")) return ".webp";
  return ".jpg";
}

export class NanoBananaGenerator {
  private readonly acpClient: AcpClient;
  private readonly orchestratorModel: string;
  private readonly defaultCwd: string;
  private readonly idleTimeoutMs: number;
  private idleTimer: ReturnType<typeof setInterval> | null = null;
  private lastActivityAt = Date.now();
  private activeCalls = 0;

  constructor(options: AgyProviderOptions = {}) {
    this.orchestratorModel = options.imageOrchestratorModel || "gemini-helium-low";
    this.defaultCwd = options.cwd || process.cwd();
    this.idleTimeoutMs = 5 * 60 * 1000;
    this.acpClient = new AcpClient({
      agyPath: options.agyPath,
      agentName: IMAGE_BRIDGE_AGENT_NAME,
      agentsDir: options.agentsDir,
      spawnCwd: this.defaultCwd,
      // Fail-closed: ONLY approve built-in `generate_image`
      allowTool: (name) => name === "generate_image",
    });

    this.idleTimer = setInterval(() => {
      if (
        this.activeCalls === 0 &&
        this.acpClient.isRunning() &&
        Date.now() - this.lastActivityAt > this.idleTimeoutMs
      ) {
        void this.acpClient.stopProcess();
      }
    }, 60_000);
    this.idleTimer.unref();
  }

  async generate(input: NanoBananaGenerateInput): Promise<NanoBananaGenerateResult> {
    const promptText = input.prompt.trim();
    if (!promptText) {
      throw new Error("Image generation prompt must not be empty");
    }

    if (this.activeCalls >= 4) throw new Error("No capacity for image generation");
    const count = Number.isInteger(input.n) ? Math.max(1, Math.min(4, input.n!)) : 1;
    const aspectRatio = inferAspectRatio(input.aspectRatio, input.size);
    const cwd = input.cwd || this.defaultCwd;

    // Materialize any binary/base64 reference files to a temp folder for `generate_image` ImagePaths
    let tempInputDir: string | null = null;
    const referencePaths: string[] = [];
    this.activeCalls += 1;

    try {
      for (const p of input.inputImagePaths ?? []) {
        const abs = path.isAbsolute(p) ? p : path.resolve(cwd, p);
        if (!fs.existsSync(abs)) {
          throw new Error(`Reference image not found: ${abs}`);
        }
        referencePaths.push(abs);
      }

      if (input.inputFiles && input.inputFiles.length > 0) {
        tempInputDir = await fsp.mkdtemp(path.join(os.tmpdir(), "opencode-agy-img-in-"));
        for (let i = 0; i < input.inputFiles.length; i++) {
          const file = input.inputFiles[i]!;
          if (file.type === "file") {
            const bytes =
              file.data instanceof Uint8Array
                ? file.data
                : Buffer.from(
                    file.data.startsWith("data:") && file.data.includes(",")
                      ? file.data.slice(file.data.indexOf(",") + 1)
                      : file.data,
                    "base64",
                  );
            const ext = extForMime(file.mediaType);
            const out = path.join(tempInputDir, `ref_${i + 1}${ext}`);
            await fsp.writeFile(out, bytes);
            referencePaths.push(out);
          } else if (file.type === "url" && file.url.startsWith("file://")) {
            referencePaths.push(new URL(file.url).pathname);
          }
        }
      }

      this.lastActivityAt = Date.now();

      await this.acpClient.ensureStarted();
      const sessionRes = await this.acpClient.newSession({
        cwd,
        mcpServers: [],
      });
      const sessionId = sessionRes.sessionId;

      let replyText = "";
      const observedToolPaths: string[] = [];
      const unsubscribe = this.acpClient.onSessionUpdate(
        sessionId,
        (update: AcpSessionUpdate) => {
          if (update.sessionUpdate === "agent_message_chunk") {
            const c = update.content as { type?: string; text?: string } | undefined;
            if (c?.type === "text" && typeof c.text === "string") {
              replyText += c.text;
            }
          } else if (update.sessionUpdate === "tool_call_update") {
            const rawOut = typeof update.rawOutput === "string" ? update.rawOutput : "";
            if (rawOut) {
              observedToolPaths.push(...extractImagePathsFromText(rawOut));
            }
          }
        },
      );

      const onAbort = () => {
        this.acpClient.cancel(sessionId);
      };
      if (input.abortSignal) {
        if (input.abortSignal.aborted) {
          unsubscribe();
          await this.acpClient.closeSession(sessionId);
          throw new Error("Image generation aborted");
        }
        input.abortSignal.addEventListener("abort", onAbort, { once: true });
      }

      try {
        if (sessionRes.models?.currentModelId !== this.orchestratorModel) {
          try {
            await this.acpClient.setModel(sessionId, this.orchestratorModel);
          } catch {
            // Fall back to default model if orchestrator model is unavailable on this plan
          }
        }

        const instructions: string[] = [
          count > 1
            ? `Generate ${count} distinct images by calling \`generate_image\` ${count} times.`
            : "Generate 1 image by calling `generate_image` once.",
          `Prompt: ${promptText}`,
        ];
        if (aspectRatio) {
          instructions.push(`AspectRatio: ${aspectRatio}`);
        }
        if (referencePaths.length > 0) {
          instructions.push(
            `Reference/input images (pass these exact absolute paths via ImagePaths): ${JSON.stringify(referencePaths)}`,
          );
        }
        instructions.push(
          'Reply ONLY with JSON: {"paths": ["/absolute/path/to/generated/image"]}.',
        );

        const promptRes = await this.acpClient.prompt(sessionId, [
          { type: "text", text: instructions.join("\n") },
        ]);

        // Collect candidate file paths from tool output, model JSON reply, and brain directory fallback.
        // Only accept regular non-symlink image files inside this session's brain directory.
        const candidates = [
          ...observedToolPaths,
          ...extractImagePathsFromText(replyText),
        ];
        const existingPaths: string[] = [];
        for (const p of new Set(candidates)) {
          const verified = resolveVerifiedBrainArtifactPath(p, sessionId);
          if (verified) existingPaths.push(verified);
        }
        if (existingPaths.length === 0) {
          const scanned = await scanBrainDirForImages(sessionId);
          for (const p of scanned) {
            const verified = resolveVerifiedBrainArtifactPath(p, sessionId);
            if (verified) existingPaths.push(verified);
          }
        }

        const artifacts: GeneratedImageArtifact[] = [];
        for (const filePath of existingPaths) {
          if (artifacts.length >= count) break;
          const bytes = new Uint8Array(await fsp.readFile(filePath));
          if (!hasValidImageMagic(bytes)) continue;
          const meta = detectImageMeta(bytes, filePath);
          artifacts.push({
            bytes,
            sourcePath: filePath,
            mimeType: meta.mimeType,
            extension: meta.extension,
            width: meta.width,
            height: meta.height,
          });
        }

        if (artifacts.length === 0) {
          throw new Error("Nano Banana did not produce a valid image artifact");
        }

        return {
          images: artifacts,
          usage: promptRes.usage,
        };
      } finally {
        if (input.abortSignal) {
          input.abortSignal.removeEventListener("abort", onAbort);
        }
        unsubscribe();
        await this.acpClient.closeSession(sessionId);
      }
    } finally {
      this.activeCalls = Math.max(0, this.activeCalls - 1);
      this.lastActivityAt = Date.now();
      if (tempInputDir) {
        await fsp.rm(tempInputDir, { recursive: true, force: true }).catch(() => {});
      }
    }
  }

  async dispose(): Promise<void> {
    if (this.idleTimer) {
      clearInterval(this.idleTimer);
      this.idleTimer = null;
    }
    await this.acpClient.dispose();
  }
}

export interface ImageBridgeRequestPayload {
  model?: string;
  prompt?: string;
  n?: number;
  aspect?: string;
  resolution?: string;
  images?: Array<{
    data: string;
    mediaType?: string;
  }>;
}

const IMAGE_BRIDGE_TOKEN_HEADER = "x-agy-image-token";
const MAX_IMAGE_BRIDGE_BODY_BYTES = 64 * 1024 * 1024;

function constantTimeTokenMatch(provided: string, expected: string): boolean {
  const a = Buffer.from(provided);
  const b = Buffer.from(expected);
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

/**
 * Local loopback HTTP endpoint exposing `NanoBananaGenerator` to OpenCode's native
 * `@opencode/ai` `ModelResolver.resolveImage` (`src/image-provider.ts`).
 *
 * Binds `127.0.0.1:0` with a per-instance random token header; spawns zero child
 * processes until an actual image generation request arrives.
 */
export class ImageBridgeServer {
  private readonly generator: NanoBananaGenerator;
  private readonly tokenValue: string;
  private server: http.Server | null = null;
  private port = 0;

  constructor(generator: NanoBananaGenerator) {
    this.generator = generator;
    this.tokenValue = crypto.randomBytes(32).toString("hex");
  }

  get token(): string {
    return this.tokenValue;
  }

  get baseUrl(): string {
    if (!this.port) {
      throw new Error("ImageBridgeServer has not been started");
    }
    return `http://127.0.0.1:${this.port}`;
  }

  async start(): Promise<{ baseUrl: string; token: string }> {
    if (this.server) {
      return { baseUrl: this.baseUrl, token: this.tokenValue };
    }

    const server = http.createServer((req, res) => {
      void this.handleRequest(req, res).catch(() => {
        if (!res.headersSent && !res.writableEnded) {
          this.sendJson(res, 500, {
            error: {
              type: "server_error",
              code: "server_error",
              message: "Image bridge request failed",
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

    const addr = server.address() as AddressInfo | null;
    if (!addr || typeof addr.port !== "number") {
      server.close();
      throw new Error("Failed to bind ImageBridgeServer loopback port");
    }

    server.unref();
    this.server = server;
    this.port = addr.port;
    return { baseUrl: this.baseUrl, token: this.tokenValue };
  }

  private async handleRequest(
    req: http.IncomingMessage,
    res: http.ServerResponse,
  ): Promise<void> {
    const rawHeader = req.headers[IMAGE_BRIDGE_TOKEN_HEADER];
    const providedToken = Array.isArray(rawHeader) ? rawHeader[0] : rawHeader;
    if (!providedToken || !constantTimeTokenMatch(providedToken, this.tokenValue)) {
      this.sendJson(res, 401, { error: { message: "Unauthorized" } });
      return;
    }

    const reqPath = (req.url || "").split("?")[0];
    if (req.method !== "POST" || reqPath !== "/generate") {
      this.sendJson(res, 404, { error: { message: "Not found" } });
      return;
    }

    const contentLength = Number(req.headers["content-length"]);
    if (Number.isFinite(contentLength) && contentLength > MAX_IMAGE_BRIDGE_BODY_BYTES) {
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

    let rawBody: string;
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

    let payload: ImageBridgeRequestPayload;
    try {
      const parsed: unknown = JSON.parse(rawBody);
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        this.sendJson(res, 400, {
          error: {
            type: "invalid_request_error",
            code: "invalid_json",
            message: "Request body must be a JSON object",
          },
        });
        return;
      }
      payload = parsed as ImageBridgeRequestPayload;
    } catch {
      this.sendJson(res, 400, {
        error: {
          type: "invalid_request_error",
          code: "invalid_json",
          message: "Invalid JSON request body",
        },
      });
      return;
    }

    const prompt = typeof payload.prompt === "string" ? payload.prompt.trim() : "";
    if (!prompt) {
      this.sendJson(res, 400, {
        error: { message: "Image generation prompt must not be empty" },
      });
      return;
    }

    const inputFiles: ImageModelV3File[] = [];
    if (Array.isArray(payload.images)) {
      for (const img of payload.images) {
        if (typeof img?.data === "string" && img.data.length > 0) {
          const data = img.data.replace(/^data:image\/(?:jpeg|png|webp);base64,/i, "");
          if (!hasValidImageMagic(Buffer.from(data.slice(0, 16), "base64"))) {
            this.sendJson(res, 400, { error: { message: "Unsupported reference image" } });
            return;
          }
          inputFiles.push({
            type: "file",
            data,
            mediaType:
              typeof img.mediaType === "string" && img.mediaType
                ? img.mediaType
                : "image/png",
          });
        }
      }
    }

    const abortController = new AbortController();
    const onClose = () => {
      if (!res.writableEnded) {
        abortController.abort();
      }
    };
    res.once("close", onClose);

    try {
      const result = await this.generator.generate({
        prompt,
        n: typeof payload.n === "number" ? payload.n : 1,
        aspectRatio: typeof payload.aspect === "string" ? payload.aspect : undefined,
        inputFiles: inputFiles.length > 0 ? inputFiles : undefined,
        abortSignal: abortController.signal,
      });

      this.sendJson(res, 200, {
        images: result.images.map((img) => ({
          data: Buffer.from(img.bytes).toString("base64"),
          mimeType: img.mimeType,
          width: img.width,
          height: img.height,
        })),
        usage: result.usage
          ? {
              inputTokens: result.usage.inputTokens,
              outputTokens: result.usage.outputTokens,
            }
          : undefined,
      });
    } catch (err) {
      const classified = classifyAgyError(err);
      if (!res.writableEnded) {
        this.sendJson(res, classified.status, {
          error: {
            type: classified.type,
            code: classified.code,
            message: classified.message,
          },
        });
      }
    } finally {
      res.off("close", onClose);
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
        if (total > MAX_IMAGE_BRIDGE_BODY_BYTES) {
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
    const server = this.server;
    this.server = null;
    this.port = 0;
    if (!server) return;
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
    });
  }
}

export class AgyImageModel implements ImageModelV3 {
  readonly specificationVersion = "v3" as const;
  readonly provider = PROVIDER_ID;
  readonly modelId: string;
  readonly maxImagesPerCall = 4;

  private readonly generator: NanoBananaGenerator;

  constructor(modelId: string = IMAGE_MODEL_ID, generator: NanoBananaGenerator) {
    this.modelId = modelId;
    this.generator = generator;
  }

  async doGenerate(options: ImageModelV3CallOptions): Promise<{
    images: Array<Uint8Array>;
    warnings: Array<SharedV3Warning>;
    response: {
      timestamp: Date;
      modelId: string;
      headers: Record<string, string> | undefined;
    };
    usage?: ImageModelV3Usage;
  }> {
    const warnings: SharedV3Warning[] = [];
    if (options.seed !== undefined) {
      warnings.push({
        type: "unsupported",
        feature: "seed",
        details: "Nano Banana via agy does not expose explicit seed control.",
      });
    }
    if (options.mask !== undefined) {
      warnings.push({
        type: "unsupported",
        feature: "mask",
        details: "Nano Banana uses natural-language edit prompts with reference images instead of binary masks.",
      });
    }

    const res = await this.generator.generate({
      prompt: options.prompt ?? "Edit or enhance the provided image.",
      n: options.n,
      aspectRatio: options.aspectRatio,
      size: options.size,
      inputFiles: options.files,
      abortSignal: options.abortSignal,
    });

    const usage: ImageModelV3Usage | undefined = res.usage
      ? {
          inputTokens: res.usage.inputTokens,
          outputTokens: res.usage.outputTokens,
          totalTokens: res.usage.totalTokens,
        }
      : undefined;

    return {
      images: res.images.map((img) => img.bytes),
      warnings,
      response: {
        timestamp: new Date(),
        modelId: this.modelId,
        headers: {
          "x-agy-request-id": crypto.randomUUID(),
        },
      },
      usage,
    };
  }
}
