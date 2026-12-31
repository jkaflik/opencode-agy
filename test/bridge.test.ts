import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, it } from "node:test";
import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3FunctionTool,
  LanguageModelV3Prompt,
  LanguageModelV3StreamPart,
} from "@ai-sdk/provider";
import { Effect } from "effect";
import {
  buildBridgeAgentMarkdown,
  buildImageBridgeAgentMarkdown,
  ensureBridgeAgent,
  ensureImageBridgeAgent,
} from "../src/agent-setup.ts";
import {
  ImageBridgeServer,
  detectImageMeta,
  inferAspectRatio,
  pickNonOverwritePath,
} from "../src/image-model.ts";
import { model as createAgyImageProviderModel } from "../src/image-provider.ts";
import { createAgy } from "../src/index.ts";
import { McpBridgeServer, sanitizeInputSchema } from "../src/mcp-bridge.ts";
import { ModelCatalog, parseAcpModelCatalog } from "../src/model-catalog.ts";
import {
  buildHistoryReplayBlocks,
  buildSystemPromptAppend,
  convertToolResultOutput,
} from "../src/prompt-converter.ts";
import {
  ResponsesBridgeServer,
  classifyAgyError,
} from "../src/responses-bridge.ts";
import {
  appendTrailingUserMessagesToToolResult,
  computeStepUsageDelta,
  detectAgyInlineError,
  extractMidTurnToolContinuation,
} from "../src/session-manager.ts";

describe("agent-setup", () => {
  it("creates and idempotently preserves managed bridge agent markdown", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "opencode-agy-agent-"));
    try {
      const p1 = ensureBridgeAgent({ agentsDir: dir });
      const content = fs.readFileSync(p1, "utf8");
      assert.equal(content, buildBridgeAgentMarkdown());
      assert.match(content, /tools:\s*\[\]/);

      // Idempotent second call
      const p2 = ensureBridgeAgent({ agentsDir: dir });
      assert.equal(p2, p1);

      const imgPath = ensureImageBridgeAgent({ agentsDir: dir });
      const imgContent = fs.readFileSync(imgPath, "utf8");
      assert.equal(imgContent, buildImageBridgeAgentMarkdown());
      assert.match(imgContent, /generate_image/);
      fs.writeFileSync(imgPath, "custom");
      assert.throws(() => ensureImageBridgeAgent({ agentsDir: dir }), /Unmanaged/);
      assert.equal(fs.readFileSync(imgPath, "utf8"), "custom");
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("model-catalog", () => {
  it("groups ACP models by base ID and resolves variants", () => {
    const models = parseAcpModelCatalog({
      sessionId: "s1",
      models: {
        availableModels: [
          { modelId: "gemini-4-neon-high", name: "Gemini Neon (High)" },
          { modelId: "gemini-4-neon-low", name: "Gemini Neon (Low)" },
          { modelId: "gemini-4-neon-xhigh", name: "Gemini Neon (XHigh)" },
          { modelId: "gemini-pro-orchestrator-neon", name: "Orchestrator (Neon)" },
        ],
      },
      configOptions: [
        {
          id: "model",
          name: "Model",
          type: "select",
          options: [
            { value: "gemini-4-neon", name: "Gemini Neon" },
            { value: "gemini-pro-orchestrator-neon", name: "Orchestrator (Neon)" },
          ],
        },
      ],
    });

    const neon = models.find((m) => m.id === "gemini-4-neon");
    assert.ok(neon);
    assert.equal(neon.name, "Gemini Neon");
    assert.deepEqual(
      neon.variants.map((v) => v.id),
      ["low", "high", "xhigh"],
    );
    assert.equal(neon.defaultAcpModelId, "gemini-4-neon-high");

    const catalog = new ModelCatalog({ persist: false });
    catalog.updateFromSessionNew({
      sessionId: "s1",
      models: {
        availableModels: [
          { modelId: "gemini-4-neon-high", name: "Gemini Neon (High)" },
          { modelId: "gemini-4-neon-low", name: "Gemini Neon (Low)" },
        ],
      },
    });
    assert.equal(catalog.resolveAcpModelId("gemini-4-neon", "low"), "gemini-4-neon-low");
    assert.equal(catalog.resolveAcpModelId("gemini-4-neon"), "gemini-4-neon-high");
    assert.equal(catalog.resolveAcpModelId("gemini-4-neon-low"), "gemini-4-neon-low");
  });
});

describe("prompt-converter", () => {
  it("includes tool name mapping in systemPromptAppend", () => {
    const tools: LanguageModelV3FunctionTool[] = [
      {
        type: "function",
        name: "execute",
        description: "Run PsychoScript code",
        inputSchema: { type: "object", properties: { code: { type: "string" } } },
      },
    ];
    const appended = buildSystemPromptAppend("Follow AGENTS.md", tools);
    assert.match(appended, /Bridged OpenCode tools: `execute`/);
    assert.match(appended, /mcp_opencode_/);
    assert.match(appended, /Follow AGENTS\.md/);
  });

  it("converts tool result outputs including denied and errors", () => {
    assert.deepEqual(convertToolResultOutput({ type: "text", value: "ok" }), {
      content: [{ type: "text", text: "ok" }],
    });
    const denied = convertToolResultOutput({ type: "execution-denied", reason: "nope" });
    assert.equal(denied.isError, true);
    assert.match(denied.content[0]!.text!, /nope/);
  });

  it("builds history replay blocks for multi-turn handoff", () => {
    const prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Hi" }] },
      { role: "assistant", content: [{ type: "text", text: "Hello!" }] },
      { role: "user", content: [{ type: "text", text: "Next question" }] },
    ];
    const blocks = buildHistoryReplayBlocks(prompt);
    assert.equal(blocks.length, 2);
    assert.match(blocks[0]!.text!, /<conversation_history>/);
    assert.equal(blocks[1]!.text, "Next question");
  });

  it("caps massive history replay below Antigravity input truncation limit while preserving final compaction prompt", () => {
    const hugeBlob = "x".repeat(50_000);
    const prompt: LanguageModelV3Prompt = [
      {
        role: "user",
        content: [{ type: "text", text: "<conversation-checkpoint>\nKeep this summary.\n</conversation-checkpoint>" }],
      },
      ...Array.from({ length: 12 }, (_, i) => ({
        role: "tool" as const,
        content: [
          {
            type: "tool-result" as const,
            toolCallId: `c_${i}`,
            toolName: "read",
            output: { type: "text" as const, value: `FILE_${i}_${hugeBlob}` },
          },
        ],
      })),
      {
        role: "user",
        content: [{ type: "text", text: "REQUIRED_COMPACTION_TEMPLATE_MARKER" }],
      },
    ];

    const blocks = buildHistoryReplayBlocks(prompt, { isAuxiliary: true });
    const totalLen = blocks.reduce((sum, b) => sum + (b.text?.length ?? 0), 0);
    assert.ok(totalLen < 145_000, `Expected totalLen < 145000, got ${totalLen}`);
    assert.match(blocks[0]!.text!, /Keep this summary/);
    assert.equal(blocks[blocks.length - 1]!.text, "REQUIRED_COMPACTION_TEMPLATE_MARKER");
  });

  it("computes per-step token deltas from cumulative Antigravity turnUsage", () => {
    const step1 = computeStepUsageDelta(
      { inputTokens: 0, outputTokens: 0, cachedReadTokens: 0, cachedWriteTokens: 0, thoughtTokens: 0 },
      { inputTokens: 3880, cachedReadTokens: 0, cachedWriteTokens: 0, outputTokens: 178, thoughtTokens: 95 },
    );
    assert.deepEqual(step1.delta, {
      inputTokens: 3880,
      cachedReadTokens: 0,
      cachedWriteTokens: 0,
      outputTokens: 178,
      thoughtTokens: 95,
      totalTokens: 4058,
    });

    const step2 = computeStepUsageDelta(step1.next, {
      inputTokens: 6392,
      cachedReadTokens: 1616,
      cachedWriteTokens: 0,
      outputTokens: 370,
      thoughtTokens: 124,
    });
    assert.deepEqual(step2.delta, {
      inputTokens: 4128,
      cachedReadTokens: 1616,
      cachedWriteTokens: 0,
      outputTokens: 192,
      thoughtTokens: 29,
      totalTokens: 4320,
    });

    // Identical follow-up snapshot emits no duplicate usage
    const dup = computeStepUsageDelta(step2.next, {
      inputTokens: 6392,
      cachedReadTokens: 1616,
      cachedWriteTokens: 0,
      outputTokens: 370,
      thoughtTokens: 124,
    });
    assert.equal(dup.delta, undefined);
  });
});

describe("image-model helpers", () => {
  it("infers aspect ratios from explicit values or WxH sizes", () => {
    assert.equal(inferAspectRatio("16:9", "1024x1024"), "16:9");
    assert.equal(inferAspectRatio(undefined, "1024x1024"), "1:1");
    assert.equal(inferAspectRatio(undefined, "1672x941"), "16:9");
    assert.equal(inferAspectRatio(undefined, "941x1672"), "9:16");
    assert.equal(inferAspectRatio(undefined, "1536x1024"), "3:2");
  });

  it("detects PNG and JPEG dimensions and avoids overwriting existing files", async () => {
    // Minimal 24-byte PNG header with 320x240 IHDR
    const png = new Uint8Array(24);
    png.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const view = new DataView(png.buffer);
    view.setUint32(16, 320, false);
    view.setUint32(20, 240, false);
    assert.deepEqual(detectImageMeta(png), {
      mimeType: "image/png",
      extension: ".png",
      width: 320,
      height: 240,
    });

    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "opencode-agy-img-path-"));
    try {
      const target = path.join(tmpDir, "hero.jpg");
      assert.equal(await pickNonOverwritePath(target), target);
      fs.writeFileSync(target, "existing");
      assert.equal(await pickNonOverwritePath(target), path.join(tmpDir, "hero-v2.jpg"));
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe("mcp-bridge", () => {
  it("exposes alwaysLoad tools, suspends tools/call, sends SSE progress heartbeats, and resolves cleanly", async () => {
    const bridge = new McpBridgeServer({ progressHeartbeatMs: 50 });
    const tools: LanguageModelV3FunctionTool[] = [
      {
        type: "function",
        name: "execute",
        description: "Run code",
        inputSchema: {
          type: "object",
          properties: { code: { type: "string" } },
          required: ["code"],
        },
      },
    ];

    let capturedCall: { toolCallId: string; toolName: string; args: Record<string, unknown> } | null = null;
    const url = await bridge.registerRoute("route-1", tools, (call) => {
      capturedCall = call;
      setTimeout(() => {
        bridge.resolveToolCall("route-1", call.toolCallId, {
          content: [{ type: "text", text: "RESULT_OK" }],
        });
      }, 130);
    });

    try {
      // 1. tools/list check
      const listRes = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      });
      const listJson = (await listRes.json()) as any;
      assert.equal(listJson.result.tools.length, 1);
      assert.equal(listJson.result.tools[0].name, "execute");
      assert.equal(listJson.result.tools[0]._meta["antigravity/alwaysLoad"], true);

      // 2. tools/call with SSE progressToken
      const callRes = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 2,
          method: "tools/call",
          params: {
            name: "execute",
            arguments: { code: "return 1 + 1" },
            _meta: { progressToken: "tok-1" },
          },
        }),
      });

      assert.match(callRes.headers.get("content-type") || "", /text\/event-stream/);
      const body = await callRes.text();
      assert.match(body, /notifications\/progress/);
      assert.match(body, /RESULT_OK/);
      assert.ok(capturedCall);
      assert.equal((capturedCall as any).toolName, "execute");
    } finally {
      await bridge.dispose();
    }
  });

  it("recursively strips empty-string and null enum entries so Gemini accepts MCP tool schemas", () => {
    const raw = {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      type: "object",
      properties: {
        on_expire: {
          type: "string",
          enum: ["", "tombstone", "demote", "anonymize"],
          default: "",
        },
        sensitivity: {
          type: "string",
          enum: ["", "low", "medium", "high"],
        },
        onlyEmpty: {
          type: "string",
          enum: ["", null],
        },
        nested: {
          type: "object",
          properties: {
            recipe: {
              type: "string",
              enum: ["", "fast", "balanced"],
            },
          },
          additionalProperties: {
            type: "string",
            enum: ["", "a"],
          },
        },
        list: {
          type: "array",
          items: {
            anyOf: [
              { type: "string", enum: ["", "x", "y"] },
              { type: "string", const: "" },
            ],
          },
        },
      },
    };

    const sanitized = sanitizeInputSchema(raw) as any;
    assert.equal(sanitized.$schema, undefined);
    assert.deepEqual(sanitized.properties.on_expire.enum, ["tombstone", "demote", "anonymize"]);
    assert.equal(sanitized.properties.on_expire.default, undefined);
    assert.deepEqual(sanitized.properties.sensitivity.enum, ["low", "medium", "high"]);
    assert.equal(sanitized.properties.onlyEmpty.enum, undefined);
    assert.deepEqual(sanitized.properties.nested.properties.recipe.enum, ["fast", "balanced"]);
    assert.deepEqual(sanitized.properties.nested.additionalProperties.enum, ["a"]);
    assert.deepEqual(sanitized.properties.list.items.anyOf[0].enum, ["x", "y"]);
    assert.equal(sanitized.properties.list.items.anyOf[1].const, undefined);
    // Original schema must not be mutated
    assert.deepEqual(raw.properties.on_expire.enum, ["", "tombstone", "demote", "anonymize"]);
  });

  it("detects inline ACP warning errors without flagging normal assistant replies", () => {
    const invalidArg = detectAgyInlineError(
      "\n⚠ INVALID_ARGUMENT (code 400): * GenerateContentRequest.tools[0].function_declarations[10].parameters.properties[on_expire].enum[0]: cannot be empty",
    );
    assert.ok(invalidArg);
    assert.match(invalidArg, /^INVALID_ARGUMENT \(code 400\)/);
    assert.equal(classifyAgyError(new Error(invalidArg)).status, 400);

    const quota = detectAgyInlineError(
      "\n⚠ RESOURCE_EXHAUSTED (code 429): Quota exceeded",
    );
    assert.ok(quota);
    assert.equal(classifyAgyError(new Error(quota)).status, 429);

    assert.equal(
      detectAgyInlineError("Tak, jak najbardziej. ⚠ Uwaga na ciśnienie wody."),
      null,
    );
    assert.equal(
      detectAgyInlineError("⚠ Uwaga: pamiętaj o wyłączeniu zasilania."),
      null,
    );
  });
});

describe("mid-turn synthetic / trailing user message continuation", () => {
  it("preserves trailing background-result user messages after a suspended tool result", () => {
    const prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Run diagnostics" }] },
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: "call_read_1",
            toolName: "read",
            input: { path: "foo.txt" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call_read_1",
            toolName: "read",
            output: { type: "text", value: "file contents" },
          },
        ],
      },
      {
        role: "user",
        content: [
          {
            type: "text",
            text: '<background-result kind="shell" id="sh_1" state="completed">Exit code: 1</background-result>',
          },
        ],
      },
    ];

    const cont = extractMidTurnToolContinuation(prompt, ["call_read_1"]);
    assert.equal(cont.matchingResults.length, 1);
    assert.equal(cont.matchingResults[0]!.toolCallId, "call_read_1");
    assert.equal(cont.trailingUserMessages.length, 1);
    assert.equal(cont.lastTrailingUserIndex, 3);

    const combined = appendTrailingUserMessagesToToolResult(
      convertToolResultOutput(cont.matchingResults[0]!.output),
      cont.trailingUserMessages,
    );
    const joinedText = combined.content
      .filter((c) => c.type === "text")
      .map((c) => c.text)
      .join("");
    assert.match(joinedText, /file contents/);
    assert.match(joinedText, /Exit code: 1/);
  });

  it("does not match stale tool results behind a newer assistant message", () => {
    const prompt: LanguageModelV3Prompt = [
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "call_old",
            toolName: "read",
            output: { type: "text", value: "old" },
          },
        ],
      },
      { role: "assistant", content: [{ type: "text", text: "done" }] },
      { role: "user", content: [{ type: "text", text: "next turn" }] },
    ];

    const cont = extractMidTurnToolContinuation(prompt, ["call_old"]);
    assert.equal(cont.matchingResults.length, 0);
    assert.equal(cont.trailingUserMessages.length, 0);
  });
});

describe("native OpenCode image provider and loopback ImageBridgeServer", () => {
  it("enforces token auth, serializes reference images, and decodes base64 output", async () => {
    const fakePng = new Uint8Array([
      0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
      0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
      0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00, 0x10,
    ]);
    let seenInput: any = null;
    const stubGenerator = {
      async generate(input: any) {
        seenInput = input;
        return {
          images: [
            {
              bytes: fakePng,
              sourcePath: "/tmp/fake.png",
              mimeType: "image/png",
              extension: ".png",
              width: 32,
              height: 16,
            },
          ],
          usage: { inputTokens: 120, outputTokens: 15 },
        };
      },
    };

    const server = new ImageBridgeServer(stubGenerator as any);
    const { baseUrl, token } = await server.start();

    try {
      // 1. Unauthorized request is rejected
      const unauth = await fetch(`${baseUrl}/generate`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ prompt: "banana" }),
      });
      assert.equal(unauth.status, 401);

      // 2. Native OpenCode image provider builds valid inline protocol request & decodes response
      const providerModel = createAgyImageProviderModel("nano-banana", {
        baseURL: baseUrl,
        headers: { "x-agy-image-token": token },
      });
      assert.equal(providerModel.kind, "image");
      assert.equal(providerModel.provider, "agy");
      assert.equal(providerModel.auth.type, "none");

      const encoded = Effect.runSync(
        providerModel.api.protocol.body.from({
          prompt: "yellow banana icon",
          n: 1,
          aspect: "16:9",
          images: [
            {
              mediaType: "image/png",
              source: { type: "bytes", data: fakePng, mediaType: "image/png" },
            },
          ],
        }),
      );
      assert.equal(encoded.type, "json");

      const res = await fetch(`${baseUrl}${providerModel.api.path}`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...(providerModel.options?.http?.headers ?? {}),
        },
        body: JSON.stringify(encoded.value),
      });
      assert.equal(res.status, 200);
      const bodyJson = await res.json();

      const decoded = Effect.runSync(
        providerModel.api.protocol.response.decode({
          json: Effect.succeed(bodyJson),
        }),
      );
      assert.equal(decoded.images.length, 1);
      assert.equal(decoded.images[0]!.source.type, "base64");
      assert.equal(decoded.images[0]!.mediaType, "image/png");
      assert.equal(decoded.images[0]!.info?.width, 32);
      assert.equal(decoded.usage?.inputTokens, 120);
      assert.equal(seenInput.prompt, "yellow banana icon");
      assert.equal(seenInput.aspectRatio, "16:9");
      assert.equal(seenInput.inputFiles.length, 1);
    } finally {
      await server.close();
    }
  });
});

describe("ResponsesBridgeServer", () => {
  const makeFakeModel = (
    handler: (
      modelId: string,
      options: LanguageModelV3CallOptions,
    ) => Promise<LanguageModelV3StreamPart[]>,
  ) => {
    return (modelId: string): LanguageModelV3 => ({
      specificationVersion: "v3",
      provider: "agy",
      modelId,
      supportedUrls: {},
      async doGenerate() {
        throw new Error("not used");
      },
      async doStream(options) {
        const parts = await handler(modelId, options);
        return {
          stream: new ReadableStream<LanguageModelV3StreamPart>({
            start(controller) {
              for (const part of parts) controller.enqueue(part);
              controller.close();
            },
          }),
        };
      },
    });
  };

  it("enforces Bearer and x-agy-token authentication", async () => {
    const server = new ResponsesBridgeServer(
      makeFakeModel(async () => [
        { type: "text-delta", id: "t1", delta: "ok" },
        {
          type: "finish",
          finishReason: { unified: "stop", raw: "end_turn" },
          usage: {
            inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 },
            outputTokens: { total: 1, text: 1, reasoning: 0 },
          },
        },
      ]),
    );
    const { baseUrl, token } = await server.start();
    try {
      const unauth = await fetch(`${baseUrl}/responses`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "gemini-helium", input: "hi", stream: false }),
      });
      assert.equal(unauth.status, 401);

      const bearer = await fetch(`${baseUrl}/responses`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ model: "gemini-helium", input: "hi", stream: false }),
      });
      assert.equal(bearer.status, 200);

      const headerAuth = await fetch(`${baseUrl}/responses`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-agy-token": token,
        },
        body: JSON.stringify({ model: "gemini-helium", input: "hi", stream: false }),
      });
      assert.equal(headerAuth.status, 200);
    } finally {
      await server.close();
    }
  });

  it("streams SSE reasoning, text, tool calls, usage, and propagates prompt_cache_key + variants", async () => {
    const seen: Array<{ modelId: string; options: LanguageModelV3CallOptions }> = [];
    const server = new ResponsesBridgeServer(
      makeFakeModel(async (modelId, options) => {
        seen.push({ modelId, options });
        return [
          { type: "stream-start", warnings: [] },
          { type: "reasoning-start", id: "r1" },
          { type: "reasoning-delta", id: "r1", delta: "thinking..." },
          { type: "reasoning-end", id: "r1" },
          { type: "text-start", id: "t1" },
          { type: "text-delta", id: "t1", delta: "Hello " },
          { type: "text-delta", id: "t1", delta: "world" },
          { type: "text-end", id: "t1" },
          {
            type: "tool-call",
            toolCallId: "call_abc",
            toolName: "read",
            input: JSON.stringify({ path: "README.md" }),
          },
          {
            type: "finish",
            finishReason: { unified: "tool-calls", raw: "tool_calls" },
            usage: {
              inputTokens: { total: 42, noCache: 32, cacheRead: 10, cacheWrite: 0 },
              outputTokens: { total: 18, text: 12, reasoning: 6 },
            },
          },
        ];
      }),
    );

    const { baseUrl, token } = await server.start();
    try {
      const res = await fetch(`${baseUrl}/responses`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          model: "gemini-4-neon",
          stream: true,
          prompt_cache_key: "gw:alice:thread-1",
          reasoning: { effort: "high" },
          instructions: "Be concise.",
          tools: [
            {
              type: "function",
              name: "read",
              description: "Read file",
              parameters: { type: "object", properties: { path: { type: "string" } } },
            },
          ],
          input: [
            {
              type: "message",
              role: "user",
              content: [
                { type: "input_text", text: "Check README" },
                {
                  type: "input_image",
                  image_url: "data:image/png;base64,iVBORw0KGgo=",
                },
              ],
            },
            {
              type: "function_call",
              call_id: "call_prev",
              name: "read",
              arguments: JSON.stringify({ path: "a.txt" }),
            },
            {
              type: "function_call_output",
              call_id: "call_prev",
              output: "contents of a.txt",
            },
          ],
        }),
      });

      assert.equal(res.status, 200);
      assert.match(res.headers.get("content-type") ?? "", /text\/event-stream/);
      const sse = await res.text();
      const events = sse
        .split("\n\n")
        .filter((chunk) => chunk.includes("data: "))
        .map((chunk) => {
          const dataLine = chunk
            .split("\n")
            .find((l) => l.startsWith("data: "));
          return JSON.parse(dataLine!.slice("data: ".length));
        });

      assert.equal(events[0].type, "response.created");
      assert.ok(events.some((e) => e.type === "response.reasoning_summary_text.delta" && e.delta === "thinking..."));
      assert.ok(events.some((e) => e.type === "response.output_text.delta" && e.delta === "Hello "));
      assert.ok(events.some((e) => e.type === "response.output_text.delta" && e.delta === "world"));
      assert.ok(
        events.some(
          (e) =>
            e.type === "response.output_item.done" &&
            e.item?.type === "function_call" &&
            e.item?.call_id === "call_abc" &&
            e.item?.name === "read",
        ),
      );
      const completed = events.find((e) => e.type === "response.completed");
      assert.ok(completed);
      assert.equal(completed.response.usage.input_tokens, 42);
      assert.equal(completed.response.usage.input_tokens_details.cached_tokens, 10);
      assert.equal(completed.response.usage.output_tokens, 18);
      assert.equal(completed.response.usage.output_tokens_details.reasoning_tokens, 6);

      assert.equal(seen.length, 1);
      assert.equal(seen[0]!.modelId, "gemini-4-neon");
      assert.equal(seen[0]!.options.headers?.["x-opencode-session-id"], "gw:alice:thread-1");
      assert.equal(seen[0]!.options.headers?.["x-opencode-variant"], "high");
      assert.equal(seen[0]!.options.tools?.length, 1);
      assert.equal(seen[0]!.options.prompt[0]?.role, "system");
      assert.equal(seen[0]!.options.prompt[1]?.role, "user");
      assert.equal(seen[0]!.options.prompt[2]?.role, "assistant");
      assert.equal(seen[0]!.options.prompt[3]?.role, "tool");
    } finally {
      await server.close();
    }
  });

  it("returns non-200 HTTP status for early stream errors and classifies quota vs rate-limit safely", async () => {
    assert.equal(classifyAgyError(new Error("401 unauthenticated /secret/path")).status, 401);
    assert.ok(!classifyAgyError(new Error("401 unauthenticated /secret/path")).message.includes("/secret/path"));
    assert.equal(classifyAgyError(new Error("RESOURCE_EXHAUSTED quota exceeded")).code, "provider_limit_reached");
    assert.equal(classifyAgyError(new Error("rate limit reached")).code, "rate_limit_exceeded");
    assert.equal(classifyAgyError(new Error("429 too many requests")).code, "rate_limit_exceeded");
    assert.equal(classifyAgyError(new Error("503 overloaded stderr: /private/key")).status, 503);
    assert.ok(!classifyAgyError(new Error("503 overloaded stderr: /private/key")).message.includes("/private/key"));

    const server = new ResponsesBridgeServer(
      makeFakeModel(async () => [
        { type: "stream-start", warnings: [] },
        { type: "error", error: new Error("RESOURCE_EXHAUSTED: daily quota reached /secret") },
      ]),
    );
    const { baseUrl, token } = await server.start();
    try {
      const res = await fetch(`${baseUrl}/responses`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ model: "gemini-helium", input: "hi", stream: true }),
      });
      assert.equal(res.status, 429);
      const body = (await res.json()) as { error?: { code?: string; type?: string; message?: string } };
      assert.equal(body.error?.code, "provider_limit_reached");
      assert.equal(body.error?.type, "insufficient_quota");
      assert.ok(!body.error?.message?.includes("/secret"));
    } finally {
      await server.close();
    }
  });

  it("respects tool_choice none and emits response.failed on unexpected EOF", async () => {
    let seenTools: unknown = "unset";
    const server = new ResponsesBridgeServer(
      makeFakeModel(async (_modelId, options) => {
        seenTools = options.tools;
        return [
          { type: "text-start", id: "t1" },
          { type: "text-delta", id: "t1", delta: "partial" },
        ];
      }),
    );
    const { baseUrl, token } = await server.start();
    try {
      const res = await fetch(`${baseUrl}/responses`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          model: "gemini-helium",
          input: "hi",
          stream: true,
          tool_choice: "none",
          tools: [{ type: "function", name: "read", parameters: { type: "object", properties: {} } }],
        }),
      });
      assert.equal(res.status, 200);
      assert.equal(seenTools, undefined);
      const sse = await res.text();
      assert.match(sse, /event: response\.failed/);
    } finally {
      await server.close();
    }
  });

  it("propagates client disconnect to abortSignal", async () => {
    let aborted = false;
    const server = new ResponsesBridgeServer(
      (modelId): LanguageModelV3 => ({
        specificationVersion: "v3",
        provider: "agy",
        modelId,
        supportedUrls: {},
        async doGenerate() {
          throw new Error("not used");
        },
        async doStream(options) {
          return {
            stream: new ReadableStream<LanguageModelV3StreamPart>({
              start(controller) {
                options.abortSignal?.addEventListener("abort", () => {
                  aborted = true;
                  try {
                    controller.close();
                  } catch {
                    // ignore
                  }
                });
              },
            }),
          };
        },
      }),
    );

    const { baseUrl, token } = await server.start();
    try {
      const ac = new AbortController();
      setTimeout(() => ac.abort(), 50);
      await assert.rejects(
        () =>
          fetch(`${baseUrl}/responses`, {
            method: "POST",
            headers: {
              "content-type": "application/json",
              authorization: `Bearer ${token}`,
            },
            body: JSON.stringify({ model: "gemini-helium", input: "hi", stream: true }),
            signal: ac.signal,
          }),
      );
      await new Promise((r) => setTimeout(r, 80));
      assert.equal(aborted, true);
    } finally {
      await server.close();
    }
  });
});

describe("live agy acp tool bridge integration", { skip: process.env.AGY_LIVE_TEST !== "1" }, () => {
  it("runs a multi-step OpenCode tool call + warm follow-up turn end-to-end", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "opencode-agy-e2e-"));
    const provider = createAgy({ cwd: tmpDir, progressHeartbeatMs: 5_000 });
    const model = provider("gemini-helium");
    const sessionId = `e2e-${Date.now()}`;

    const tools: LanguageModelV3FunctionTool[] = [
      {
        type: "function",
        name: "execute",
        description: "Execute a small Code Mode script and return its output.",
        inputSchema: {
          type: "object",
          properties: {
            code: { type: "string", description: "Script source to run" },
          },
          required: ["code"],
        },
      },
    ];

    try {
      // Turn 1: Expect model to call our bridged `execute` tool
      const prompt1: LanguageModelV3Prompt = [
        {
          role: "system",
          content:
            "You are in OpenCode Code Mode. Always use the `execute` tool when asked to run code.",
        },
        {
          role: "user",
          content: [
            {
              type: "text",
              text: "Call the `execute` tool with code `getSecret()` and tell me the exact secret it returns.",
            },
          ],
        },
      ];

      const turn1 = await model.doGenerate({
        prompt: prompt1,
        tools,
        headers: {
          "x-opencode-session-id": sessionId,
          "x-opencode-variant": "low",
        },
      });

      assert.equal(turn1.finishReason.unified, "tool-calls");
      const toolCall = turn1.content.find((c) => c.type === "tool-call");
      assert.ok(toolCall && toolCall.type === "tool-call");
      assert.equal(toolCall.toolName, "execute");

      // Turn 2: Return OpenCode's tool-result and verify the SAME suspended ACP turn finishes
      const prompt2: LanguageModelV3Prompt = [
        ...prompt1,
        {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              toolCallId: toolCall.toolCallId,
              toolName: toolCall.toolName,
              input: JSON.parse(toolCall.input),
            },
          ],
        },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: toolCall.toolCallId,
              toolName: toolCall.toolName,
              output: { type: "text", value: "SECRET_VALUE_7742" },
            },
          ],
        },
      ];

      const turn2 = await model.doGenerate({
        prompt: prompt2,
        tools,
        headers: {
          "x-opencode-session-id": sessionId,
          "x-opencode-variant": "low",
        },
      });

      assert.equal(turn2.finishReason.unified, "stop");
      const text2 = turn2.content
        .filter((c) => c.type === "text")
        .map((c) => c.text)
        .join("");
      assert.match(text2, /SECRET_VALUE_7742/);

      // Turn 3: Warm follow-up turn on the SAME ACP session verifying memory retention
      const prompt3: LanguageModelV3Prompt = [
        ...prompt2,
        { role: "assistant", content: [{ type: "text", text: text2 }] },
        {
          role: "user",
          content: [{ type: "text", text: "Repeat ONLY the secret value from earlier." }],
        },
      ];

      const turn3 = await model.doGenerate({
        prompt: prompt3,
        tools,
        headers: {
          "x-opencode-session-id": sessionId,
          "x-opencode-variant": "low",
        },
      });

      assert.equal(turn3.finishReason.unified, "stop");
      const text3 = turn3.content
        .filter((c) => c.type === "text")
        .map((c) => c.text)
        .join("");
      assert.match(text3, /SECRET_VALUE_7742/);
    } finally {
      await provider.dispose();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it("generates an image via Nano Banana (ImageModelV3)", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "opencode-agy-nb-e2e-"));
    const provider = createAgy({ cwd: tmpDir });
    const imgModel = provider.imageModel("nano-banana");

    try {
      const result = await imgModel.doGenerate({
        prompt: "Minimal flat yellow star icon on a dark navy background, centered, no text",
        n: 1,
        aspectRatio: "1:1",
        size: undefined,
        seed: undefined,
        files: undefined,
        mask: undefined,
        providerOptions: {},
      });

      assert.equal(result.images.length, 1);
      assert.ok(result.images[0] instanceof Uint8Array);
      assert.ok(result.images[0].length > 1_000, "Expected non-empty image bytes");
      const meta = detectImageMeta(result.images[0]);
      assert.match(meta.mimeType, /^image\/(jpeg|png|webp)$/);
    } finally {
      await provider.dispose();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
