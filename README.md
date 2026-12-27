# opencode-agy

OpenCode v2 provider plugin for Google Antigravity (`agy acp`) with a full **OpenCode tool bridge** and **Code Mode** support.

Uses your existing local `agy login` session while keeping OpenCode in control of tools, permissions, diffs, sandbox, `AGENTS.md`, and session history.

## How It Works

This gateway branch registers chat models through the native OpenCode Responses provider. Each plugin instance starts its own loopback listener with a random `x-agy-token`. Authentication with Google stays in the CLI on the gateway host. Clients must supply a stable, client-scoped `prompt_cache_key` or session header to resume tool calls. Suspended calls expire after the session idle timeout.

- **No built-in `agy` workspace tools:** Runs `agy acp` with a managed global agent (`~/.gemini/config/agents/opencode-bridge.md`, `tools: []`), `--include-default-customizations=false`, and a fail-closed ACP permission guard that only approves `mcp_opencode_*` calls.
- **Suspended MCP Tool Bridge:** Exposes OpenCode's live `options.tools` (including Code Mode `execute` and your MCP servers) over a local per-session Streamable HTTP MCP endpoint with `_meta["antigravity/alwaysLoad"] = true`. When the model calls a tool, the MCP request suspends on a deferred promise while OpenCode executes the tool natively, then resumes the same ACP turn with prompt cache intact.
- **Long-running tool heartbeats:** Automatically streams MCP `notifications/progress` over SSE while waiting on OpenCode tool execution or user approval.
- **Nano Banana image generation:** Exposes `agy/nano-banana` as a native OpenCode `type: "image"` model (supporting both generation and reference-based editing) through a dedicated, lazy-spawned `opencode-image-bridge` agent (`tools: [generate_image]`). OpenCode's built-in `generate_image` tool automatically selects `agy/nano-banana` in `agy/*` sessions, and any other model can select it via `models` or `experimental.image_generate.model`.
- **Process lifecycle:** Spawns a single shared `agy acp` process lazily on first use, reuses warm sessions across turns, cleans up idle sessions/processes automatically, and shuts down cleanly with OpenCode.

## Prerequisites

1. [Antigravity CLI (`agy`)](https://antigravity.google) installed and authenticated:
   ```sh
   agy login
   ```
2. OpenCode v2 (`>= 2.3.2`).

## Installation

### From GitHub (Recommended)

Install via the OpenCode CLI:

```sh
opencode plugin add github:jkaflik/opencode-agy
```

Or add it directly to `~/.config/opencode/opencode.json` (or your project's `opencode.json`):

```json
{
  "plugins": [
    "github:jkaflik/opencode-agy"
  ]
}
```

With custom options:

```json
{
  "plugins": [
    {
      "package": "github:jkaflik/opencode-agy",
      "options": {
        "agyPath": "agy",
        "processPerSession": false,
        "sessionIdleTimeoutMs": 1200000,
        "processIdleTimeoutMs": 600000
      }
    }
  ]
}
```

### From a Local Clone

```json
{
  "plugins": [
    "file:///path/to/opencode-agy"
  ]
}
```

### Connect & Use

Reload OpenCode (`opencode reload`), connect **Antigravity Agent** via `/connect` (or **Settings → Providers → Connect**), and select any `agy/*` model (e.g. `agy/gemini-4-neon`, `agy/gemini-helium`, `agy/claude-opus-5-5`).

## Options

| Option | Default | Description |
| --- | --- | --- |
| `agyPath` | `OPENCODE_AGY_PATH` or `agy` | Path to the `agy` CLI binary |
| `processPerSession` | `false` | Pass `--process-per-session` to `agy acp` |
| `sessionIdleTimeoutMs` | `1200000` (20m) | Close idle ACP sessions after this timeout |
| `processIdleTimeoutMs` | `600000` (10m) | Stop idle `agy acp` when 0 sessions remain (`0` disables) |
| `maxSessions` | `12` | Max concurrent live ACP sessions |
| `progressHeartbeatMs` | `15000` (15s) | SSE progress heartbeat interval for suspended MCP tool calls |
| `enableImageGeneration` | `true` | Register `agy/nano-banana` as a native OpenCode image model (used automatically by OpenCode's built-in `generate_image` tool) |
| `imageOrchestratorModel` | `gemini-helium-low` | ACP model used to invoke `generate_image` for Nano Banana |

## Development

```sh
npm install
npm run typecheck
npm test
```

Set `AGY_LIVE_TEST=1` to run the end-to-end integration test against your local `agy acp`:

```sh
AGY_LIVE_TEST=1 npm test
```
