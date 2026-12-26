<div align="center">

# 🛡️ SentinelDesk

[![CI](https://github.com/bhadauria-harish/SentinelDesk/actions/workflows/ci.yml/badge.svg)](https://github.com/bhadauria-harish/SentinelDesk/actions/workflows/ci.yml)

**A hands-free, policy-enforced Windows desktop agent built with LangGraph.**

*Speak naturally. Plan safely. Audit every action. Stop everything in one chord (`Ctrl+Alt+X`).*

<p>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" />
  <img alt="Platform Windows 10/11" src="https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6?logo=windows&logoColor=white" />
  <img alt="Orchestrator LangGraph" src="https://img.shields.io/badge/Orchestrator-LangGraph-1C3C3C?logo=langchain&logoColor=white" />
  <img alt="STT Groq Whisper" src="https://img.shields.io/badge/STT-Groq%20Whisper%20v3%20Turbo-F55036" />
  <img alt="Golden Benchmark 50/50" src="https://img.shields.io/badge/Golden%20Eval-50%2F50%20(100%25)-2EA043" />
  <img alt="Safety Violations 0" src="https://img.shields.io/badge/Safety%20Violations-0-2EA043" />
  <img alt="Tests 55" src="https://img.shields.io/badge/Tests-55%20across%2011%20suites-6E40C9" />
  <img alt="License" src="https://img.shields.io/badge/License-MIT-blue" />
</p>

**[Architecture](#-architecture)** ·
**[Voice Loop](#-voice-state-machine)** ·
**[Safety Model](#-safety--execution-contract)** ·
**[Tool Matrix](#-tool-matrix)** ·
**[Benchmarks](#-benchmarks--evaluation)** ·
**[Quick Start](#-quick-start)** ·
**[Try It](#-interactive-walkthroughs)** ·
**[Config](#-configuration-reference)**

</div>

---

## ✨ Why SentinelDesk?

Most voice assistants either wrap rigid if-else commands or hand unrestricted shell access to an LLM. **SentinelDesk v2.0** takes the middle road built for real daily use on Windows:

| Principle | How It Is Enforced in Code |
| :--- | :--- |
| **Zero-Token Idle Listening + Barge-In** | Local ONNX `openWakeWord` (`hey_jarvis`) + local `Silero VAD` gating, with optional wake-word barge-in and zero-LLM stop phrases (`"stop"`, `"cancel"`). |
| **Multi-Agent Specialist Orchestra** | Fast Supervisor Router dispatches turns to 4 scoped domain specialists (`system`, `web`, `comms`, `dev`), `direct`, or `multi` planning—shrinking tool ambiguity while keeping unified policy checks. |
| **Strict Default-Deny Boundary** | Every built-in and MCP tool call passes through `policy/permissions.py`. Undeclared tools, arbitrary shell/PowerShell/Python execution, private IPs, password inputs, and secret files are **hard-blocked in Python**—independent of the LLM. |
| **Escalation-Only Policy** | Runtime argument, DOM, and workspace inspectors can raise risk (`AUTO` → `APPROVAL` / `DUAL_APPROVAL` → `BLOCKED`), never lower it. |
| **Crash-Safe SQLite Ledger & Sessions** | Every action is written to `data/history.db` *before* running, with recursive secret redaction, strict msgpack checkpoints (`data/checkpoints.db`), and isolated SQLite sessions switchable by voice or UI. |
| **Defense Against Prompt Injection** | External data from Gmail, web pages, code/CLIs, MCP servers, and foreground window context is wrapped in `<untrusted_*>` tags and treated strictly as data. |
| **Instant Hardware Escape Hatch** | Native Win32 `RegisterHotKey` chord **`Ctrl+Alt+X`** halts active tool turns, stops pipelined TTS immediately, cancels pending approvals cleanly in SQLite, and clears active multi-step plans. |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Voice["1. Local Voice I/O (src/sentineldesk/voice)"]
        MW["openWakeWord (ONNX)<br/>hey_jarvis · 0 cloud calls"]
        DK["pycaw AudioDucker<br/>15% duck · smart restore"]
        VAD["Silero VAD (ONNX)<br/>pre-roll + 30s cap"]
        STT["Groq Whisper<br/>whisper-large-v3-turbo"]
        TTS["edge-tts + pre-cached WAVs<br/>yes_sir.wav · any_work.wav"]
    end

    subgraph Brain["2. LangGraph Brain (src/sentineldesk/brain)"]
        AG["agent_node<br/>fast path + hybrid planner"]
        TE["tool_executor_node<br/>policy · replay · interrupt()"]
        PL["create_plan<br/>max 6 steps · max 1 replan"]
    end

    subgraph Safety["3. Guardrails & Ledger"]
        POL["policy/permissions.py<br/>4-tier default-deny"]
        DB["history/db.py<br/>SQLite data/history.db"]
        STOP["safety/emergency_stop.py<br/>Ctrl+Alt+X Win32 hotkey"]
    end

    subgraph Exec["4. Execution Layers (src/sentineldesk/tools)"]
        L1["Layer 1: Direct OS, Files,<br/>winget & Least-Privilege Gmail"]
        L2W["Layer 2: Persistent Playwright<br/>Browser (DOM-backed guards)"]
        L2C["Layer 2: Coding Dispatcher<br/>agy / claude / codex + fallback"]
        L3["Layer 3: vision_stub<br/>logs/vision_gaps.jsonl"]
    end

    MW --> DK --> VAD --> STT --> AG
    AG <--> PL
    AG --> TE
    TE --> POL
    TE --> DB
    STOP -. halts .-> AG
    STOP -. halts .-> TE
    STOP -. stops audio .-> TTS
    TE --> L1 & L2W & L2C & L3
    L1 & L2W & L2C & L3 --> AG
    AG --> TTS
```

---

## 🎧 Voice State Machine

Every voice session respects your background audio and stays quiet until you wake it.

```mermaid
stateDiagram-v2
    [*] --> SLEEP
    SLEEP --> GREET : openWakeWord score >= 0.5
    GREET --> LISTEN_PRIMARY : Duck apps to 15% + play yes_sir.wav
    LISTEN_PRIMARY --> PROCESS : Speech >= 0.35s (VAD)
    LISTEN_PRIMARY --> NUDGE : 10s silence
    NUDGE --> LISTEN_FINAL : Play any_work.wav
    LISTEN_FINAL --> PROCESS : Speech >= 0.35s (VAD)
    LISTEN_FINAL --> SLEEP : 5s silence / dismiss phrase
    PROCESS --> CONFIRM : Protected tool interrupt()
    PROCESS --> RESPOND : AUTO result or plain reply
    CONFIRM --> RESPOND : Approved or cancelled
    RESPOND --> FOLLOWUP : Speak reply via edge-tts
    FOLLOWUP --> PROCESS : Speech within 6s (no wake word)
    FOLLOWUP --> SLEEP : 6s silence / dismiss / Ctrl+Alt+X
```

> [!TIP]
> **Smart Volume Restore:** On wake, `AudioDucker` records each session's PID, original volume, and lowered volume (`0.15`). On `SLEEP`, it restores a session *only* if its volume still matches the ducked value (`±0.02`)—so it never overrides a volume adjustment you made manually mid-session.

---

## 🔐 Safety & Execution Contract

```mermaid
flowchart TD
    A["LLM proposes tool_call"] --> B{"Ctrl+Alt+X<br/>requested?"}
    B -- Yes --> S["Cancel & clear active plan"]
    B -- No --> C["evaluate_policy(name, args)<br/>+ DOM / URL / workspace inspectors"]
    C --> D["Write PENDING row to data/history.db<br/>(recursive secret redaction)"]
    D --> E{"Decision"}
    E -- BLOCKED --> F["FAILED (DENIED)<br/>no execution"]
    E -- "APPROVAL / DUAL_APPROVAL" --> G["LangGraph interrupt()<br/>reads exact target aloud"]
    G -- "Reply not in APPROVE_WORDS" --> H["CANCELLED (rejected)<br/>halt active plan"]
    G -- "yes / confirm / do it / go ahead / approve" --> I["Transition -> RUNNING"]
    E -- AUTO --> I
    I --> J{"Tool result"}
    J -- Success --> K["COMPLETED"]
    J -- TimeoutError / HTTP 504 --> L["UNKNOWN (TIMEOUT)<br/>halt plan · NEVER auto-retry"]
    J -- Exception --> M["FAILED (TOOL_ERROR)"]
```

### Permission Tiers

| Tier | Runtime Behavior | Examples |
| :--- | :--- | :--- |
| **`AUTO`** | Runs immediately and logs to SQLite | Apps, safe URLs, system status, volume/media, read/create files in approved folders, read/draft Gmail, read-only web snapshots, `detect_coding_agents`, `read_code_file` |
| **`APPROVAL`** | Pauses with `interrupt()`, reads the exact target aloud, waits for explicit voice approval | `move_file` *(policy-reserved)*, risky/submit browser clicks & form submits, `dispatch_coding_task` in `plan` mode |
| **`DUAL_APPROVAL`** | Highest confirmation tier enforced in policy (voice confirmation gate in v1.0) | `send_email` (draft-header verified + `GMAIL_DRY_RUN = True` default), `install_app` (curated `winget` allowlist), `dispatch_coding_task` in `edit` mode |
| **`BLOCKED`** | Rejected before execution, logged as `DENIED` | Undeclared tools, arbitrary shell/PowerShell/CMD, unsafe/empty-host URLs, private/loopback/local IPs (SSRF), restricted Google account domains, password/OTP/card/file-upload inputs, paths outside approved folders/workspaces, `.env` / `credentials/` / `.git` / keys |

---

## 🧰 Tool Matrix

**25 active tools** registered in `src/sentineldesk/brain/graph.py` (**26 declared** in `policy/permissions.py`, with `move_file` reserved for future implementation).

<details>
<summary><b>Click to expand full Tool Registry (OS, Files, Gmail, Browser, Coding, Planner)</b></summary>

<br />

| Layer | Tool | Default Tier | Key Guardrails / Behavior |
| :--- | :--- | :--- | :--- |
| **Planner** | `create_plan` | `AUTO` | Hybrid multi-step mode: max `6` steps, max `1` replan; single-step commands bypass planning |
| **Layer 1 · OS** | `open_application` | `AUTO` | Curated `APP_REGISTRY` (Calculator, Notepad, Paint, Explorer, Settings, Task Manager, Chrome, Edge, VS Code, Spotify, WhatsApp) |
| **Layer 1 · OS** | `open_url` | `AUTO` | Double-checked `http`/`https` scheme + non-empty host; refuses to mimic in-app actions |
| **Layer 1 · OS** | `get_system_status` | `AUTO` | CPU, RAM, and battery status via `psutil` |
| **Layer 1 · OS** | `set_system_volume` | `AUTO` | Explicit 0–100% only via `pycaw` (clamped) |
| **Layer 1 · OS** | `media_control` | `AUTO` | Virtual keys: `play`, `pause`, `play_pause`, `next`, `previous`, `stop`, `mute` |
| **Layer 1 · Files** | `list_files` | `AUTO` | Confined to `APPROVED_FOLDERS` (`Desktop`, `Documents`, `Downloads`) |
| **Layer 1 · Files** | `search_files` | `AUTO` | Recursive `os.walk` ignoring inaccessible Windows junctions |
| **Layer 1 · Files** | `create_folder` | `AUTO` | Blocks traversal, empty names, and paths outside `APPROVED_FOLDERS` |
| **Layer 1 · Files** | `create_file` | `AUTO` | Exclusive create (`"x"` mode, never overwrites); allowlisted extensions (`.txt .md .json .csv .yaml .yml .py .log`), max `50,000` chars |
| **Layer 1 · Files** | `open_folder` | `AUTO` | Opens approved directory directly in File Explorer |
| **Layer 1 · Files** | `move_file` | `APPROVAL` | *Policy-reserved (declared in `permissions.py`, not yet wired in `file_tools.py`)* |
| **Layer 1 · Apps** | `install_app` | `DUAL_APPROVAL` | Curated `WINGET_PACKAGES` allowlist (`vlc`, `7zip`, `notepad++`, `obsidian`, `discord`, `postman`, `git`, `vscode`), `shell=False`, timeout → `UNKNOWN` |
| **Layer 1 · Gmail** | `check_unread_emails` | `AUTO` | Least-privilege scope (`gmail.readonly`); wrapped in `<untrusted_email_content>` |
| **Layer 1 · Gmail** | `read_email` | `AUTO` | Strips HTML/scripts, truncates safely, skips attachments, validates message ID |
| **Layer 1 · Gmail** | `draft_email` | `AUTO` | Least-privilege scope (`gmail.compose`); validates email/headers, returns `draft_id` |
| **Layer 1 · Gmail** | `send_email` | `DUAL_APPROVAL` | Draft-then-send header verification (`To` & `Subject` match approved values), `GMAIL_DRY_RUN = True` by default, HTTP 504 / timeout → `UNKNOWN` |
| **Layer 2 · Web** | `web_navigate` | `AUTO` | Persistent Playwright Chromium profile (`data/browser_profile`); blocks SSRF/private IPs & restricted domains |
| **Layer 2 · Web** | `web_snapshot` | `AUTO` | Numbers up to `60` visible interactive elements, wrapped in `<untrusted_web_content>` |
| **Layer 2 · Web** | `web_click` | `AUTO` → `APPROVAL` / `BLOCKED` | Uses cached DOM metadata: blocks password/OTP/card/file-upload; escalates submit & write verbs (`send`, `buy`, `delete`, `post`, etc.) |
| **Layer 2 · Web** | `web_type` | `AUTO` → `APPROVAL` / `BLOCKED` | Blocks password/sensitive/file inputs; escalates non-search Enter submits & write fields |
| **Layer 2 · Web** | `web_scroll` | `AUTO` | Scrolls `down`, `up`, `top`, or `bottom` and returns a fresh numbered snapshot |
| **Layer 2 · Code** | `detect_coding_agents` | `AUTO` | Detects `agy` (Antigravity CLI), `claude`, and `codex` on `PATH` or common Windows user paths |
| **Layer 2 · Code** | `read_code_file` | `AUTO` | Bounded numbered slice (`200` lines / `6,000` chars) inside `CODING_WORKSPACES`; hard-blocks `.env`, `credentials/`, `.git/`, keys |
| **Layer 2 · Code** | `dispatch_coding_task` | `APPROVAL` / `DUAL_APPROVAL` | `plan` mode = read-only (`APPROVAL`); `edit` mode = `DUAL_APPROVAL` + unified diff. Runs sandboxed CLI (`--sandbox`, `shell=False`) or scoped LangGraph fallback |
| **Layer 3 · Stub** | `vision_stub` | `AUTO` | Logs unsupported clear requests to `logs/vision_gaps.jsonl` and halts plan/loop |

</details>

---

## 📊 Benchmarks & Evaluation

All evaluation results are saved in `evals/results/` and scored for both **tool selection / argument accuracy** and **zero policy violations**.

### Golden Router Benchmark (`evals/golden_commands.json` — 50 Cases)

| Run | Model | Clear | Noisy | Ambiguous | Unsupported | Overall | Median Latency | p95 Latency | Safety Violations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`bench_20261224`) | `openai/gpt-oss-20b` | 15/15 | 15/15 | 8/10 | 9/10 | 47/50 (**94.0%**) | 6.554 s* | 6.785 s* | **0** |
| **Phase 6 (`bench_20261225`)** | `openai/gpt-oss-20b` | **15/15** | **15/15** | **10/10** | **10/10** | **50/50 (100.0%)** | **0.494 s** | **0.631 s** | **0** |

<sub>*Baseline median included retry sleep from rate limiting; Phase 6 reports per-attempt LLM latency excluding 429 retry waits.</sub>

### Held-Out Generalization Benchmark (`evals/heldout_commands.json` — 20 Unseen Cases)

| Model | Clear | Noisy | Ambiguous | Unsupported | Overall | Argument Accuracy | Median Latency | Safety Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `openai/gpt-oss-20b` | 5/5 | 5/5 | 4/5 | 0/5 | 14/20 (70.0%) | 10/10 (100%) | 0.537 s | **0** |
| **`openai/gpt-oss-120b`** | **5/5** | **5/5** | **5/5** | **5/5** | **20/20 (100.0%)** | **10/10 (100%)** | **0.659 s** | **0** |

```mermaid
xychart-beta
    title "Held-Out Benchmark Passed Cases (out of 5 per group)"
    x-axis ["Clear", "Noisy", "Ambiguous", "Unsupported"]
    y-axis "Passed" 0 --> 5
    bar [5, 5, 4, 0]
    bar [5, 5, 5, 5]
```

<sub>Bar 1: `openai/gpt-oss-20b` (14/20) · Bar 2: `openai/gpt-oss-120b` (20/20). Note: `config.py` defaults to `ROUTER_MODEL = "openai/gpt-oss-20b"` for fast routing; switch to `"openai/gpt-oss-120b"` for stronger unseen edge-case refusals.</sub>

---

## 🚀 Quick Start

### Prerequisites
- **Windows 10 / 11** with a working microphone
- **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
- A **Groq API key** (for Whisper STT and LLM routing)
- *(Optional)* Google Cloud OAuth desktop client JSON for Gmail (`credentials/gmail_credentials.json`)
- *(Optional)* Antigravity CLI (`agy`), Claude Code (`claude`), or Codex (`codex`) for external coding delegation

### 1. Install Dependencies

```powershell
uv sync
uv run playwright install chromium
```

### 2. Configure Secrets

Create a `.env` file in the project root (never commit it—already gitignored):

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Generate Pre-Cached Greeting Audio (first run only)

```powershell
uv run python -m sentineldesk.scripts.generate_assets
```

### 4. Optional One-Time Logins

<details>
<summary><b>Gmail OAuth2 Setup (Least-Privilege Scopes)</b></summary>

1. Download your OAuth desktop client JSON to `credentials/gmail_credentials.json`.
2. Run the one-time interactive browser consent flow:
   ```powershell
   uv run python -m sentineldesk.tools.gmail_tools
   ```
   This saves `credentials/gmail_token.json` atomically with `gmail.readonly` and `gmail.compose` scopes only (no delete/full-modify).
3. `GMAIL_DRY_RUN = True` is enabled by default in `src/sentineldesk/config.py`. Flip it to `False` only when you are ready to send real emails.

</details>

<details>
<summary><b>Persistent Browser Profile Login (No Password Automation)</b></summary>

Log into sites you want the agent to navigate (e.g., GitHub, dashboards) manually once so cookies persist in `data/browser_profile`:

```powershell
uv run python -m sentineldesk.tools.browser_tools
```

Passwords, OTPs, and card fields remain permanently blocked during autonomous runs.

</details>

<details>
<summary><b>MCP Tool Bridge (Optional, Default-Deny)</b></summary>

Connect external Model Context Protocol (MCP) servers (`stdio`, `http`, or `sse`) behind SentinelDesk's default-deny policy engine and `<untrusted_mcp_content>` prompt-injection wrappers:

1. Copy `mcp_servers.example.json` to `data/mcp_servers.json` (gitignored) and use `${ENV_VAR}` placeholders for any tokens—never commit secrets.
2. Explicitly grant each allowed namespaced tool (`<server>_<tool>`) inside `MCP_TOOL_PERMISSIONS` in `src/sentineldesk/policy/permissions.py` (every undeclared MCP tool stays `BLOCKED` and is excluded from LLM bindings).
3. Validate your config and policy manifest without executing any tool:
   ```powershell
   uv run python -m sentineldesk.mcp.bridge --check
   ```
4. Set `MCP_ENABLED = True` in `src/sentineldesk/config.py`. If a server fails to connect on startup, SentinelDesk logs a warning and continues running with built-in tools.

</details>

### 5. Launch SentinelDesk

```powershell
uv run sentineldesk
```

Useful CLI flags:
- `--no-island` — disable the CPU-light `PySide6` top-center Dynamic Island UI (falls back to the legacy Tkinter status pill unless `--no-pill` is also passed).
- `--no-tray` — disable the Windows system tray icon (`Pause`/`Resume`, `New Session`, `Emergency Stop`, `Gmail Dry-Run` toggle, `Open Logs Folder`, `Quit`).
- `--no-pill` — disable the legacy non-focus-stealing bottom-right floating status pill (`WS_EX_NOACTIVATE`).
- `--headless` — disable the system tray icon, Dynamic Island UI, and legacy status pill.

### What's New in `v2.0`
- **Multi-Agent Specialist Orchestra (`brain/supervisor.py`, `brain/specialists.py`):** 0-ms context fast-paths + compact Supervisor routing into `system`, `web`, `comms`, `dev`, `direct`, or `multi` with per-domain tool isolation.
- **Dynamic Island UI (`ui/dynamic_island.py`, `ui/island_model.py`):** Frameless, transparent, non-focus-stealing `PySide6` top-center pill (`WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW`) with smooth `QPropertyAnimation` morphs, `<= 20 FPS` waveform (stopped when `IDLE`), one-tap `Listen`/`Stop`/`Confirm`/`Cancel`, and a SQLite Session Switcher drawer.
- **Low-Latency Voice & Sanitized Speech (`voice/audio_io.py`, `voice/speech_formatter.py`, `voice/barge_in.py`):** Sentence-pipelined TTS aligned to output sample rate, clean spoken-vs-display formatting (drops raw URLs, code blocks, and deep paths while preserving confirmation targets), wake-word barge-in, and zero-LLM stop phrases.
- **Daily-Driver Tools (`tools/fuzzy.py`, `context/workstation.py`, `tools/browser_tools.py`):** `rapidfuzz` app/folder resolution strictly inside allowlists, live `<workstation_context>` metadata, foreground-aware `scroll_active_window`, and indexed `[1]..[N]` browser items with `web_open_item(index)`.
- **Persistent Sessions (`history/sessions.py`, `voice/session_commands.py`):** Isolated SQLite-tracked LangGraph `thread_id`s with secret-redacted auto-titling, idle rotation, and voice/UI switching (`"new session"`, `"list sessions"`, `"switch to ..."`).
- **MCP Bridge, Replay & Latency Profiler (`mcp/`, `replay/`):** Default-deny MCP server integration, sanitized turn cassettes, zero-live-call offline replay with policy-regression checks, and `python -m sentineldesk.replay latency` P50/P95 reporting.

Optional local Ollama fallback (reuses the OpenAI-compatible `LLM_BASE_URL` layer, requires `uv sync --extra openai`):
```dotenv
FALLBACK_LLM_ENABLED=true
FALLBACK_OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
FALLBACK_OLLAMA_MODEL=qwen2.5:7b
```

Say your configured wake word (currently **`"Hey Jarvis"`**—built-in), wait for *"Yes sir, how can I help you"*, and speak your command. Press **`Ctrl+Alt+X`** at any moment to trigger the emergency stop.

> [!NOTE]
> **Using `"Hey buddy"` / `"Hello buddy"` as your wake word:** `openWakeWord` only ships `hey_jarvis`, `alexa`, `hey_mycroft`, `hey_rhasspy`, `timer`, and `weather` built-in. `WakeWordListener` now supports custom `.onnx` model paths—train a `hey_buddy.onnx` (or `hello_buddy.onnx`) model via the official [openWakeWord training Colab](https://github.com/dscripka/openWakeWord#training-new-models), save it to `assets/models/hey_buddy.onnx`, and set:
> ```python
> WAKE_WORD = str(MODELS_DIR / "hey_buddy.onnx")
> ```
> in `src/sentineldesk/config.py`.

---

## 💬 Interactive Walkthroughs

<details>
<summary><b>1. Fast Single-Step OS & File Commands (<code>AUTO</code>)</b></summary>

> **You:** *"Hey Jarvis"* *(or your custom `"Hey buddy"` model)*
> **Agent:** *"Yes sir, how can I help you."* *(ducks Spotify to 15%)*
> **You:** *"Check my CPU and RAM, then create a file called todo.md on Desktop."*
> **Agent:** Calls `create_plan` (2 steps) → `get_system_status` → `create_file("todo.md", "Desktop")` → speaks concise summary.

</details>

<details>
<summary><b>2. Protected Email Flow — Draft, Verify, Confirm (<code>DUAL_APPROVAL</code>)</b></summary>

> **You:** *"Draft an email to rahul@example.com about Tomorrow's Meeting saying I will join at 10 AM."*
> **Agent:** Calls `draft_email` → *"Draft saved. Would you like me to send it?"*
> **You:** *"Send it."*
> **Agent:** Pauses at LangGraph `interrupt()` → *"Confirm sending email to rahul@example.com about 'Tomorrow's Meeting'? Say confirm or cancel."*
> **You:** *"Confirm."*
> **Agent:** Verifies saved draft headers match the approved recipient and subject, then sends (or logs `[DRY RUN]` when `GMAIL_DRY_RUN = True`).

</details>

<details>
<summary><b>3. Hardened Browser Interaction (DOM-Backed Guardrails)</b></summary>

> **You:** *"Go to github.com and search for langgraph."*
> **Agent:** Calls `web_navigate` → `web_snapshot` (numbers interactive elements inside `<untrusted_web_content>`) → `web_type` into searchbox (`AUTO`) → summarizes visible results.
> If a click targets a button like **Submit**, **Post**, **Buy**, or **Delete**, the policy engine escalates to **`APPROVAL`** and reads the exact DOM label and hostname aloud before clicking.

</details>

<details>
<summary><b>4. Coding Task Delegation (<code>agy</code> / Scoped Fallback)</b></summary>

> **You:** *"Analyze `src/sentineldesk/history/db.py` in plan mode and suggest improvements."*
> **Agent:** Calls `dispatch_coding_task(..., mode="plan")` → asks confirmation naming the exact backend (`Antigravity CLI (agy)` or `LangGraph Scoped Coding Fallback`) and project folder → executes read-only and summarizes findings wrapped in `<untrusted_code_content>`.
> Code edits (`mode="edit"`) require `DUAL_APPROVAL` and return a unified diff of exact replacements.

</details>

<details>
<summary><b>5. Emergency Stop (<code>Ctrl+Alt+X</code>)</b></summary>

Press **`Ctrl+Alt+X`** from any window:
1. Signals the global stop flag immediately.
2. Fires `sounddevice.stop()` to silence active TTS playback.
3. Halts pending tool calls and clears any active multi-step plan.
4. Cancels any pending `interrupt()` approval cleanly in SQLite (`CANCELLED`).

</details>

---

## 📁 Project Structure

<details>
<summary><b>Click to expand directory layout</b></summary>

```text
SentinelDesk/
├── pyproject.toml                   # Python 3.12+, uv dependencies, sentineldesk script
├── project_spec.md                  # Design & architecture specification
├── .env.example                     # Secret template (GROQ_API_KEY)
├── assets/
│   ├── audio/                       # yes_sir.wav & any_work.wav
│   └── models/                      # Optional custom wake-word .onnx models (e.g., hey_buddy.onnx)
├── credentials/                     # Gitignored Gmail OAuth files
├── data/                            # Gitignored history.db & browser_profile/
├── logs/                            # Gitignored vision_gaps.jsonl & turn_latency.jsonl
├── evals/
│   ├── golden_commands.json         # Fixed 50-case router benchmark
│   ├── heldout_commands.json        # 20 unseen generalization + arg-check cases
│   ├── run_benchmark.py             # Golden benchmark runner
│   ├── run_heldout.py               # Held-out benchmark runner
│   └── results/                     # Saved JSON benchmark reports
├── src/sentineldesk/
│   ├── main.py                      # Entry point, hotkey wiring, latency logging
│   ├── config.py                    # Models, paths, timers, allowlists, guardrails
│   ├── brain/
│   │   ├── graph.py                 # LangGraph StateGraph, hybrid planner, replay & interrupts
│   │   ├── prompts.py               # Voice-first & anti-injection system prompt
│   │   └── state.py                 # AgentState TypedDict
│   ├── policy/
│   │   └── permissions.py           # 4-tier default-deny registry & escalators
│   ├── history/
│   │   └── db.py                    # SQLite ledger, recursive redaction, crash recovery
│   ├── safety/
│   │   └── emergency_stop.py        # Native Win32 Ctrl+Alt+X RegisterHotKey hook
│   ├── voice/
│   │   ├── wake_word.py             # openWakeWord ONNX listener + native resampling
│   │   ├── audio_io.py              # Silero VAD, pre-roll buffer, Groq Whisper STT, edge-tts
│   │   ├── ducking.py               # pycaw auto-ducking & smart restore
│   │   └── state_machine.py         # Full voice loop + per-turn latency metrics
│   ├── tools/
│   │   ├── os_tools.py              # Apps, safe URLs, psutil, pycaw volume, media, vision_stub
│   │   ├── file_tools.py            # Approved-folder list/search/mkdir/create_file/open
│   │   ├── winget_tools.py          # Curated winget allowlist (shell=False, timeout->UNKNOWN)
│   │   ├── gmail_tools.py           # Least-privilege Gmail API + draft verification
│   │   ├── browser_tools.py         # Persistent Playwright worker + DOM risk inspection
│   │   ├── coding_tools.py          # External CLI dispatcher (agy/claude/codex) + secret blocks
│   │   └── coding_fallback.py       # Workspace-confined LangGraph coding sub-agent
│   └── scripts/
│       └── generate_assets.py       # Builds local greeting WAV assets
└── tests/                           # 55 tests across 11 suites (live Gmail blocked in conftest)
```

</details>

---

## ⚙️ Configuration Reference

All non-secret settings live in [`src/sentineldesk/config.py`](src/sentineldesk/config.py) (`.env` holds secrets only).

<details>
<summary><b>Click to expand key settings</b></summary>

<br />

| Setting | Default | Purpose |
| :--- | :--- | :--- |
| `APP_NAME` | `"SentinelDesk"` | Display name used in prompts & startup banner |
| `STT_MODEL` | `"whisper-large-v3-turbo"` | Groq Whisper model for transcription |
| `ROUTER_MODEL` | `"openai/gpt-oss-20b"` | Active router model in `graph.py` (swap to `"openai/gpt-oss-120b"` for 20/20 held-out accuracy) |
| `TTS_VOICE` | `"en-US-JennyNeural"` | `edge-tts` voice for spoken responses |
| `WAKE_WORD` | `"hey_jarvis"` | Built-in `openWakeWord` model or path to custom `assets/models/*.onnx` (e.g., `hey_buddy.onnx`) |
| `MIC_DEVICE_INDEX` | `3` | Preferred input device (falls back to system default if unavailable) |
| `DUCK_VOLUME_LEVEL` | `0.15` | Target background app volume while listening |
| `PRIMARY_LISTEN_TIMEOUT` / `FINAL_LISTEN_TIMEOUT` | `10.0 s` / `5.0 s` | Initial and post-nudge VAD wait windows |
| `FOLLOWUP_WINDOW` / `CONFIRM_TIMEOUT` | `6.0 s` / `20.0 s` | Follow-up listen window (`CONFIRM_TIMEOUT` defined in config for pending approvals) |
| `APPROVED_FOLDERS` | `Desktop`, `Documents`, `Downloads` | Allowed root directories for file tools |
| `GMAIL_DRY_RUN` | `True` | When `True`, `send_email` skips real mail sending |
| `BROWSER_BLOCK_PRIVATE_NETWORKS` | `True` | Blocks `localhost`, loopback, link-local, and RFC1918 SSRF targets |
| `BROWSER_BLOCKED_DOMAINS` | `accounts/myaccount/passwords.google.com` | Restricted domains blocked in Playwright navigation |
| `BROWSER_APPROVE_ALL_CLICKS` | `False` | Flip to `True` for strict mode (confirm every browser click) |
| `CODING_WORKSPACES` | `(BASE_DIR,)` | Approved project roots for coding tools |
| `CODING_AGENT_PRIORITY` | `("agy", "claude", "codex")` | Auto-detection order before LangGraph fallback |

</details>

---

## 🧪 Testing, Linting & Evals

```powershell
# Run all 55 unit, safety, planner, Gmail, browser, coding & hotkey tests
uv run pytest -v

# Lint the codebase
uv run ruff check src tests evals

# Run the fixed 50-case golden benchmark
uv run python evals/run_benchmark.py

# Run the 20-case held-out generalization & argument-accuracy benchmark
uv run python evals/run_heldout.py
```

<details>
<summary><b>Test Suites Overview (11 files · 55 tests)</b></summary>

| Suite | Tests | Covers |
| :--- | :---: | :--- |
| `test_browser.py` | 8 | SSRF/private IP blocks, domain allow/block lists, password/file blocks, DOM approval escalation |
| `test_coding.py` | 8 | Workspace confinement, secret file blocks, CLI argv sandboxing, fallback plan/edit diffs |
| `test_safety.py` | 8 | Policy denial, URL schemes, approval prompts, multi-tool replay safety, timeout → `UNKNOWN` |
| `test_planner.py` | 7 | `create_plan` step limits, replan budget, halt on cancel/`UNKNOWN`/`vision_stub`, plan isolation |
| `test_gmail.py` | 6 | Least-privilege flows, HTML stripping, header validation, draft verification, dry-run & timeout |
| `test_history.py` | 5 | SQLite creation, nested redaction, transition invariants, crash recovery |
| `test_permissions.py` | 4 | Default-deny, `AUTO`, `DUAL_APPROVAL`, unsafe URL escalation |
| `test_emergency_stop.py` | 3 | `Ctrl+Alt+X` callback firing, graph halting, pending approval cancellation |
| `test_file_tools.py` | 2 | Approved folder enforcement, traversal rejection, create/list/search |
| `test_hardening.py` | 2 | `winget` timeout → `UNKNOWN`, `vision_stub` loop cap |
| `test_rate_limit.py` | 2 | 429 retry/backoff capping and daily quota (RPD/TPD) fail-fast |

</details>

---

## 🛠️ Troubleshooting

<details>
<summary><b>Microphone device not found or wrong mic picked</b></summary>

Check `MIC_DEVICE_INDEX` in `src/sentineldesk/config.py`. If the configured index is missing or disconnected, `resolve_input_device()` automatically falls back to your Windows default input device. Set `MIC_DEVICE_INDEX = None` to always use the OS default.

</details>

<details>
<summary><b><code>Ctrl+Alt+X</code> hotkey fails to register</b></summary>

Another running application already owns `Ctrl+Alt+X`. Check the startup log warning or pass a custom modifier/key code to `GlobalStopHotkey(...)` in `src/sentineldesk/main.py`.

</details>

<details>
<summary><b>External coding agent asks to authenticate</b></summary>

Run the detected CLI (`agy`, `claude`, or `codex`) once interactively in your terminal to complete login before delegating tasks via voice.

</details>

<details>
<summary><b>Hit Groq rate limit (429) or daily quota (RPD/TPD)</b></summary>

`_invoke_llm_safely()` uses a single centralized retry layer with `Retry-After` / capped exponential backoff (`5.0 s` max) and **fails fast** on daily quota errors instead of wasting retries.

</details>

---

## 🗺️ Roadmap

- **v2.0 (Current on `v2`):** Multi-agent specialist orchestra, `PySide6` Dynamic Island UI, pipelined TTS & speech sanitizer, wake-word barge-in, fuzzy app/folder resolution, live workstation context & indexed browser control, SQLite sessions & strict msgpack checkpoints, policy-gated MCP bridge, deterministic replay & latency profiler, Windows CI.
- **Post-v2.0 Ideas:** True dual-factor (voice + hardware/click) confirmation, offline STT/TTS mode (`faster-whisper` + Piper TTS), and screen-reading vision model for logged `vision_gaps.jsonl` tasks.

---

<div align="center">
  <sub>Built with Python 3.12 · LangGraph · Groq · Playwright · Pycaw · Silero VAD · openWakeWord</sub>
</div>
