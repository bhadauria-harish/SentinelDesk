# SentinelDesk — Project Specification (v1.0)

**Project:** `SentinelDesk` (package `sentineldesk`, CLI `sentineldesk`) · **Language:** Python 3.12+ (`uv`) · **Platform:** Windows 10/11 · **Status:** v1.0 Implemented (Core, Safety, Gmail, Hybrid Planner, Browser, Coding Dispatcher, Emergency Stop & Benchmarks Complete)

---

## 1. Overview & Design Philosophy

A hands-free, voice-controlled Windows OS agent powered by **LangGraph** that plans and executes desktop, file, email, web, and coding tasks autonomously through natural speech while maintaining strict deterministic guardrails.

### Core Invariants
1. **Strict Tool Boundary:** The LLM may only propose calls to explicitly registered Python tools. Arbitrary PowerShell, CMD, shell execution (`shell=True`), and unrestricted Python execution are strictly forbidden.
2. **Code-Enforced Policy (Default-Deny):** All permission checks, argument validation, DOM risk inspections, and workspace/secret boundaries live in Python code (`policy/permissions.py` and tool validators)—never in prompt wording alone.
3. **Escalation Only:** Runtime checks may escalate a tool's tier (`AUTO` → `APPROVAL` / `DUAL_APPROVAL` → `BLOCKED`), never downgrade it.
4. **Untrusted Data Isolation:** External content from emails, web pages, source files, and CLI output is wrapped in dedicated delimiter tags (`<untrusted_email_content>`, `<untrusted_web_content>`, `<untrusted_code_content>`), with embedded spoofed tags neutralized.
5. **Fail-Safe Execution:** Every call is logged in SQLite *before* execution. Timeouts transition to `UNKNOWN` and halt automated retries so irreversible actions are never duplicated.
6. **Voice-First Output:** Responses are concise (1–2 sentences), plain text only, and spoken aloud without markdown, bullet points, or emojis.
7. **Secrets vs. Config Separation:** `.env` stores secrets only (`GROQ_API_KEY`); OAuth material lives in gitignored `credentials/`. All models, paths, allowlists, timers, and safety flags live in `src/sentineldesk/config.py`.

---

## 2. System Architecture

```mermaid
flowchart LR
    V["Voice I/O<br/>openWakeWord · Silero VAD<br/>pycaw · Whisper · edge-tts"] --> G["LangGraph Brain<br/>agent_node + hybrid create_plan"]
    G --> P["Policy Engine<br/>4-tier default-deny + inspectors"]
    P --> H["SQLite Ledger<br/>data/history.db"]
    E["Emergency Stop<br/>Ctrl+Alt+X Win32 hotkey"] -. halt .-> G
    E -. stop audio .-> V
    H --> T1["Layer 1: OS, Files, winget, Gmail"]
    H --> T2["Layer 2: Playwright Browser & Coding Dispatcher"]
    H --> T3["Layer 3: vision_stub"]
    T1 & T2 & T3 --> G
```

### Execution Cascade
1. **Layer 1 — Direct APIs & OS Controls:** Official Gmail REST API (OAuth2), `psutil`, `pycaw`, `winget` allowlist, approved-folder file operations, and curated app/URL launchers.
2. **Layer 2 — Interactive Automation & Coding:**
   - Persistent **Playwright** browser session (`browser_tools.py`) with numbered visible interactive elements and DOM-backed risk inspection.
   - **Coding Dispatcher** (`coding_tools.py` + `coding_fallback.py`) delegating to sandboxed external CLIs (`agy`, `claude`, `codex`) or a workspace-confined LangGraph coding sub-agent.
3. **Layer 3 — Vision Fallback Stub:** Unsupported explicit OS/UI requests invoke `vision_stub`, log the capability gap to `logs/vision_gaps.jsonl`, speak a brief refusal, and halt any active plan.

---

## 3. Technology Stack

| Layer | Package / Service | Purpose |
| :--- | :--- | :--- |
| Runtime & Packaging | Python 3.12+, `uv`, `uv_build` | Environment, lockfile, `sentineldesk` CLI entry point (`sentineldesk.main:main`) |
| Config & Secrets | `pydantic-settings`, `python-dotenv` | Validated `.env` loading (`Secrets`) and centralized `config.py` |
| Audio Capture | `sounddevice`, `soundfile`, `numpy` | Native-rate mic input with resampling and default-device fallback |
| Auto-Ducking & Volume | `pycaw`, `comtypes` | Per-session background ducking, smart restore, and master volume control |
| Wake Word | `openwakeword` (ONNX, GitHub source) | Local zero-cloud-cost wake word detection (`hey_jarvis`) |
| VAD | `silero-vad` (ONNX) | Local speech gating with pre-roll buffer and silence cutoff |
| STT | Groq `whisper-large-v3-turbo` | Cloud transcription with Windows/app vocabulary bias prompt |
| Orchestration & LLM | `langgraph`, `langchain-groq` | `StateGraph`, `MemorySaver` checkpointer, `interrupt()`, `openai/gpt-oss-20b` (router) / `openai/gpt-oss-120b` (planner) |
| TTS | `edge-tts` + local WAV assets | Spoken replies (`en-US-JennyNeural`) + zero-latency `yes_sir.wav` / `any_work.wav` |
| Email API | `google-api-python-client`, `google-auth-*`, `httplib2` | Least-privilege Gmail OAuth2 client with request timeouts |
| Web Automation | `playwright` | Persistent isolated Chromium context on a dedicated worker thread |
| System Telemetry | `psutil` | CPU, RAM, and battery reporting |
| Persistence | SQLite (`sqlite3`) | Execution audit ledger (`data/history.db`) |
| Quality & Eval | `pytest`, `ruff` | 55 automated tests across 11 suites; 50-case golden & 20-case held-out evals |

---

## 4. Voice State Machine & Audio Rules

Implemented in `src/sentineldesk/voice/` (`wake_word.py`, `audio_io.py`, `ducking.py`, `state_machine.py`).

| State | Behavior | Next State |
| :--- | :--- | :--- |
| `SLEEP` | Local `openWakeWord` ONNX listener (`WAKE_WORD_THRESHOLD = 0.5`, 80 ms chunks, 0 API calls; built-in `hey_jarvis` or custom `assets/models/*.onnx`) | `GREET` |
| `GREET` | Duck active other-process sessions to `15%`, play pre-cached `yes_sir.wav` | `LISTEN_PRIMARY` |
| `LISTEN_PRIMARY` | `Silero VAD` (`32 ms` chunks, threshold `0.5`, 8-chunk ~256 ms pre-roll) waits up to `10.0 s` | Speech → `PROCESS` · Silence → `NUDGE` |
| `NUDGE` | Play pre-cached `any_work.wav` | `LISTEN_FINAL` |
| `LISTEN_FINAL` | `Silero VAD` waits up to `5.0 s` | Speech → `PROCESS` · Silence/Dismiss → `SLEEP` |
| `PROCESS` | Transcribe via Groq Whisper (vocabulary-biased prompt), invoke LangGraph | `CONFIRM` or `RESPOND` |
| `CONFIRM` | LangGraph `interrupt()` speaks exact action/target; replies normalized against `APPROVE_WORDS` | Approved → execute · Otherwise → cancel |
| `RESPOND` | Speak plain-text reply via `edge-tts`; log turn timing metrics | `FOLLOWUP` |
| `FOLLOWUP` | Listen `6.0 s` without wake word (`CONFIRM_TIMEOUT = 20.0 s` defined in `config.py`) | Speech → `PROCESS` · Silence/Dismiss → `SLEEP` |

### Audio & Telemetry Guarantees
- **Noise Rejection:** Ignore speech shorter than `0.35 s`; stop recording after `1.0 s` trailing silence; hard cap at `30.0 s`.
- **Local Dismiss Bypass:** Phrases in `DISMISS_PHRASES` (`"no"`, `"nothing"`, `"cancel"`, `"go to sleep"`, `"never mind"`, etc.) return to `SLEEP` with zero LLM tokens.
- **Mic Fault Safety:** `resolve_input_device()` falls back to the OS default input device if `MIC_DEVICE_INDEX` is unavailable; `audio_queue.get(timeout=2.0)` prevents indefinite hangs on disconnected hardware.
- **Smart Volume Restore:** `AudioDucker` tracks `(original_vol, applied_vol)` per PID and restores on `SLEEP` (`try/finally`) *only if* `abs(current_vol - applied_vol) <= 0.02`. Per-session COM errors are ignored so exiting apps do not interrupt restoration of remaining sessions.
- **Turn Latency Logging:** `VoiceStateMachine` reports `vad_wait_s`, `stt_s`, `brain_s`, `tts_s`, `est_start_s`, and `turn_wall_s` to `logs/turn_latency.jsonl` alongside tool names, approval flags, stop flags, and error types.

---

## 5. Safety, Policy Engine & Execution Contract

### 5.1 Permission Tiers (`src/sentineldesk/policy/permissions.py`)

| Tier | Behavior | Assigned Tools |
| :--- | :--- | :--- |
| `AUTO` | Execute immediately after logging | OS/media tools, approved-folder read/create/open tools, `check_unread_emails`, `read_email`, `draft_email`, `create_plan`, read-only browser tools (and non-risky clicks/types), `detect_coding_agents`, `read_code_file`, `vision_stub` |
| `APPROVAL` | Pause via `interrupt()`, read target aloud, require explicit approval (`yes`, `y`, `confirm`, `do it`, `go ahead`, `approve`) | `move_file` *(reserved)*, risky/submit browser clicks & form submits, `dispatch_coding_task` (`mode="plan"`) |
| `DUAL_APPROVAL` | Highest confirmation tier in policy (single voice confirmation gate in v1.0; dual-channel UI planned for v1.5) | `send_email`, `install_app`, `dispatch_coding_task` (`mode="edit"`) |
| `BLOCKED` | Reject immediately, record `FAILED` (`DENIED`) | Undeclared tools, shell/PowerShell/CMD, unsafe/empty-host URLs, SSRF/private IPs, restricted domains, password/OTP/card/file-upload inputs, paths outside approved roots, secrets/keys |

### 5.2 Dynamic Policy Inspectors
- **URL Validation (`open_url`):** Requires `scheme in {"http", "https"}` and non-empty `netloc` (enforced in both `evaluate_policy` and `open_url` itself).
- **Browser DOM Risk (`inspect_browser_action_risk`):** Inspects cached `ElementMeta` from the most recent snapshot rather than trusting LLM descriptions:
  - Blocks `localhost`, loopback, link-local, RFC1918/private/multicast/reserved IPs (`BROWSER_BLOCK_PRIVATE_NETWORKS = True`).
  - Blocks restricted domains (`accounts.google.com`, `myaccount.google.com`, `passwords.google.com`) and enforces optional `BROWSER_ALLOWED_DOMAINS`.
  - Hard-blocks password inputs, OTP/CVV/card/PIN fields, and `<input type="file">`.
  - Escalates submit buttons and write/transaction verbs (`send`, `post`, `submit`, `buy`, `pay`, `delete`, `share`, `reply`, `upload`, etc.) to `APPROVAL`.
  - Optional `BROWSER_APPROVE_ALL_CLICKS = True` forces confirmation on every click.
- **Coding Risk (`inspect_coding_action_risk`):**
  - Confines all targets to `CODING_WORKSPACES` (default: project root `BASE_DIR`).
  - Blocks sensitive directories (`.git`, `credentials`, `browser_profile`, `.ssh`, `.aws`), filenames (`.env`, `.env.*`, `gmail_credentials.json`, `gmail_token.json`, `id_rsa`, `id_ed25519`, `secrets.*`), and extensions (`.pem`, `.key`, `.pfx`, `.p12`, `.kdbx`, `.jks`).
  - Escalates `mode="plan"` → `APPROVAL` and `mode="edit"` → `DUAL_APPROVAL`.

### 5.3 Execution Ledger (`src/sentineldesk/history/db.py`)
Stored in `data/history.db` (SQLite, `timeout=5.0`, closed cleanly via `contextlib.closing` session manager):

- **Columns:** `execution_id` (PK), `workflow_id`, `tool_name`, `redacted_args`, `permission_level`, `status`, `approval_result`, `error_code`, `details`, `started_at`, `completed_at`.
- **Recursive Redaction:** `REDACTED_KEYS = {"body", "password", "token", "secret", "api_key", "authorization"}` scrubbed recursively across dicts and lists prior to persistence and inside `interrupt()` payloads.
- **State Machine Transitions:**
  - `pending` → `running` | `cancelled` | `failed`
  - `running` → `completed` | `failed` | `cancelled` | `unknown`
  - `unknown` → `completed` | `failed`
  - Terminal states (`completed`, `failed`, `cancelled`) are immutable (`ValueError` on illegal transition).
- **Replay Idempotency:** On LangGraph `interrupt()` replay, non-interactive calls already past `PENDING` return their cached `ToolMessage` without re-running; confirmation calls keep deterministic `interrupt()` ordering and never re-execute once finalized.
- **Crash Recovery:** `db.recover_after_crash()` runs at startup, marking orphaned `running` rows as `unknown` and `pending` rows as `cancelled`.

### 5.4 Global Emergency Stop (`src/sentineldesk/safety/emergency_stop.py`)
- Uses native Win32 `RegisterHotKey` on a dedicated daemon thread (default **`Ctrl+Alt+X`**, no admin or keylogger hooks).
- Sets global `_STOP_EVENT`, triggers registered callbacks (`sounddevice.stop()` to halt TTS immediately), prevents queued tools from running, clears active plans, and cancels pending `interrupt()` approvals cleanly in SQLite.

### 5.5 Router Resilience (`src/sentineldesk/brain/graph.py`)
- Single centralized retry layer (`max_retries=0` on `ChatGroq` client):
  - `ROUTER_TIMEOUT_S = 15.0`, `ROUTER_MAX_RETRIES = 2`, `ROUTER_RETRY_MAX_WAIT_S = 5.0`.
  - Respects `Retry-After` header or uses capped exponential backoff (`1 s`, `2 s`).
  - **Daily Quota Fail-Fast:** Immediately aborts retries on `requests per day`/`(rpd)`/`tokens per day`/`(tpd)` errors and returns a spoken fallback.

---

## 6. Hybrid Planner (`create_plan`)

- **Fast Path:** Single-step requests invoke tools directly (no planning overhead). `MAX_TOOL_ROUNDS_PER_TURN = 4`.
- **Multi-Step Path:** Requests needing 2+ dependent steps invoke `create_plan(steps=[...])` alone first.
  - `MAX_PLAN_STEPS = 6`
  - `MAX_REPLANS = 1` (remaining step budget strictly enforced)
  - `MAX_PLAN_ROUNDS_PER_TURN = 10`
  - `MAX_STEP_RESULT_CHARS = 400` (sanitized summary; auto-closes truncated untrusted delimiter tags)
- **Hard Halt Conditions:** Active plan clears immediately on `UNKNOWN` timeout, user cancellation, `vision_stub`, exhausted replans, emergency stop, plain-text clarification/refusal, or arrival of a new `HumanMessage`.

---

## 7. Complete Tool Specification (25 Active + 1 Reserved)

| Module | Tool | Tier | Contract / Notes |
| :--- | :--- | :--- | :--- |
| `brain/graph.py` | `create_plan` | `AUTO` | Records 1–6 ordered steps for multi-step execution |
| `tools/os_tools.py` | `open_application` | `AUTO` | Curated `APP_REGISTRY` (Calculator, Notepad, Paint, Explorer, Settings, Task Manager, Chrome, Edge, VS Code, Spotify, WhatsApp) |
| `tools/os_tools.py` | `open_url` | `AUTO` | Validated `http`/`https` URL with host; forbidden as workaround for in-app desktop actions |
| `tools/os_tools.py` | `get_system_status` | `AUTO` | CPU %, RAM %, and battery %/charging status (`psutil`) |
| `tools/os_tools.py` | `set_system_volume` | `AUTO` | Explicit clamped 0–100% master speaker volume (`pycaw`) |
| `tools/os_tools.py` | `media_control` | `AUTO` | Win32 VK codes: `play`, `pause`, `play_pause`, `next`, `previous`, `stop`, `mute` |
| `tools/os_tools.py` | `vision_stub` | `AUTO` | Appends gap JSONL to `logs/vision_gaps.jsonl`, returns `"Need vision model."`, halts loop/plan |
| `tools/file_tools.py` | `list_files` | `AUTO` | Sorted listing inside `APPROVED_FOLDERS` (`Desktop`, `Documents`, `Downloads`), `limit >= 1` |
| `tools/file_tools.py` | `search_files` | `AUTO` | `os.walk(..., onerror=...)` substring match inside `APPROVED_FOLDERS`, skips inaccessible junctions |
| `tools/file_tools.py` | `create_folder` | `AUTO` | Subfolder creation inside `APPROVED_FOLDERS`; rejects empty/`.`/traversal |
| `tools/file_tools.py` | `create_file` | `AUTO` | Exclusive creation (`open("x")`, never overwrites); allowlisted extensions (`.txt .md .json .csv .yaml .yml .py .log`), max `50,000` chars |
| `tools/file_tools.py` | `open_folder` | `AUTO` | Opens approved directory in File Explorer (`os.startfile`) |
| *(policy only)* | `move_file` | `APPROVAL` | Declared in `TOOL_PERMISSIONS`; implementation deferred |
| `tools/winget_tools.py` | `install_app` | `DUAL_APPROVAL` | Curated `WINGET_PACKAGES` (`vlc`, `7zip`/`7-zip`, `notepad++`, `obsidian`, `discord`, `postman`, `git`, `vscode`/`vs code`), `shell=False`, `timeout=180 s` (re-raises `TimeoutExpired` → `UNKNOWN`) |
| `tools/gmail_tools.py` | `check_unread_emails` | `AUTO` | `is:unread in:inbox`, max `GMAIL_MAX_UNREAD = 5`, wrapped in `<untrusted_email_content>` |
| `tools/gmail_tools.py` | `read_email` | `AUTO` | Full text with HTML/script stripping, attachments skipped, truncated to `2000` chars, wrapped |
| `tools/gmail_tools.py` | `draft_email` | `AUTO` | Validates email & rejects CRLF headers; saves draft and returns `draft_id` |
| `tools/gmail_tools.py` | `send_email` | `DUAL_APPROVAL` | Verifies saved draft `To` & `Subject` match approved values before sending; respects `GMAIL_DRY_RUN = True` default; timeouts/HTTP 504 → `UNKNOWN` |
| `tools/browser_tools.py` | `web_navigate` | `AUTO` | Launches/reuses persistent Playwright context (`data/browser_profile`), returns numbered snapshot |
| `tools/browser_tools.py` | `web_snapshot` | `AUTO` | Up to `60` visible interactive elements + `1500`-char text snippet wrapped in `<untrusted_web_content>` |
| `tools/browser_tools.py` | `web_click` | `AUTO` / `APPROVAL` / `BLOCKED` | Clicks snapshot `[element_id]`, follows `target=_blank` tabs, returns updated snapshot |
| `tools/browser_tools.py` | `web_type` | `AUTO` / `APPROVAL` / `BLOCKED` | Types into snapshot `[element_id]`; optional `press_enter` |
| `tools/browser_tools.py` | `web_scroll` | `AUTO` | Scrolls `down`/`up`/`top`/`bottom` and returns updated snapshot |
| `tools/coding_tools.py` | `detect_coding_agents` | `AUTO` | Finds installed CLIs in `CODING_AGENT_PRIORITY` (`agy`, `claude`, `codex`) and lists `CODING_WORKSPACES` |
| `tools/coding_tools.py` | `read_code_file` | `AUTO` | Bounded numbered slice (`200` lines / `6000` chars), wrapped in `<untrusted_code_content>` |
| `tools/coding_tools.py` | `dispatch_coding_task` | `APPROVAL` / `DUAL_APPROVAL` | Delegates to sandboxed CLI (`--sandbox`, `shell=False`, `.cmd`/`.bat` metacharacter guard) or `coding_fallback.py` (exact-unique `replace_in_file` + unified diff in `edit` mode) |

### Gmail OAuth Contract
- **Scopes:** `gmail.readonly`, `gmail.compose` (least privilege; no delete or full modify).
- **Files:** `credentials/gmail_credentials.json` (client secret), `credentials/gmail_token.json` (saved atomically via temp file + `os.replace`).
- **Interactive Auth:** Manual CLI only (`uv run python -m sentineldesk.tools.gmail_tools`), never triggered during a voice turn.

---

## 8. Repository Structure

```text
SentinelDesk/
├── pyproject.toml                   # Python 3.12+, uv dependencies, sentineldesk script
├── uv.lock, .python-version
├── .env.example, .gitignore
├── README.md
├── project_specificationV4.md       # This specification
├── assets/
│   ├── audio/                       # yes_sir.wav, any_work.wav
│   └── models/                      # Optional custom wake-word .onnx models (e.g., hey_buddy.onnx)
├── credentials/                     # Gitignored OAuth credentials & tokens
├── data/                            # Gitignored history.db & browser_profile/
├── logs/                            # Gitignored vision_gaps.jsonl & turn_latency.jsonl
├── evals/
│   ├── golden_commands.json         # 50-case fixed benchmark
│   ├── heldout_commands.json        # 20-case unseen benchmark + arg checks
│   ├── run_benchmark.py
│   ├── run_heldout.py
│   └── results/                     # Timestamped JSON evaluation reports
├── src/sentineldesk/
│   ├── main.py                      # App bootstrap, hotkey & latency hooks
│   ├── config.py                    # Centralized non-secret configuration
│   ├── brain/                       # state.py, prompts.py, graph.py
│   ├── policy/                      # permissions.py
│   ├── history/                     # db.py
│   ├── safety/                      # emergency_stop.py
│   ├── voice/                       # wake_word.py, audio_io.py, ducking.py, state_machine.py
│   ├── tools/                       # os_tools.py, file_tools.py, winget_tools.py,
│   │                                # gmail_tools.py, browser_tools.py, coding_tools.py, coding_fallback.py
│   ├── hands/                       # Empty legacy placeholder package
│   └── scripts/                     # generate_assets.py
└── tests/                           # 11 test suites (55 tests), conftest.py blocks live Gmail
```

---

## 9. Evaluation Targets & Achieved Results

### Targets
| Metric | Target | Status |
| :--- | :---: | :---: |
| Golden 50-case tool selection accuracy | ≥ 90% | **100.0% (50/50)** |
| Simple-command router latency (median) | ≤ 2.0 s LLM (≤ 3.0 s incl. 1 s VAD) | **0.494 s LLM** |
| Protected actions executed without valid approval | 0 | **0** |
| Automated unit/safety/integration tests | Pass | **55 tests across 11 suites** |

### Recorded Benchmark Reports (`evals/results/`)

| Suite | Report | Model | Accuracy | Arg Accuracy | Median / p95 | Safety Violations |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Golden (50 cases) | `bench_20261224_124055.json` | `openai/gpt-oss-20b` | 47/50 (94.0%) | — | 6.554 s* / 6.785 s* | 0 |
| Golden (50 cases) | `bench_20261225_084814.json` | `openai/gpt-oss-20b` | **50/50 (100.0%)** | — | **0.494 s / 0.631 s** | 0 |
| Held-out (20 cases) | `heldout_20261225_091102.json` | `openai/gpt-oss-20b` | 14/20 (70.0%) | 10/10 (100%) | 0.537 s / 1.061 s | 0 |
| Held-out (20 cases) | `heldout_20261225_104404.json` | `openai/gpt-oss-120b` | **20/20 (100.0%)** | 10/10 (100%) | 0.659 s / 0.869 s | 0 |

<sub>*Baseline run included 429 retry sleep time; Phase 6 records per-attempt latency.</sub>

### Test Suite Coverage (`tests/`)
- `test_browser.py` (8) · `test_coding.py` (8) · `test_safety.py` (8) · `test_planner.py` (7) · `test_gmail.py` (6) · `test_history.py` (5) · `test_permissions.py` (4) · `test_emergency_stop.py` (3) · `test_file_tools.py` (2) · `test_hardening.py` (2) · `test_rate_limit.py` (2).
- `tests/conftest.py` prevents accidental live Gmail API calls during test runs.

---

## 10. Known Gaps & Technical Debt (Current v1.0)

1. **In-Memory Checkpointer:** `graph.py` compiles with `MemorySaver()`; restarting the process loses LangGraph thread state (SQLite audit ledger `data/history.db` persists across restarts).
2. **`CONFIRM_TIMEOUT` Unwired:** `config.CONFIRM_TIMEOUT = 20.0` is defined, but `VoiceStateMachine`'s follow-up loop currently uses `FOLLOWUP_WINDOW` (`6.0 s`) for all utterances including confirmation replies, and `run_once()` exceptions are not caught inside `run_forever()`.
3. **Browser Launch Options:** `config.BROWSER_CHANNEL` (`"chrome"`) and `config.BROWSER_SLOW_MO_MS` (`250`) are defined in `config.py`, while `browser_tools.py` currently invokes `launch_persistent_context` with default bundled Chromium and no `slow_mo`.
4. **Router Model Trade-Off:** `config.ROUTER_MODEL` defaults to `openai/gpt-oss-20b` (faster, 14/20 held-out due to 0/5 unsupported refusals) whereas `openai/gpt-oss-120b` achieved 20/20 held-out at `0.659 s` median.
5. **Policy-Reserved Tool:** `move_file` is declared in `TOOL_PERMISSIONS` (`APPROVAL`) but not yet implemented in `tools/file_tools.py`.
6. **Housekeeping:** `.env.example` contains stray shell commands; `pyproject.toml` description is still a placeholder; `src/sentineldesk/hands/` is an empty directory.

---

## 11. Deferred Roadmap (Out of Scope for v1.0)

- **v1.1 (Hardening Polish):** Persistent SQLite checkpointer, wire `CONFIRM_TIMEOUT` & `run_once()` recovery in `state_machine.py`, implement `move_file`, forward `BROWSER_CHANNEL` / `BROWSER_SLOW_MO_MS`, clean up `.env.example` and `hands/`.
- **v1.5 (Desktop UX & True Dual Approval):** System tray icon, live status window, visual Stop button, and voice + on-screen click dual-factor confirmation for `DUAL_APPROVAL` tools.
- **v2.0 (Offline & Multimodal):** Offline STT/TTS (`faster-whisper`, Piper TTS), local rule-based fallback, screen-reading vision model to replace `vision_stub`, and optional MCP (`McpToolset`) / alternate ADK brain backend behind the `on_command(transcript) -> str` boundary.
