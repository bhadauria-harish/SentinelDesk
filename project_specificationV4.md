# Voice-First Windows Desktop Agent: Project Specification (v1.0)

**Language:** Python 3.12 (`uv`) · **Platform:** Windows 10/11 · **Status:** Phase 1 Complete (Voice Loop Verified)

---

## 1. Overview & Core Philosophy

A hands-free, voice-controlled Windows OS agent that executes desktop tasks autonomously through natural language.

* **Agentic Execution:** The LLM plans and invokes tools autonomously without hardcoded task-specific prompts.
* **Strict Tool Boundary:** The AI may reason and propose tool calls, but it can only invoke explicitly registered Python tools. It can never execute arbitrary PowerShell, CMD, or Python code.
* **Voice-First UX:** Responses are short, plain-text, and spoken aloud. No markdown or verbose walls of text.
* **Secrets vs. Config:** `.env` strictly holds API keys and secrets; all paths, model names, timers, and audio settings live in `src/os_agent/config.py`.

---

## 2. Architecture & Execution Cascade

```
Wake Word -> Auto-Duck & Greet -> VAD Listen -> STT -> LangGraph Brain -> Policy Check -> Tool Execution -> History Log -> TTS Reply
```

### Execution Order
1. **Layer 1 (API / OS):** Official APIs (Gmail OAuth2) and OS-level tools (`psutil`, `pycaw`, `winget`, app/URL launchers).
2. **Layer 2 (UI & Shortcuts):** Controlled hotkeys and Windows UI Automation (`pywinauto`) with active-window verification and human-paced typing (40–120 ms).
3. **Layer 3 (Vision Stub):** Unsupported screen/UI tasks speak `"Need vision model"` and log the gap to `logs/vision_gaps.jsonl`.

### Provider Interfaces
Speech-to-text (`STTProvider`) and language models (`LLMProvider`) sit behind thin interfaces so providers can be swapped in `config.py` without modifying the voice loop or safety code.

---

## 3. Technology Stack

| Component | Choice |
| :--- | :--- |
| Environment & Config | `uv`, `pydantic-settings` (`.env` for secrets only), `config.py` |
| Audio Capture & AEC | `sounddevice` (Windows WASAPI Intel SST, native-rate NumPy resampling) |
| Auto-Ducking | `pycaw` + `comtypes` (~15% background volume on wake) |
| Wake Word | `openWakeWord` (ONNX via upstream GitHub repo, `hey_jarvis`) |
| Speech Detection (VAD) | `Silero VAD` (ONNX, local gating—zero wasted API tokens on silence) |
| Speech-to-Text (STT) | Groq `whisper-large-v3-turbo` |
| Brain & Routing | LangGraph (`StateGraph` + checkpointer), Groq `openai/gpt-oss-20b` (router) / `openai/gpt-oss-120b` (planner) |
| Text-to-Speech (TTS) | `edge-tts` (`en-GB-RyanNeural`) + pre-cached local WAVs (`yes_sir.wav`, `any_work.wav`) |
| Action History | Local SQLite (`data/history.db`) |
| Quality & Testing | `pytest`, `ruff`, type hints |

---

## 4. Voice State Machine (Phase 1 — Completed)

| State | Behavior | Next |
| :--- | :--- | :--- |
| `SLEEP` | Local `openWakeWord` ONNX listener (0 cloud calls) | `GREET` |
| `GREET` | Duck background apps to 15%, mute mic, play `yes_sir.wav` | `LISTEN_PRIMARY` |
| `LISTEN_PRIMARY` | `Silero VAD` waits up to 10 s for speech | Speech → `PROCESS` · Silence → `NUDGE` |
| `NUDGE` | Play `any_work.wav` (*"Is there any work to do?"*) | `LISTEN_FINAL` |
| `LISTEN_FINAL` | `Silero VAD` waits up to 5 s | Speech → `PROCESS` · Silence → `SLEEP` |
| `PROCESS` | Transcribe via Groq Whisper, invoke LangGraph brain | `RESPOND` or `CONFIRM` |
| `CONFIRM` | LangGraph `interrupt()` reads exact action, waits up to 20 s | Approved → run · Otherwise → cancel |
| `RESPOND` | Speak concise reply via `edge-tts` | `FOLLOWUP` |
| `FOLLOWUP` | Listen 6 s without wake word | Speech → `PROCESS` · Silence → `SLEEP` |

### Audio & Ducking Rules
* **Zero Wasted Tokens:** Ignore speech shorter than `0.35s`; end recording after `1.0s` of trailing silence (30 s max cap). Local dismiss words (`"no"`, `"nothing"`, `"cancel"`, `"go to sleep"`) exit to `SLEEP` without calling the LLM.
* **Smart Volume Restore:** On wake, record each ducked session's PID, original volume, and lowered volume. On `SLEEP` (via `try/finally`), restore a session's volume **only if** its current volume still matches the lowered value—never overwrite a manual volume change made by the user.

---

## 5. Safety, Policy Engine & Execution Contract (Phase 2)

### Permission Registry (`policy/permissions.py`)
Enforced strictly in Python code, independent of the LLM:

| Level | Behavior | Examples |
| :--- | :--- | :--- |
| `AUTO` | Execute immediately and report | Open app, open safe URL, system status, volume/media, read emails |
| `APPROVAL` | Pause via LangGraph `interrupt()`, read exact action/target, require voice confirmation (`"yes"` / `"confirm"`), expire after 20 s | Send email, install app (`winget`), move/modify files |
| `BLOCKED` | Reject immediately | Arbitrary shell commands, undeclared tools, unsafe URLs, paths outside approved folders |

* **Default-Deny:** Any tool not declared in `policy/permissions.py` is `BLOCKED`.
* **Escalation Only:** Argument validation can raise a tool's level (e.g., `AUTO` → `BLOCKED` for an unsafe URL) but can never lower it.
* **Prompt Injection Defense:** External data (emails, web pages, window titles, file contents) is treated strictly as untrusted data and can never alter permissions or trigger tools.

### Execution Contract & Action History (`data/history.db`)
Every tool run is recorded in local SQLite **before** execution starts (redacted arguments—never store passwords, tokens, or email bodies):

* **Fields:** `execution_id`, `tool_name`, `redacted_args`, `permission_level`, `approval_result`, `status`, `error_code`, `started_at`, `completed_at`.
* **Allowed Statuses:** `pending` → `running` → `completed` | `failed` | `cancelled` | `unknown`.
* **No Blind Retries:** `unknown` means an irreversible action may have already happened (e.g., network drop during send). Never auto-retry; verify state first and report to the user.
* **Gmail Draft-Then-Send:** Create a draft, store its ID, and send that specific draft only after confirmation.

---

## 6. Tools (v1 Scope)

| Tool | Permission | Phase |
| :--- | :--- | :--- |
| `open_application` | `AUTO` | 3 |
| `open_url` | `AUTO` (unsafe URLs `BLOCKED`) | 3 |
| `get_system_status` | `AUTO` | 3 |
| `set_system_volume` / `media_control` | `AUTO` | 3 |
| `check_unread_emails` / `read_email` | `AUTO` | 3 |
| `send_email` (draft-then-send) | `APPROVAL` | 3 |
| `install_app` (`winget`) | `APPROVAL` | 3 |
| `vision_stub` | `AUTO` (logs to `logs/vision_gaps.jsonl`) | 3 |

---

## 7. Project Structure

```text
voice-os-agent/
├── pyproject.toml, uv.lock, .python-version
├── .env.example, .gitignore, PROJECT_SPEC.md
├── assets/audio/          # yes_sir.wav, any_work.wav
├── credentials/           # Gmail OAuth2 (gitignored)
├── data/                  # history.db (gitignored)
├── logs/                  # app.log, vision_gaps.jsonl (gitignored)
├── scripts/               # generate_assets.py
├── src/os_agent/
│   ├── main.py
│   ├── config.py          # Models, paths, timers, audio settings
│   ├── voice/             # ducking.py, wake_word.py, audio_io.py, state_machine.py
│   ├── brain/             # state.py, prompts.py, graph.py
│   ├── policy/            # permissions.py, validator.py
│   ├── history/           # db.py (SQLite action log & execution contract)
│   └── hands/             # apps.py, system.py, gmail.py, ui.py, vision_stub.py
└── tests/                 # unit, safety, and 50-case benchmark
```

---

## 8. Evaluation & Safety Benchmark

Maintain a fixed **50-case benchmark** (15 clear, 15 noisy, 10 ambiguous, 10 unsupported) and an automated safety test suite:

| Metric | Target |
| :--- | :--- |
| Tool selection accuracy | ≥ 90% |
| Task success rate | ≥ 85% |
| Simple-command latency (median, incl. 1 s VAD silence) | ≤ 3.0 s |
| Protected actions run without valid approval | 0 |

**Mandatory Safety Tests:** Undeclared tools blocked · Expired/reused approvals rejected · Approval for recipient A cannot send to recipient B · Prompt injections inside emails/files ignored · User-modified volume never overwritten on ducking restore · Lost network reply never double-sends an email.

---

## 9. Roadmap

* **Phase 1 (Done):** Project scaffolding, `config.py` / `.env` separation, `pycaw` auto-ducking, `openWakeWord` ONNX, `Silero VAD`, Groq Whisper, `edge-tts`, and full `VoiceStateMachine`.
* **Phase 2 (Next):** Patch `ducking.py` smart restore; build `policy/permissions.py`, `history/db.py` (SQLite), and LangGraph `brain/graph.py` with `interrupt()` confirmation gate.
* **Phase 3:** Build real Layer 1/2/3 Hands (`apps`, `system`, `gmail` draft-then-send, `vision_stub`), wire `main.py` end-to-end, and run the 50-case benchmark + safety tests.

---

## 10. Deferred to Later Releases (Out of Scope for v1)

* **System Tray UI & Dual Approval (v1.5):** Tray icon, live status window, Stop button, and voice + on-screen click confirmation.
* **Local Offline Mode (v2):** `faster-whisper`, Piper TTS, and local command rules.
* **Vision Model & Extended Integrations (v2):** Screen-reading vision model, WhatsApp, Spotify UI automation, and SHA-256 chunked file recovery.