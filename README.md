# Voice OS Agent (`voice-os-agent`)

A voice-controlled Windows desktop agent built on **LangGraph** with default-deny policy gates, SQLite execution history, least-privilege Gmail integration, hardened visible Chrome automation, and a coding-agent dispatcher (Antigravity CLI + scoped LangGraph fallback).

## Architecture

1. **Voice I/O (Phase 1):** Windows Intel SST WASAPI capture with native resampling, `openWakeWord` (`hey_jarvis`), Silero VAD local gating, `pycaw` smart auto-ducking, Groq Whisper STT, and `edge-tts`.
2. **Policy Engine & History (Phase 2):** Default-deny `policy/permissions.py` (4 tiers + argument/DOM/workspace escalation) and local SQLite ledger (`data/history.db`) with redacted args, replay idempotency, and crash recovery.
3. **LangGraph Orchestrator & Hybrid Planner (Phases 3–6):** Single-step fast path + bounded `create_plan` tool (max 6 steps, max 1 replan), `interrupt()` voice confirmations with named targets, timeout-to-`UNKNOWN` halting, and global `Ctrl+Alt+X` Emergency Stop.
4. **Execution Layers:**
   - **Layer 1 (Direct OS / Files / APIs):** Windows apps, URLs, system status, volume/media, approved-folder file tools, curated `winget` installs (`DUAL_APPROVAL`), and least-privilege Gmail API (`gmail.readonly`, `gmail.compose`).
   - **Layer 2 (Hardened Visible Chrome):** Persistent isolated profile (`data/browser_profile`) running installed Google Chrome (`chromium_sandbox=True`, `accept_downloads=False`, private-network/SSRF blocking, password & file-upload hard-blocks, DOM-backed approval gates).
   - **Layer 2 (Coding Dispatcher):** Auto-detects Antigravity CLI (`agy`) / `claude` / `codex` with sandboxing, or falls back to a workspace-confined LangGraph coding sub-agent (`plan` = read-only, `edit` = `DUAL_APPROVAL` + unified diff).

## Setup

```powershell
uv sync
uv run playwright install chromium