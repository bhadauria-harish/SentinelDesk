import atexit
import contextlib
import ipaddress
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from langchain_core.tools import tool

from sentineldesk import config

_CLOSING_TAG_RE = re.compile(r"</\s*untrusted_web_content\s*>", re.IGNORECASE)
_OPENING_TAG_RE = re.compile(r"<\s*untrusted_web_content\s*>", re.IGNORECASE)

_RISKY_ACTION_RE = re.compile(
    r"\b("
    r"send|post|submit|buy|purchase|pay|checkout|order|place\s+order|"
    r"delete|remove|confirm|publish|share|reply|comment|tweet|"
    r"follow|unfollow|subscribe|unsubscribe|logout|log\s*out|sign\s*out|"
    r"transfer|book|upload|apply|accept|approve|decline|deactivate|close\s+account"
    r")\b",
    re.IGNORECASE,
)

_SENSITIVE_FIELD_RE = re.compile(
    r"\b(password|passcode|otp|one[\s-]*time|cvv|cvc|card\s*number|credit\s*card|debit\s*card|pin)\b",
    re.IGNORECASE,
)

_SEARCH_FIELD_RE = re.compile(r"\b(search|find|filter|lookup)\b", re.IGNORECASE)

_SNAPSHOT_JS = """
(args) => {
  const maxElements = args.maxElements || 60;
  const maxTextChars = args.maxTextChars || 1500;

  document.querySelectorAll('[data-sentineldesk-id]').forEach((el) => {
    el.removeAttribute('data-sentineldesk-id');
  });

  const selector = [
    'a[href]',
    'button',
    'input',
    'textarea',
    'select',
    '[role="button"]',
    '[role="link"]',
    '[role="textbox"]',
    '[role="searchbox"]',
    '[role="menuitem"]',
    '[role="tab"]',
    '[role="combobox"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[contenteditable="true"]',
  ].join(',');

  const clean = (s) => (s || '').replace(/\\s+/g, ' ').trim();
  const nodes = Array.from(document.querySelectorAll(selector));
  const elements = [];
  let nextId = 1;

  for (const el of nodes) {
    if (elements.length >= maxElements) break;

    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) {
      continue;
    }
    const rect = el.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) continue;
    // Skip far off-screen elements
    if (rect.bottom < -100 || rect.top > window.innerHeight + 300) continue;

    const tag = el.tagName.toLowerCase();
    const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : '';
    if (inputType === 'hidden') continue;

    const role = (el.getAttribute('role') || '').toLowerCase() || (
      tag === 'a' ? 'link' :
      tag === 'button' ? 'button' :
      tag === 'textarea' ? 'textbox' :
      tag === 'select' ? 'combobox' :
      tag === 'input' ? (inputType === 'search' ? 'searchbox' : 'input') :
      'element'
    );

    let label = clean(el.getAttribute('aria-label'))
      || clean(el.getAttribute('placeholder'))
      || clean(el.getAttribute('title'))
      || clean(el.innerText);

    if (!label && el.id) {
      const assoc = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (assoc) label = clean(assoc.innerText);
    }
    if (!label && tag === 'input' && inputType !== 'password') {
      label = clean(el.value || el.getAttribute('name'));
    }
    if (!label) {
      label = clean(el.getAttribute('name')) || `${tag}${inputType ? ':' + inputType : ''}`;
    }

    const id = nextId++;
    el.setAttribute('data-sentineldesk-id', String(id));

    elements.push({
      id,
      tag,
      role,
      input_type: inputType,
      label: label.slice(0, 120),
      href: tag === 'a' ? (el.getAttribute('href') || '').slice(0, 160) : '',
      is_password: inputType === 'password',
      is_file_input: inputType === 'file',
      is_submit: inputType === 'submit' || (tag === 'button' && (el.getAttribute('type') || '').toLowerCase() === 'submit'),
      is_contenteditable: el.isContentEditable === true,
    });
  }

  const rawText = clean((document.body && document.body.innerText) || '');
  const snippet = rawText.length > maxTextChars
    ? rawText.slice(0, maxTextChars).trimEnd() + ' [...truncated]'
    : rawText;

  return {
    url: window.location.href,
    title: clean(document.title),
    elements,
    text_snippet: snippet,
  };
}
"""


@dataclass(frozen=True)
class ElementMeta:
    element_id: int
    tag: str
    role: str
    input_type: str
    label: str
    href: str = ""
    is_password: bool = False
    is_file_input: bool = False
    is_submit: bool = False
    is_contenteditable: bool = False

    @property
    def is_search(self) -> bool:
        return (
            self.input_type == "search"
            or self.role == "searchbox"
            or bool(_SEARCH_FIELD_RE.search(self.label))
        )


@dataclass(frozen=True)
class IndexedWebItem:
    index: int
    text: str
    role: str
    tag: str
    href: str = ""
    input_type: str = ""
    selector_hint: str = ""
    is_password: bool = False
    is_file_input: bool = False
    is_submit: bool = False
    element_id: int = 0


@dataclass
class SnapshotState:
    url: str = ""
    title: str = ""
    elements: dict[int, ElementMeta] = field(default_factory=dict)
    indexed_items: dict[int, IndexedWebItem] = field(default_factory=dict)


_SNAPSHOT_LOCK = threading.Lock()
_LATEST_SNAPSHOT = SnapshotState()


def reset_snapshot_state() -> None:
    """Clears cached DOM snapshot metadata (used in tests and on browser close)."""
    with _SNAPSHOT_LOCK:
        _LATEST_SNAPSHOT.url = ""
        _LATEST_SNAPSHOT.title = ""
        _LATEST_SNAPSHOT.elements = {}
        _LATEST_SNAPSHOT.indexed_items = {}


def set_snapshot_state(
    url: str,
    title: str,
    elements: list[ElementMeta],
    indexed_items: list[IndexedWebItem] | None = None,
) -> None:
    with _SNAPSHOT_LOCK:
        _LATEST_SNAPSHOT.url = url
        _LATEST_SNAPSHOT.title = title
        _LATEST_SNAPSHOT.elements = {el.element_id: el for el in elements}
        if indexed_items is not None:
            _LATEST_SNAPSHOT.indexed_items = {item.index: item for item in indexed_items}
        else:
            _LATEST_SNAPSHOT.indexed_items = {}


def get_cached_element(element_id: int) -> ElementMeta | None:
    with _SNAPSHOT_LOCK:
        return _LATEST_SNAPSHOT.elements.get(int(element_id))


def peek_indexed_web_item(index: int) -> dict[str, Any] | None:
    """Returns cached metadata for 1-based indexed item without executing any browser action."""
    with _SNAPSHOT_LOCK:
        item = _LATEST_SNAPSHOT.indexed_items.get(int(index))
    if item is None:
        return None
    return {
        "index": item.index,
        "text": item.text,
        "role": item.role,
        "tag": item.tag,
        "href": item.href,
        "input_type": item.input_type,
        "selector_hint": item.selector_hint,
        "is_password": item.is_password,
        "is_file_input": item.is_file_input,
        "is_submit": item.is_submit,
        "element_id": item.element_id,
    }


def get_active_browser_context() -> dict[str, Any]:
    """Read-only active browser snapshot summary (never launches Playwright Chrome)."""
    with _SNAPSHOT_LOCK:
        url = _LATEST_SNAPSHOT.url
        title = _LATEST_SNAPSHOT.title
        items = sorted(_LATEST_SNAPSHOT.indexed_items.values(), key=lambda i: i.index)
    preview_limit = int(getattr(config, "WEB_CONTEXT_PREVIEW_ITEMS", 8))
    return {
        "active": bool(url),
        "url": url,
        "title": title,
        "indexed_items_count": len(items),
        "indexed_items_preview": [f"[{i.index}] {i.text}" for i in items[:preview_limit]],
    }


def get_cached_host() -> str:
    with _SNAPSHOT_LOCK:
        url = _LATEST_SNAPSHOT.url
    if not url:
        return ""
    return urlparse(url).netloc or url


def _domain_matches(host: str, rule: str) -> bool:
    clean_rule = rule.strip().lower().lstrip(".")
    if not clean_rule:
        return False
    return host == clean_rule or host.endswith(f".{clean_rule}")


def _is_private_or_local_host(host: str) -> bool:
    clean = host.strip().lower().rstrip(".")
    if not clean:
        return True
    if clean in {"localhost", "localhost.localdomain"} or clean.endswith((".local", ".internal", ".localhost")):
        return True
    try:
        ip = ipaddress.ip_address(clean.strip("[]"))
        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    except ValueError:
        return False


def _validate_http_url(url: str) -> tuple[bool, str]:
    cleaned = str(url or "").strip()
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").strip().lower().rstrip(".")

    if scheme not in ("http", "https") or not host:
        return False, f"Blocked unsafe or invalid URL: '{cleaned}'. Only http/https URLs with a host are allowed."

    if getattr(config, "BROWSER_BLOCK_PRIVATE_NETWORKS", True) and _is_private_or_local_host(host):
        return False, f"Blocked local/private network destination: '{host}'."

    blocked = getattr(config, "BROWSER_BLOCKED_DOMAINS", ()) or ()
    if any(_domain_matches(host, rule) for rule in blocked):
        return False, f"Blocked restricted domain: '{host}'."

    allowed = getattr(config, "BROWSER_ALLOWED_DOMAINS", ()) or ()
    if allowed and not any(_domain_matches(host, rule) for rule in allowed):
        return False, f"Domain '{host}' is not in BROWSER_ALLOWED_DOMAINS."

    return True, cleaned


def inspect_browser_action_risk(tool_name: str, args: dict[str, Any]) -> tuple[str, str]:
    """
    Returns ('auto' | 'approval' | 'blocked', reason) using real cached DOM metadata
    so policy never relies solely on LLM-provided descriptions.
    """
    if tool_name == "web_navigate":
        ok, msg = _validate_http_url(str(args.get("url", "")))
        if not ok:
            return "blocked", msg
        return "auto", "Navigate to validated http/https URL."

    if tool_name in ("web_snapshot", "web_scroll"):
        return "auto", "Read-only browser inspection/scrolling."

    if tool_name == "web_click":
        raw_id = args.get("element_id")
        desc = str(args.get("element_description", "")).strip()
        try:
            el_id = int(raw_id)
        except (TypeError, ValueError):
            return "auto", "Invalid element_id will be rejected by tool."

        meta = get_cached_element(el_id)
        if meta is None:
            # Tool refuses to click IDs absent from the latest snapshot
            return "auto", "Unmapped element_id will be rejected by tool."

        # Inside web_click:
        if meta.is_password or _SENSITIVE_FIELD_RE.search(meta.label):
            return "blocked", f"Blocked interaction with sensitive field '{meta.label}'."

        if meta.is_file_input:
            return "blocked", f"Blocked file-upload control '{meta.label}'."

        if getattr(config, "BROWSER_APPROVE_ALL_CLICKS", False):
            return "approval", f"Strict mode: click on '{meta.label}' requires confirmation."

        combined = f"{meta.label} {desc}".strip()
        if meta.is_submit or _RISKY_ACTION_RE.search(combined):
            return "approval", f"Write or submit click on '{meta.label}' requires confirmation."

        return "auto", f"Safe navigation click on '{meta.label}'."

    if tool_name == "web_open_item":
        raw_idx = args.get("index")
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            return "auto", "Invalid item index will be rejected by tool."

        item = peek_indexed_web_item(idx)
        if item is None:
            return "auto", "Out-of-range item index will be rejected by tool."

        label = str(item.get("text", "")).strip()
        if item.get("is_password") or _SENSITIVE_FIELD_RE.search(label):
            return "blocked", f"Blocked interaction with sensitive item [{idx}]: '{label}'."
        if item.get("is_file_input"):
            return "blocked", f"Blocked file-upload item [{idx}]: '{label}'."
        if getattr(config, "BROWSER_APPROVE_ALL_CLICKS", False):
            return "approval", f"Strict mode: click item [{idx}]: '{label}' requires confirmation."
        if item.get("is_submit") or _RISKY_ACTION_RE.search(label):
            return "approval", f"Write or submit item [{idx}]: '{label}' requires confirmation."
        return "auto", f"Safe navigation item [{idx}]: '{label}'."

    if tool_name == "web_type":
        raw_id = args.get("element_id")
        press_enter = bool(args.get("press_enter", False))
        try:
            el_id = int(raw_id)
        except (TypeError, ValueError):
            return "auto", "Invalid element_id will be rejected by tool."

        meta = get_cached_element(el_id)
        if meta is None:
            return "auto", "Unmapped element_id will be rejected by tool."

        # Inside web_type:
        if meta.is_password or _SENSITIVE_FIELD_RE.search(meta.label):
            return "blocked", f"Autonomous typing into sensitive field '{meta.label}' is blocked."

        if meta.is_file_input:
            return "blocked", f"Blocked file-upload input '{meta.label}'."

        if press_enter and not meta.is_search:
            return "approval", f"Submitting text into '{meta.label}' requires confirmation."

        if _RISKY_ACTION_RE.search(meta.label):
            return "approval", f"Typing into write field '{meta.label}' requires confirmation."

        return "auto", f"Safe text entry into '{meta.label}'."

    return "blocked", f"Unknown browser tool: '{tool_name}'."


def describe_browser_target(tool_name: str, args: dict[str, Any]) -> str | None:
    """Formats a clear spoken confirmation prompt using the real cached DOM label and site host."""
    if tool_name not in ("web_click", "web_type", "web_open_item"):
        return None

    host = get_cached_host()
    site_suffix = f" on {host}" if host else ""
    if tool_name == "web_open_item":
        try:
            idx = int(args.get("index", -1))
            item = peek_indexed_web_item(idx)
        except (TypeError, ValueError):
            idx = -1
            item = None
        label = str(item.get("text", "")).strip() if item else f"item {idx}"
        return f'Click item [{idx}]: "{label}"{site_suffix}? Say confirm or cancel.'

    try:
        meta = get_cached_element(int(args.get("element_id", -1)))
    except (TypeError, ValueError):
        meta = None

    label = (meta.label if meta else str(args.get("element_description", "")).strip()) or f"element {args.get('element_id')}"

    if tool_name == "web_click":
        return f"Confirm clicking '{label}'{site_suffix}? Say confirm or cancel."

    if tool_name == "web_open_item":
        raw_idx = args.get("index")
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            return "auto", "Invalid item index will be rejected by tool."

        item = peek_indexed_web_item(idx)
        if item is None:
            return "auto", "Out-of-range item index will be rejected by tool."

        label = str(item.get("text", "")).strip()
        if item.get("is_password") or _SENSITIVE_FIELD_RE.search(label):
            return "blocked", f"Blocked interaction with sensitive item [{idx}]: '{label}'."
        if item.get("is_file_input"):
            return "blocked", f"Blocked file-upload item [{idx}]: '{label}'."
        if getattr(config, "BROWSER_APPROVE_ALL_CLICKS", False):
            return "approval", f"Strict mode: click item [{idx}]: '{label}' requires confirmation."
        if item.get("is_submit") or _RISKY_ACTION_RE.search(label):
            return "approval", f"Write or submit item [{idx}]: '{label}' requires confirmation."
        return "auto", f"Safe navigation item [{idx}]: '{label}'."

    if tool_name == "web_type":
        action = "typing and submitting into" if args.get("press_enter") else "typing into"
        return f"Confirm {action} '{label}'{site_suffix}? Say confirm or cancel."

    return None


def _wrap_untrusted_web(text: str) -> str:
    cleaned = _CLOSING_TAG_RE.sub("[removed_close_tag]", text)
    cleaned = _OPENING_TAG_RE.sub("[removed_open_tag]", cleaned)
    return f"<untrusted_web_content>\n{cleaned}\n</untrusted_web_content>"


def _build_indexed_items(elements: list[ElementMeta]) -> list[IndexedWebItem]:
    max_items = int(getattr(config, "WEB_SNAPSHOT_MAX_INDEXED_ITEMS", 30))
    seen_hrefs: set[str] = set()
    items: list[IndexedWebItem] = []

    for meta in elements:
        if len(items) >= max_items:
            break
        if meta.role not in {"link", "button"} and meta.tag not in {"a", "button"} and not meta.is_file_input and not meta.is_password:
            continue
        norm_href = meta.href.strip()
        if norm_href and norm_href in seen_hrefs:
            continue
        if norm_href:
            seen_hrefs.add(norm_href)
        idx = len(items) + 1
        items.append(
            IndexedWebItem(
                index=idx,
                text=meta.label or f"{meta.role} {idx}",
                role=meta.role,
                tag=meta.tag,
                href=norm_href,
                input_type=meta.input_type,
                selector_hint=f'[data-sentineldesk-id="{meta.element_id}"]',
                is_password=meta.is_password,
                is_file_input=meta.is_file_input,
                is_submit=meta.is_submit,
                element_id=meta.element_id,
            )
        )
    return items


def _format_snapshot(raw: dict[str, Any]) -> str:
    url = str(raw.get("url", ""))
    title = str(raw.get("title", "")) or "(untitled)"
    snippet = str(raw.get("text_snippet", ""))

    metas: list[ElementMeta] = []
    elem_lines: list[str] = []
    for item in raw.get("elements") or []:
        meta = ElementMeta(
            element_id=int(item["id"]),
            tag=str(item.get("tag", "")),
            role=str(item.get("role", "")),
            input_type=str(item.get("input_type", "")),
            label=str(item.get("label", "")),
            href=str(item.get("href", "")),
            is_password=bool(item.get("is_password", False)),
            is_file_input=bool(item.get("is_file_input", False)),
            is_submit=bool(item.get("is_submit", False)),
            is_contenteditable=bool(item.get("is_contenteditable", False)),
        )
        metas.append(meta)
        extra = " [password - blocked]" if meta.is_password else (" [submit]" if meta.is_submit else "")
        elem_lines.append(f"[{meta.element_id}] ({meta.role}) {meta.label}{extra}")

    indexed = _build_indexed_items(metas)
    set_snapshot_state(url=url, title=title, elements=metas, indexed_items=indexed)

    indexed_block = (
        "\n".join(f"[{i.index}] {i.text}" for i in indexed)
        if indexed
        else "(no indexed items)"
    )
    elements_block = "\n".join(elem_lines) if elem_lines else "(no visible interactive elements)"
    rendered = (
        f"URL: {url}\n"
        f"Title: {title}\n"
        f"Indexed items ({len(indexed)}):\n"
        f"{indexed_block}\n\n"
        f"Interactive elements ({len(metas)}):\n"
        f"{elements_block}\n\n"
        f"Visible text:\n{snippet or '(empty)'}"
    )
    return _wrap_untrusted_web(rendered)


class _PersistentBrowserSession:
    """Runs sync Playwright exclusively on one dedicated worker thread."""

    def __init__(self) -> None:
        self._executor: ThreadPoolExecutor | None = None
        self._pw = None
        self._context = None
        self._page = None
        self._lock = threading.Lock()

    def _run_on_browser_thread(self, fn, *args, timeout_s: float | None = None):
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="playwright-agent")
            executor = self._executor

        limit = float(timeout_s if timeout_s is not None else config.BROWSER_TIMEOUT_S)
        future = executor.submit(fn, *args)
        try:
            return future.result(timeout=limit + 2.0)
        except FuturesTimeoutError as exc:
            raise TimeoutError(f"Browser action timed out after {limit:.0f}s.") from exc
        except Exception as exc:
            if "timeout" in type(exc).__name__.lower():
                raise TimeoutError(str(exc)) from exc
            raise

    def _ensure_page(self):
        if self._page is not None:
            with contextlib.suppress(Exception):
                if not self._page.is_closed():
                    return self._page
            self._page = None

        if self._context is not None:
            try:
                open_pages = [p for p in self._context.pages if not p.is_closed()]
                self._page = open_pages[-1] if open_pages else self._context.new_page()
                return self._page
            except Exception:  # noqa: BLE001 - Playwright context may be disconnected
                self._cleanup_sync()

        from playwright.sync_api import sync_playwright

        profile_dir = config.BROWSER_PROFILE_DIR
        profile_dir.mkdir(parents=True, exist_ok=True)

        self._pw = sync_playwright().start()
        self._context = self._pw.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=bool(config.BROWSER_HEADLESS),
            viewport={"width": 1280, "height": 800},
        )
        timeout_ms = int(float(config.BROWSER_TIMEOUT_S) * 1000)
        self._context.set_default_timeout(timeout_ms)
        self._context.set_default_navigation_timeout(timeout_ms)

        open_pages = [p for p in self._context.pages if not p.is_closed()]
        self._page = open_pages[-1] if open_pages else self._context.new_page()
        return self._page

    def _snapshot_sync(self, page) -> dict[str, Any]:
        return page.evaluate(
            _SNAPSHOT_JS,
            {
                "maxElements": int(config.BROWSER_MAX_ELEMENTS),
                "maxTextChars": int(config.BROWSER_MAX_TEXT_CHARS),
                
            },
        )

    def _active_page_after_action(self):
        """Follows newly opened tabs if a click opened target=_blank."""
        if self._context is not None:
            open_pages = [p for p in self._context.pages if not p.is_closed()]
            if open_pages:
                self._page = open_pages[-1]
        return self._page

    def _navigate_sync(self, url: str) -> dict[str, Any]:
        page = self._ensure_page()
        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_timeout(400)
        return self._snapshot_sync(page)

    def _read_snapshot_sync(self) -> dict[str, Any]:
        if self._page is None or self._page.is_closed():
            raise RuntimeError("No active browser tab is open. Call web_navigate first.")
        return self._snapshot_sync(self._page)

    def _click_sync(self, element_id: int) -> dict[str, Any]:
        if self._page is None or self._page.is_closed():
            raise RuntimeError("No active browser tab is open. Call web_navigate first.")
        locator = self._page.locator(f'[data-sentineldesk-id="{element_id}"]').first
        locator.scroll_into_view_if_needed()
        locator.click()
        self._page.wait_for_timeout(500)
        page = self._active_page_after_action()
        return self._snapshot_sync(page)

    def _type_sync(self, element_id: int, text: str, press_enter: bool) -> dict[str, Any]:
        if self._page is None or self._page.is_closed():
            raise RuntimeError("No active browser tab is open. Call web_navigate first.")
        locator = self._page.locator(f'[data-sentineldesk-id="{element_id}"]').first
        locator.scroll_into_view_if_needed()
        locator.click()
        try:
            locator.fill(text)
        except Exception:  # noqa: BLE001 - fallback to typing for contenteditable widgets
            self._page.keyboard.type(text, delay=20)
        if press_enter:
            locator.press("Enter")
            self._page.wait_for_timeout(500)
        else:
            self._page.wait_for_timeout(200)
        page = self._active_page_after_action()
        return self._snapshot_sync(page)

    def _scroll_sync(self, direction: str) -> dict[str, Any]:
        if self._page is None or self._page.is_closed():
            raise RuntimeError("No active browser tab is open. Call web_navigate first.")
        d = direction.strip().lower()
        if d == "down":
            self._page.evaluate("window.scrollBy(0, Math.round(window.innerHeight * 0.8))")
        elif d == "up":
            self._page.evaluate("window.scrollBy(0, -Math.round(window.innerHeight * 0.8))")
        elif d == "top":
            self._page.evaluate("window.scrollTo(0, 0)")
        elif d == "bottom":
            self._page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        else:
            raise ValueError("direction must be one of: down, up, top, bottom.")
        self._page.wait_for_timeout(300)
        return self._snapshot_sync(self._page)

    def _cleanup_sync(self) -> None:
        if self._context is not None:
            with contextlib.suppress(Exception):
                self._context.close()
        if self._pw is not None:
            with contextlib.suppress(Exception):
                self._pw.stop()
        self._page = None
        self._context = None
        self._pw = None
        reset_snapshot_state()

    def navigate(self, url: str) -> dict[str, Any]:
        return self._run_on_browser_thread(self._navigate_sync, url)

    def snapshot(self) -> dict[str, Any]:
        return self._run_on_browser_thread(self._read_snapshot_sync)

    def click(self, element_id: int) -> dict[str, Any]:
        return self._run_on_browser_thread(self._click_sync, element_id)

    def type_text(self, element_id: int, text: str, press_enter: bool) -> dict[str, Any]:
        return self._run_on_browser_thread(self._type_sync, element_id, text, press_enter)

    def scroll(self, direction: str) -> dict[str, Any]:
        return self._run_on_browser_thread(self._scroll_sync, direction)

    def close(self) -> None:
        with self._lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            with contextlib.suppress(Exception):
                executor.submit(self._cleanup_sync).result(timeout=5.0)
            executor.shutdown(wait=False)
        else:
            reset_snapshot_state()


_SESSION = _PersistentBrowserSession()


def _get_browser_session() -> _PersistentBrowserSession:
    return _SESSION


def close_browser_session() -> None:
    _SESSION.close()


atexit.register(close_browser_session)


@tool
def web_navigate(url: str) -> str:
    """Open an http/https URL in the persistent interactive browser tab and return its numbered snapshot in one single step (no create_plan needed)."""
    ok, result = _validate_http_url(url)
    if not ok:
        return result
    raw = _get_browser_session().navigate(result)
    return _format_snapshot(raw)


@tool
def web_snapshot() -> str:
    """Read the current open browser tab's URL, title, numbered interactive elements, and visible text."""
    try:
        raw = _get_browser_session().snapshot()
        return _format_snapshot(raw)
    except RuntimeError as exc:
        return str(exc)


@tool
def web_click(element_id: int, element_description: str = "") -> str:
    """Click interactive element [element_id] from the latest web snapshot and return the updated page snapshot."""
    meta = get_cached_element(element_id)
    if meta is None:
        return (
            f"Element [{element_id}] is not in the current snapshot. "
            "Call web_snapshot() first to see valid element IDs."
        )
    try:
        raw = _get_browser_session().click(int(element_id))
        return _format_snapshot(raw)
    except RuntimeError as exc:
        return str(exc)


@tool
def web_type(element_id: int, text: str, press_enter: bool = False) -> str:
    """Type text into input element [element_id] from the latest web snapshot. Set press_enter=True to submit."""
    meta = get_cached_element(element_id)
    if meta is None:
        return (
            f"Element [{element_id}] is not in the current snapshot. "
            "Call web_snapshot() first to see valid element IDs."
        )
    try:
        raw = _get_browser_session().type_text(int(element_id), text, bool(press_enter))
        return _format_snapshot(raw)
    except RuntimeError as exc:
        return str(exc)


@tool
def web_scroll(direction: str = "down") -> str:
    """Scroll the current browser tab ('down', 'up', 'top', or 'bottom') and return an updated snapshot."""
    try:
        raw = _get_browser_session().scroll(direction)
        return _format_snapshot(raw)
    except (RuntimeError, ValueError) as exc:
        return str(exc)


@tool
def web_open_item(index: int) -> str:
    """Open or click numbered item [index] (1-based) from the latest indexed browser snapshot and return the refreshed snapshot."""
    try:
        idx = int(index)
    except (TypeError, ValueError):
        return f"Invalid item index '{index}'. Provide a positive integer from the indexed snapshot."

    if idx < 1:
        return "Item index must be 1 or greater."

    item = peek_indexed_web_item(idx)
    if item is None:
        return (
            f"Item [{idx}] is not in the current indexed snapshot. "
            "Call web_snapshot() or web_navigate() first."
        )

    href = str(item.get("href", "")).strip()
    if href and href.lower().startswith(("http://", "https://", "javascript:", "file:", "ftp:")):
        ok, msg = _validate_http_url(href)
        if not ok:
            return msg

    try:
        element_id = int(item.get("element_id", 0))
        raw = _get_browser_session().click(element_id)
        return _format_snapshot(raw)
    except RuntimeError as exc:
        return str(exc)


BROWSER_TOOLS = [web_navigate, web_snapshot, web_click, web_type, web_scroll, web_open_item]


def open_profile_for_manual_login(start_url: str = "https://www.google.com") -> None:
    """Opens the persistent Chromium profile so you can log in manually once (no password automation)."""
    from playwright.sync_api import sync_playwright

    profile_dir = config.BROWSER_PROFILE_DIR
    profile_dir.mkdir(parents=True, exist_ok=True)
    print(f"Opening persistent browser profile at: {profile_dir}")
    print("Log into any sites you want the agent to access, then close the browser window.")

    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
            viewport={"width": 1280, "height": 800},
        )
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(start_url, wait_until="domcontentloaded")
        with contextlib.suppress(Exception):
            ctx.wait_for_event("close", timeout=0)


if __name__ == "__main__":
    open_profile_for_manual_login()