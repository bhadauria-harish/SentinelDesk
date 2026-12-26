from sentineldesk import config
from sentineldesk.tools import file_tools, os_tools
from sentineldesk.tools.fuzzy import resolve_app_name, resolve_folder_name


def test_app_resolver_fixes_chrom_and_common_typos():
    assert resolve_app_name("chrom", os_tools.APP_REGISTRY).resolved == "chrome"
    assert resolve_app_name("chroem", os_tools.APP_REGISTRY).resolved == "chrome"
    assert resolve_app_name("notpad", os_tools.APP_REGISTRY).resolved == "notepad"
    assert resolve_app_name("whats app", os_tools.APP_REGISTRY).resolved in {"whatsapp", "whats app"}
    assert resolve_app_name("the chrome browser", os_tools.APP_REGISTRY).resolved == "chrome"
    assert resolve_app_name("vs code", os_tools.APP_REGISTRY).resolved in {"vscode", "vs code"}


def test_app_resolver_rejects_short_noise_and_unrelated_words():
    assert resolve_app_name("a", os_tools.APP_REGISTRY).resolved is None
    assert resolve_app_name("ch", os_tools.APP_REGISTRY).resolved is None
    assert resolve_app_name("xyzzy", os_tools.APP_REGISTRY).resolved is None
    assert resolve_app_name("calculator_evil", os_tools.APP_REGISTRY).resolved is None


def test_resolver_flags_ambiguous_close_candidates():
    registry = {"chrome": "chrome.exe", "chromium": "chromium.exe"}
    result = resolve_app_name("chromi", registry, aliases={})
    assert result.resolved is None
    assert result.match_type == "ambiguous"
    assert "chrome" in result.candidates
    assert "chromium" in result.candidates


def test_folder_resolver_fixes_typos_and_blocks_traversal(tmp_path, monkeypatch):
    desktop = tmp_path / "Desktop"
    documents = tmp_path / "Documents"
    downloads = tmp_path / "Downloads"
    for d in (desktop, documents, downloads):
        d.mkdir()
    monkeypatch.setattr(config, "APPROVED_FOLDERS", [desktop, documents, downloads])

    assert resolve_folder_name("downlods", config.APPROVED_FOLDERS).resolved == "downloads"
    assert resolve_folder_name("desktp", config.APPROVED_FOLDERS).resolved == "desktop"
    assert resolve_folder_name("my docs", config.APPROVED_FOLDERS).resolved == "documents"

    # Path traversal and absolute unapproved paths must bypass fuzzy matching and stay blocked
    assert "Access denied" in file_tools.list_files.invoke({"folder": "../../Windows/System32"})
    assert "Access denied" in file_tools.list_files.invoke({"folder": r"C:\Windows"})
    assert "Access denied" in file_tools.open_folder.invoke({"folder": r"C:\Windows\System32"})


def test_open_application_and_open_folder_use_fuzzy_resolution_safely(tmp_path, monkeypatch):
    launched: list[str] = []
    monkeypatch.setattr(os_tools.os, "startfile", launched.append)
    monkeypatch.setattr(os_tools.shutil, "which", lambda target: None)

    # Fuzzy alias launch resolves "chrom" -> chrome
    reply = os_tools.open_application.invoke({"app_name": "chrom"})
    assert "Chrome" in reply
    assert launched == ["chrome"]

    # Ambiguous registry entry must launch nothing and ask for clarification
    monkeypatch.setattr(
        os_tools,
        "APP_REGISTRY",
        {"chrome": "chrome.exe", "chromium": "chromium.exe"},
    )
    monkeypatch.setattr(
        os_tools, "resolve_app_name", lambda name, reg: resolve_app_name(name, reg, aliases={})
    )
    amb_reply = os_tools.open_application.invoke({"app_name": "chromi"})
    assert "Did you mean" in amb_reply
    assert len(launched) == 1

    # Fuzzy open_folder resolves "downlods" -> Downloads inside tmp_path
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    monkeypatch.setattr(config, "APPROVED_FOLDERS", [downloads])
    folder_reply = file_tools.open_folder.invoke({"folder": "downlods"})
    assert "Downloads" in folder_reply
    assert str(downloads.resolve()) in launched
