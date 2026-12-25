import shutil
import subprocess

from langchain_core.tools import tool

# Curated allowlist of verified winget package IDs
WINGET_PACKAGES: dict[str, str] = {
    "vlc": "VideoLAN.VLC",
    "7zip": "7zip.7zip",
    "7-zip": "7zip.7zip",
    "notepad++": "Notepad++.Notepad++",
    "obsidian": "Obsidian.Obsidian",
    "discord": "Discord.Discord",
    "postman": "Postman.Postman",
    "git": "Git.Git",
    "vscode": "Microsoft.VisualStudioCode",
    "vs code": "Microsoft.VisualStudioCode",
}


@tool
def install_app(app_name: str) -> str:
    """Install a supported Windows application via winget (requires user confirmation)."""
    if not shutil.which("winget"):
        return "winget is not available on this PC."

    key = app_name.strip().lower()
    pkg_id = WINGET_PACKAGES.get(key)
    if not pkg_id:
        supported = ", ".join(sorted(WINGET_PACKAGES.keys()))
        return f"'{app_name}' is not in the approved install list. Supported apps: {supported}."

    try:
        result = subprocess.run(
            [
                "winget",
                "install",
                "--id",
                pkg_id,
                "--exact",
                "--silent",
                "--accept-package-agreements",
                "--accept-source-agreements",
            ],
            capture_output=True,
            text=True,
            timeout=180,
            shell=False,
            check=False,
        )
        if result.returncode == 0:
            return f"Installed {app_name} successfully."
        if result.returncode in {-1978335189, 2316632107}:
            return f"{app_name} is already installed and up to date."
        output = result.stdout[-200:].strip() or result.stderr[-200:].strip()
        return f"winget finished with code {result.returncode}: {output}"
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Installation of {app_name} timed out after 3 minutes.") from exc
    except OSError as exc:
        return f"Failed to install {app_name}: {exc}"


WINGET_TOOLS = [install_app]