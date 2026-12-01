"""Install the login agent and import the recorder into Apple Shortcuts."""
import argparse
import os
import plistlib
import subprocess
import sys
from pathlib import Path

from make_shortcut import sign_recorder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from app_paths import app_support_dir
from mobile_notes import INBOX


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault", required=True, type=Path)
    args = parser.parse_args()
    vault = args.vault.expanduser().resolve()
    if not (vault / "daily note template.md").is_file():
        parser.error("vault needs a daily note template.md")
    # Use the same Python environment as Bloviate, also when launchd starts us at login.
    import importlib.util
    for module in ("numpy", "whisper", "yaml", "webrtcvad"):
        if importlib.util.find_spec(module) is None:
            parser.error("run the installer with Bloviate's Python environment")
    directory = app_support_dir() / "mobile"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not INBOX.parent.is_dir():
        parser.error("enable iCloud Drive for Shortcuts on this Mac")
    INBOX.mkdir(exist_ok=True)
    signed = directory / "Bloviate Note.shortcut"
    sign_recorder(signed)
    label = "com.bloviate.iphone-notes"
    target = Path.home() / "Library/LaunchAgents" / (label + ".plist")
    target.parent.mkdir(exist_ok=True)
    plist = dict(Label=label, ProgramArguments=[sys.executable, str(ROOT / "src/mobile_notes.py"),
                                                "--vault", str(vault)],
                 RunAtLoad=True, StartInterval=30, ProcessType="Background", Umask=0o077,
                 StandardErrorPath=str(directory / "worker.log"))
    domain = f"gui/{os.getuid()}"
    service = f"{domain}/{label}"
    if subprocess.run(["launchctl", "print", service], capture_output=True).returncode == 0:
        subprocess.run(["launchctl", "bootout", service], check=True)
    target.write_bytes(plistlib.dumps(plist))
    subprocess.run(["launchctl", "bootstrap", domain, target], check=True)
    names = subprocess.check_output(["shortcuts", "list"], text=True).splitlines()
    if "Bloviate Note" not in names:
        subprocess.run(["open", "-a", "Shortcuts", signed], check=True)
    print(f"Recorder: {signed}\nWorker: {service}\nVault: {vault}")


if __name__ == "__main__":
    main()
