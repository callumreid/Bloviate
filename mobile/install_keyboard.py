"""Install the iPhone keyboard transcription receiver as a macOS login agent."""
import argparse
import importlib
import json
import errno
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "com.bloviate.iphone-keyboard"
PROXY = "http://127.0.0.1:8765"
HTTPS_PORT = 8443


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bloviate-home", type=Path,
                        help="Use a specific Bloviate config and dictionary directory.")
    args = parser.parse_args()
    tailscale = shutil.which("tailscale") or "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    state = json.loads(subprocess.check_output([tailscale, "status", "--json"]))
    if state.get("BackendState") != "Running":
        parser.error("Connect this Mac to Tailscale first.")
    node = state["Self"]
    login = state.get("User", {}).get(str(node["UserID"]), {}).get("LoginName")
    host = node["DNSName"].rstrip(".")
    if not login or not host:
        parser.error("Tailscale must identify this Mac with a user and DNS name.")
    address = f"{host}:{HTTPS_PORT}"
    serve = json.loads(subprocess.check_output([tailscale, "serve", "status", "--json"])) or {}
    website = serve.get("Web", {}).get(address, {})
    occupied = str(HTTPS_PORT) in serve.get("TCP", {})
    if serve.get("AllowFunnel", {}).get(address) or (
        occupied and website.get("Handlers") != {"/": {"Proxy": PROXY}}
    ):
        parser.error(f"Port {HTTPS_PORT} already serves a different service or allows public access.")

    # Catch missing dependencies before replacing a working service.
    sys.path.insert(0, str(ROOT / "src"))
    for module in ("noise_suppressor", "post_processor", "settings_service", "transcriber"):
        importlib.import_module(module)

    environment = {"PATH": os.pathsep.join([str(Path(sys.executable).parent),
                                            "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"])}
    if args.bloviate_home:
        home = args.bloviate_home.expanduser().resolve()
        if not (home / "config.yaml").is_file():
            parser.error("--bloviate-home needs a Bloviate config.yaml")
        environment["BLOVIATE_HOME"] = str(home)

    domain = f"gui/{os.getuid()}"
    service = f"{domain}/{LABEL}"
    target = Path.home() / "Library/LaunchAgents" / (LABEL + ".plist")
    target.parent.mkdir(parents=True, exist_ok=True)
    plist = dict(Label=LABEL, ProgramArguments=[
        sys.executable, str(ROOT / "src/mobile_dictation.py"), "--tailscale-login", login
    ], EnvironmentVariables=environment, RunAtLoad=True, KeepAlive=True, Umask=0o077)
    loaded = subprocess.run(["launchctl", "print", service], capture_output=True).returncode == 0
    contents = plistlib.dumps(plist)
    same_config = target.is_file() and target.read_bytes() == contents
    if same_config and loaded:
        subprocess.run(["launchctl", "kickstart", "-k", service], check=True)
    else:
        if not same_config:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
                f.write(contents)
            os.replace(f.name, target)
        if loaded:
            subprocess.run(["launchctl", "bootout", service], check=True)
        # A completed bootout can briefly leave the old job registered with launchd.
        for attempt in range(20):
            load = subprocess.run(["launchctl", "bootstrap", domain, target], capture_output=True)
            if not load.returncode:
                break
            if load.returncode != errno.EIO or not loaded or attempt == 19:
                parser.exit(1, load.stderr.decode(errors="replace"))
            time.sleep(0.25)
    request = urllib.request.Request(PROXY + "/v1/models", headers={"Tailscale-User-Login": login})
    for _ in range(30):
        try:
            with urllib.request.urlopen(request, timeout=2) as response:
                if json.load(response)["data"][0]["id"] == "bloviate":
                    break
        except (OSError, ValueError, KeyError, IndexError):
            pass
        time.sleep(0.25)
    else:
        parser.exit(1, "The local dictation receiver did not start. Check launchctl and port 8765.\n")
    subprocess.run([tailscale, "serve", "--bg", f"--https={HTTPS_PORT}", "--yes", PROXY], check=True)
    print(f"Diction → Self-Hosted → Gateway URL: https://{address}\nLeave API Key empty. Tailscale authenticates your phone.")


if __name__ == "__main__":
    main()
