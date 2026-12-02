"""Deliver recordings from the iPhone shortcut to an Obsidian daily note."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from app_paths import app_support_dir, config_path, load_dotenv

INBOX = Path.home() / "Library/Mobile Documents/iCloud~is~workflow~my~workflows/Documents/Bloviate Inbox"
PACIFIC = ZoneInfo("America/Los_Angeles")
SECTION = "## Notes & Thoughts"


class NoSpeechError(ValueError):
    """The recording decoded but did not contain detectable speech."""


class RecordingTooLong(ValueError):
    """The decoded recording exceeds the requested duration limit."""


_UNCHECKED = object()


def atomic_write(path, data, before=_UNCHECKED):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            if before is None:
                # Concurrent creation (for example by Obsidian) wins; retry its new contents.
                os.link(tmp, path)
                return
            if before is not _UNCHECKED and path.read_bytes() != before:
                raise RuntimeError("daily note changed during capture")
            if path.exists():
                os.chmod(tmp, path.stat().st_mode & 0o777)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def daily_note(vault, job):
    stamp = datetime.fromisoformat(job["recorded_at"]).astimezone(PACIFIC)
    month = stamp.strftime("%B")
    path = vault / str(stamp.year) / month / f"{month}  {stamp.day:02}  {stamp.year}.md"
    marker = f'<!-- bloviate:{job["id"]} -->'
    before = path.read_bytes() if path.exists() else None
    if before is None:
        content = (vault / "daily note template.md").read_text()
        content = content.replace("{{date:YYYY-MM-DD}}", stamp.date().isoformat()).replace(
            "{{date:dddd, MMMM D, YYYY}}", f"{stamp:%A}, {month} {stamp.day}, {stamp.year}"
        )
        if "{{" in content:
            raise RuntimeError("daily template has unresolved placeholders")
    else:
        content = before.decode()
    if marker in content:
        return path
    if re.search(r"^(<<<<<<< |=======\s*$|>>>>>>> )", content, re.M):
        raise RuntimeError("daily note contains conflict markers")
    newline = "\r\n" if "\r\n" in content else "\n"
    heading = re.search(r"^## Notes & Thoughts[ \t]*\r?$", content, re.M)
    if heading is None:
        content = content.rstrip("\r\n") + newline * 2 + SECTION + newline
        end = len(content)
    else:
        following = re.search(r"^#{1,2} ", content[heading.end():], re.M)
        end = heading.end() + following.start() if following else len(content)
        if content[heading.end():end].strip() == "-":
            content = content[:heading.end()] + content[end:]
            end = heading.end()
    # Indent continuation lines so spoken Markdown stays within this bullet.
    text = (newline + "  ").join(job["text"].strip().splitlines())
    entry = f"- {stamp:%H:%M} {text} {marker}"
    result = content[:end].rstrip("\r\n") + newline * 2 + entry + newline
    if content[end:]:
        result += newline + content[end:]
    atomic_write(path, result.encode(), before)
    if marker not in path.read_text():
        raise RuntimeError("daily note readback failed")
    return path


def check_vault_git(vault):
    if not (vault / ".git").exists():
        return
    git = ["git", "-C", str(vault)]
    git_dir = Path(subprocess.check_output([*git, "rev-parse", "--absolute-git-dir"], text=True).strip())
    operations = ("index.lock", "rebase-merge", "rebase-apply", "MERGE_HEAD",
                  "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_LOG")
    if any((git_dir / name).exists() for name in operations):
        raise RuntimeError("vault has a Git operation in progress")
    if subprocess.check_output([*git, "ls-files", "--unmerged"]):
        raise RuntimeError("vault has unresolved Git conflicts")


def append_with_lease(vault, receipt):
    lease = vault / ".scripts/automation/bronniopollis-producer.sh"
    if lease.is_file():
        subprocess.run([lease, "run", "bloviate-iphone", "300", "--", sys.executable,
                        __file__, "--vault", vault, "--deliver", receipt], check=True)
    else:
        check_vault_git(vault)
        daily_note(vault, json.loads(receipt.read_bytes()))


def decode(path, rate, *, max_seconds=None):
    import numpy as np
    with tempfile.TemporaryDirectory() as work:
        wav = Path(work) / "capture.wav"
        if max_seconds is not None and path.suffix == ".webm":
            # Core Audio doesn't read WebM. Restrict FFmpeg to this local
            # container and decode one extra second to detect overlong clips.
            command = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file",
                       "-f", "matroska", "-i", path, "-map", "0:a:0", "-t", str(max_seconds + 1),
                       "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", wav]
        else:
            command = ["/usr/bin/afconvert", "-f", "WAVE", "-d", f"LEI16@{rate}", "-c", "1", path, wav]
        subprocess.run(command, check=True, capture_output=True, timeout=60 if max_seconds is not None else None)
        with wave.open(str(wav)) as stream:
            if max_seconds is not None and stream.getnframes() > rate * max_seconds:
                raise RecordingTooLong("recording exceeds the duration limit")
            return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768


def transcribe(audio, config, *, target_app="Obsidian"):
    from noise_suppressor import NoiseSuppressor
    from post_processor import PostProcessor
    from transcriber import Transcriber

    gate = NoiseSuppressor(config)
    if not audio.size or not gate.has_speech(audio):
        raise NoSpeechError("no speech detected")
    load_dotenv()
    engine = Transcriber(config, prerecorded_only=True)
    try:
        text, provider = engine.transcribe_with_priority(
            audio, engine.get_final_pass_provider_priority(), mode="dictation"
        )
    finally:
        engine.shutdown()
    if not text or not text.strip():
        raise RuntimeError("no transcription provider returned text")
    result = PostProcessor(config).process(text, target_app=target_app)
    return dict(text=result.text, original_text=text, post_processing_mode=result.mode, provider=provider)


def track(job, config, audio):
    from achievement_service import AchievementService
    from history_store import HistoryStore
    from training_capture import TrainingCapture

    record_id = None
    if config["history"]["enabled"]:
        record_id = HistoryStore().add_transcript(
            text=job["text"], original_text=job["original_text"], provider=job["provider"],
            post_processing_mode=job["post_processing_mode"], audio_device="iPhone",
            target_app="Obsidian", target_window="Daily note", output_action="saved",
            duration_s=job["duration_s"], created_at=job["recorded_at"], capture_key=job["id"],
        )
        if config["achievements"]["enabled"]:
            AchievementService(config).evaluate()
    capture = TrainingCapture(config)
    if capture.enabled:
        import numpy as np
        capture.record(raw_audio=audio, history_id=record_id, audio_device="iPhone",
                       raw_rms=float(np.sqrt(np.mean(audio ** 2))), provider=job["provider"],
                       transcript=job["original_text"], output_text=job["text"], stream_text=None,
                       target_app="Obsidian", outcome="saved", capture_id=job["id"])


def process(source, vault, state):
    from settings_service import load_yaml_config

    stat = source.stat()
    h = hashlib.sha256(os.fsencode(source.name) + b"\0")
    with source.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    capture_id = h.hexdigest()
    receipt = state / (capture_id + ".json")
    done = state / (capture_id + ".done")
    if not done.exists():
        config, _ = load_yaml_config(config_path())
        rate = config["audio"]["sample_rate"]
        audio = decode(source, rate)
        if receipt.exists():
            job = json.loads(receipt.read_bytes())
        else:
            job = transcribe(audio, config)
            # Shortcuts creates the audio when recording starts and modifies it at Stop.
            # A rehydrated or copied file can have a newer birth time than its mtime.
            recorded = min(getattr(stat, "st_birthtime", stat.st_mtime), stat.st_mtime)
            job.update(id=capture_id, duration_s=len(audio) / rate,
                       recorded_at=datetime.fromtimestamp(recorded, timezone.utc).isoformat())
            atomic_write(receipt, json.dumps(job).encode())
        append_with_lease(vault, receipt)
        track(job, config, audio)
        atomic_write(done, b"")
    receipt.unlink(missing_ok=True)
    # Never delete a replacement delivered at the same name while we worked.
    latest = source.stat()
    if (latest.st_ino, latest.st_mtime_ns, latest.st_size) == (stat.st_ino, stat.st_mtime_ns, stat.st_size):
        source.unlink()


def drain(inbox, vault, state):
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (state / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        for source in sorted(inbox.iterdir()):
            if source.is_symlink() or not source.is_file():
                continue
            placeholder = source.name.lower().endswith(".m4a.icloud")
            if not placeholder and source.suffix.lower() != ".m4a":
                continue
            # File Provider can expose a full-sized entry with no local bytes yet.
            # A launch agent opening it may get EDEADLK without initiating a download.
            if placeholder or getattr(source.stat(), "st_flags", 0) & getattr(stat, "SF_DATALESS", 0x40000000):
                try:
                    subprocess.run(["/usr/bin/brctl", "download", source], capture_output=True, timeout=15)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    print(f"iCloud download deferred: {exc}", file=sys.stderr)
                continue
            retry = state / (hashlib.sha256(os.fsencode(source.name)).hexdigest() + ".retry")
            if retry.exists() and time.time() - retry.stat().st_mtime < 120:
                continue
            try:
                process(source, vault, state)
                retry.unlink(missing_ok=True)
            except NoSpeechError:
                attention = inbox / "Needs attention"
                attention.mkdir(exist_ok=True)
                source.rename(attention / f"{source.stem} ({uuid.uuid4().hex[:8]}){source.suffix}")
                retry.unlink(missing_ok=True)
                print("Recording with no detectable speech moved to Needs attention.", file=sys.stderr)
            except Exception as exc:
                retry.touch()
                print(f"Recording retained for retry: {type(exc).__name__}: {exc}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault", type=Path, required=True)
    parser.add_argument("--inbox", type=Path, default=INBOX)
    parser.add_argument("--deliver", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.deliver:
        check_vault_git(args.vault)
        daily_note(args.vault, json.loads(args.deliver.read_bytes()))
    else:
        # Some providers log transcript text on stdout. Keep private speech out of launchd logs.
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            drain(args.inbox, args.vault, app_support_dir() / "mobile" / "receipts")


if __name__ == "__main__":
    main()
