"""Serve Bloviate text-field dictation on loopback, behind a private HTTPS proxy."""
from __future__ import annotations

import argparse
import contextlib
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import wave

from app_paths import config_path
from mobile_notes import decode, NoSpeechError, RecordingTooLong, transcribe

MAX_BODY_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 600
MODEL = "bloviate"
MODEL_CATALOG = {
    "object": "list",
    "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": "custom"}],
    "providers": [{"id": "custom", "name": "Bloviate", "models": [{
        "id": MODEL, "name": "Bloviate", "description": "Mac dictation settings",
        "available": True,
    }]}],
    "capabilities": dict.fromkeys(
        ("llm", "text_process", "text_suggest", "text_summarize", "formatting",
         "pairing", "key_rotation", "preview", "preview_opus", "chat", "vocabulary_judge"), False,
    ),
}


class RequestError(ValueError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


def recording_from_form(content_type, body):
    """Read Diction's multipart upload. Its single-model requests omit model."""
    mime_headers = b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n"
    message = BytesParser(policy=policy.default).parsebytes(mime_headers + body)
    if not message.is_multipart() or message.defects:
        raise RequestError(400, "Invalid multipart upload.")
    files = [
        part for part in message.iter_parts()
        if part.get_content_disposition() == "form-data"
        and part.get_param("name", header="content-disposition") == "file"
    ]
    if len(files) != 1 or files[0].is_multipart():
        raise RequestError(400, "Send one recording in the file field.")
    data = files[0].get_payload(decode=True)
    if not data:
        raise RequestError(400, "The recording is empty.")
    # Use only a known extension as a hint for Core Audio, never a client path.
    suffix = Path(files[0].get_filename() or "").suffix.lower()
    if suffix not in {".m4a", ".wav", ".mp3", ".mp4", ".caf", ".aac", ".aiff", ".flac", ".ogg", ".opus"}:
        suffix = ".audio"
    return data, suffix


def dictate(data, suffix):
    from settings_service import load_yaml_config

    config, _ = load_yaml_config(config_path())
    with tempfile.TemporaryDirectory() as folder:
        if data.startswith(b"\x1a\x45\xdf\xa3"):
            # Some upload clients omit a filename. Identify WebM by its EBML header.
            suffix = ".webm"
            if not shutil.which("ffmpeg"):
                raise RequestError(415, "WebM recordings require FFmpeg on the Bloviate Mac.")
        source = Path(folder) / ("capture" + suffix)
        source.write_bytes(data)
        try:
            audio = decode(source, config["audio"]["sample_rate"], max_seconds=MAX_SECONDS)
        except RecordingTooLong as exc:
            raise RequestError(413, f"Record up to {MAX_SECONDS // 60} minutes at a time.") from exc
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, EOFError, wave.Error) as exc:
            raise RequestError(422, "Could not decode this recording.") from exc
    try:
        result = transcribe(audio, config, target_app="iPhone keyboard")
    except NoSpeechError as exc:
        raise RequestError(422, "No speech detected.") from exc
    return result["text"]


class DictationServer(ThreadingHTTPServer):
    def __init__(self, port, auth_header, auth_value):
        if not auth_value or not auth_value.strip():
            raise ValueError("An authenticated identity is required.")
        self.auth_header = auth_header
        self.auth_value = auth_value.encode("utf-8")
        self.transcribing = threading.Lock()
        self.completed_dictations = 0
        # Tailscale Serve removes inbound identity headers and supplies its own.
        # The backend must be reachable only by the trusted local proxy/host.
        super().__init__(("127.0.0.1", port), DictationHandler)


class DictationHandler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *args):
        # Never put a transcript, user-supplied URL or audio into a log.
        pass

    def reply(self, status, payload):
        body = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        values = self.headers.get_all(self.server.auth_header, [])
        if len(values) == 1 and secrets.compare_digest(values[0].encode("utf-8"), self.server.auth_value):
            return True
        self.reply(401, {"error": "Authorization required."})
        return False

    def do_GET(self):
        if not self.authorized():
            return
        if self.path == "/health":
            self.reply(200, {"status": "ok", "version": "dev", "image_ref": "bloviate",
                             "completed_dictations": self.server.completed_dictations})
        elif self.path == "/v1/models":
            self.reply(200, MODEL_CATALOG)
        else:
            self.reply(404, {"error": "Unknown route."})

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/v1/audio/transcriptions":
            self.reply(404, {"error": "Unknown route."})
            return
        if self.headers.get_content_type() != "multipart/form-data":
            self.reply(415, {"error": "Send multipart/form-data with a file field."})
            return
        sizes = self.headers.get_all("Content-Length", [])
        if (len(sizes) != 1 or not sizes[0].isascii() or not sizes[0].isdecimal()
                or "Transfer-Encoding" in self.headers):
            self.reply(411, {"error": "Provide the recording's Content-Length."})
            return
        if len(sizes[0]) > 9 or int(sizes[0]) > MAX_BODY_BYTES:
            self.reply(413, {"error": "Upload a recording smaller than 25 MiB."})
            return
        if not self.server.transcribing.acquire(blocking=False):
            self.reply(429, {"error": "Bloviate is transcribing another recording. Try again."})
            return
        try:
            size = int(sizes[0])
            body = self.rfile.read(size)
            if len(body) != size:
                raise RequestError(400, "The upload ended early.")
            data, suffix = recording_from_form(self.headers["Content-Type"], body)
            text = dictate(data, suffix)
        except RequestError as exc:
            self.reply(exc.status, {"error": str(exc)})
        except TimeoutError:
            self.reply(408, {"error": "The upload timed out."})
        except Exception as exc:
            # Provider exceptions may include private speech. Log only their type.
            print(f"Dictation failed ({type(exc).__name__}).", file=sys.stderr)
            self.reply(503, {"error": "Bloviate could not transcribe this recording."})
        else:
            self.server.completed_dictations += 1
            self.reply(200, {"text": text})
        finally:
            self.server.transcribing.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    auth = parser.add_mutually_exclusive_group()
    auth.add_argument("--tailscale-login", help="Exact Tailscale Serve user identity permitted to dictate.")
    auth.add_argument("--token-file", type=Path, help="File containing the private bearer token.")
    args = parser.parse_args()

    token = os.environ.get("BLOVIATE_DICTATION_TOKEN")
    if token is not None and (args.token_file is not None or args.tailscale_login is not None):
        parser.error("Choose one auth mode or unset BLOVIATE_DICTATION_TOKEN.")
    if args.tailscale_login is not None:
        header, value = "Tailscale-User-Login", args.tailscale_login
    else:
        if args.token_file is not None:
            token = args.token_file.read_text(encoding="utf-8").strip()
        if not token or any(ch.isspace() for ch in token):
            parser.error("Set --tailscale-login, --token-file, or BLOVIATE_DICTATION_TOKEN.")
        header, value = "Authorization", "Bearer " + token
    if not value or not value.isascii() or not value.isprintable() or value != value.strip():
        parser.error("The selected identity is empty or contains unsupported characters.")
    if not 1 <= args.port <= 65535:
        parser.error("Use a port between 1 and 65535.")
    # Some existing Bloviate providers print the transcript when verbose.
    with DictationServer(args.port, header, value) as server, open(os.devnull, "w") as sink:
        with contextlib.redirect_stdout(sink):
            server.serve_forever()


if __name__ == "__main__":
    main()
