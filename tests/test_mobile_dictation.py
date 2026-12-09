import http.client
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mobile_dictation as api


def multipart(audio=b"\x00\xff\r\nrecording\r\n", filename="clip.m4a"):
    return (f'--boundary\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n').encode() + audio + b"\r\n--boundary--\r\n"


class MobileDictationTests(unittest.TestCase):
    login = "test@example.org"

    def setUp(self):
        self.server = api.DictationServer(0, "Tailscale-User-Login", self.login)
        worker = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, route, *, headers=None, body=None):
        with self.subTest(route=route):
            conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
            try:
                conn.request(method, route, headers=headers or {}, body=body)
                reply = conn.getresponse()
                self.assertEqual(reply.getheader("Cache-Control"), "no-store")
                self.assertEqual(reply.getheader("Content-Type"), "application/json")
                response_body = reply.read()
                if route == "/health" and reply.status == 200:
                    self.assertTrue(response_body.startswith(b'{"status":"ok"'))
                    self.assertTrue(response_body.endswith(b'\n'))
                return reply.status, json.loads(response_body)
            finally:
                conn.close()

    def post(self, body=None, **headers):
        return self.request("POST", "/v1/audio/transcriptions", body=body, headers={
            "Content-Type": "multipart/form-data; boundary=boundary",
            "Tailscale-User-Login": self.login, **headers,
        })

    def test_direct_iphone_upload_without_model_inserts_only_processed_text(self):
        audio = b"\x00\xffabc\r\n\x80\xff\r\n"
        with mock.patch.object(api, "dictate", return_value="A short reply.") as transcribe:
            self.assertEqual(self.post(multipart(audio, "../../clip.m4a")), (200, {"text": "A short reply."}))
        transcribe.assert_called_once_with(audio, ".m4a")
        _, status = self.request("GET", "/health", headers={"Tailscale-User-Login": self.login})
        self.assertEqual(status["completed_dictations"], 1)

    def test_discovery_and_malformed_upload(self):
        fields = {"Tailscale-User-Login": self.login}
        self.assertEqual(self.request("GET", "/health", headers=fields), (200, {
            "status": "ok", "version": "dev", "image_ref": "bloviate", "completed_dictations": 0,
        }))
        status, models = self.request("GET", "/v1/models", headers=fields)
        self.assertEqual(status, 200)
        self.assertEqual(models["data"][0]["id"], "bloviate")
        self.assertEqual(models["data"][0]["owned_by"], models["providers"][0]["id"])
        self.assertTrue(models["providers"][0]["models"][0]["available"])
        self.assertFalse(any(models["capabilities"].values()))
        with mock.patch.object(api, "dictate") as transcribe:
            self.assertEqual(self.post(b"malformed")[0], 400)
            self.assertEqual(self.post(multipart(b""))[0], 400)
            self.assertEqual(self.post(multipart(), **{"Content-Length": str(api.MAX_BODY_BYTES + 1)})[0], 413)
            self.assertEqual(self.post(b"raw", **{"Content-Type": "text/plain"})[0], 415)
        transcribe.assert_not_called()

    def test_unauthorized_requests_never_reach_transcriber(self):
        with mock.patch.object(api, "dictate") as transcribe:
            for headers in ({}, {"Tailscale-User-Login": "another@example.org"},
                            {"X-Forwarded-User": self.login}, {"Authorization": "Bearer " + self.login}):
                self.assertEqual(self.request("POST", "/v1/audio/transcriptions", headers=headers)[0], 401)
            self.assertEqual(self.request("GET", "/v1/models")[0], 401)
            conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
            try:
                conn.putrequest("POST", "/v1/audio/transcriptions")
                conn.putheader("Tailscale-User-Login", "another@example.org")
                conn.putheader("Tailscale-User-Login", self.login)
                conn.endheaders()
                self.assertEqual(conn.getresponse().status, 401)
            finally:
                conn.close()
        transcribe.assert_not_called()

    def test_concurrent_upload_is_rejected_and_failure_does_not_wedge_receiver(self):
        with self.server.transcribing:
            self.assertEqual(self.post(multipart())[0], 429)
        with mock.patch.object(api, "dictate", side_effect=RuntimeError("private speech")):
            status, body = self.post(multipart())
        self.assertEqual(status, 503)
        self.assertNotIn("private speech", str(body))
        with mock.patch.object(api, "dictate", return_value="Recovered"):
            self.assertEqual(self.post(multipart()), (200, {"text": "Recovered"}))

    @unittest.skipUnless(Path("/usr/bin/afconvert").exists(), "Core Audio decoder requires macOS")
    def test_audio_decoding_and_no_speech_response_do_not_write_a_note(self):
        import wave
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "test.wav"
            m4a = Path(tmp) / "test.m4a"
            with wave.open(str(wav), "wb") as out:
                out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                samples = np.arange(16000) / 16000
                out.writeframes((np.sin(samples * 440 * 2 * np.pi) * 8192).astype("<i2").tobytes())
            subprocess.run(["/usr/bin/afconvert", "-f", "m4af", "-d", "aac", wav, m4a],
                           check=True, capture_output=True)
            config = {"audio": {"sample_rate": 16000}}
            with mock.patch("settings_service.load_yaml_config", return_value=(config, None)), \
                    mock.patch("mobile_notes.track") as track, mock.patch("mobile_notes.daily_note") as note, \
                    mock.patch.object(api, "transcribe", return_value={"text": "Hi"}) as asr:
                self.assertEqual(self.post(multipart(m4a.read_bytes())), (200, {"text": "Hi"}))
                audio, loaded_config = asr.call_args.args
                self.assertEqual(loaded_config, config)
                self.assertEqual(asr.call_args.kwargs["target_app"], "iPhone keyboard")
                self.assertGreater(np.max(np.abs(audio)), .1)
                asr.side_effect = api.NoSpeechError()
                self.assertEqual(self.post(multipart(wav.read_bytes(), "silent.wav"))[0], 422)
                self.assertEqual(self.post(multipart(b"invalid media", "bad.m4a"))[0], 422)
                with mock.patch.object(api, "MAX_SECONDS", 0):
                    self.assertEqual(self.post(multipart(wav.read_bytes(), "long.wav"))[0], 413)
                track.assert_not_called()
                note.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and Path("/usr/bin/afconvert").exists(),
                         "requires FFmpeg and Core Audio")
    def test_direct_upload_decodes_opus_containers_without_a_filename_hint(self):
        config = {"audio": {"sample_rate": 16000}}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("settings_service.load_yaml_config", return_value=(config, None)), \
                mock.patch.object(api, "transcribe", return_value={"text": "Hi"}) as asr:
            for ext in ("ogg", "webm"):
                with self.subTest(container=ext):
                    source = Path(tmp) / ("tone." + ext)
                    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                                    "sine=frequency=440:duration=0.5", "-c:a", "libopus", source],
                                   check=True, capture_output=True)
                    self.assertEqual(self.post(multipart(source.read_bytes(), "blob")), (200, {"text": "Hi"}))
                    self.assertAlmostEqual(len(asr.call_args.args[0]) / 16000, 0.5, places=1)
