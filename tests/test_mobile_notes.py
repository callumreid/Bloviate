import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from history_store import HistoryStore
from mobile_notes import NoSpeechError, daily_note, drain, process
from training_capture import TrainingCapture


class MobileNotesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_delayed_capture_lands_on_original_pacific_day(self):
        tmp_path = self.root
        (tmp_path / "daily note template.md").write_text(
            "{{date:YYYY-MM-DD}}\n## #dailyMinutes\n\n## Notes & Thoughts\n\n-\n\n## Later\n\nKeep this.\n"
        )
        job = dict(recorded_at="2026-12-01T07:58:00+00:00", text="Pack my notebook.", id="message-a")
        path = daily_note(tmp_path, job)
        assert path.relative_to(tmp_path).as_posix() == "2026/November/November  30  2026.md"
        text = path.read_text()
        assert "2026-11-30" in text and "- 23:58 Pack my notebook." in text
        assert "## #dailyMinutes\n\n## Notes & Thoughts" in text
        assert text.endswith("## Later\n\nKeep this.\n")
        assert daily_note(tmp_path, job).read_text() == text


    def test_cloud_placeholder_requested_and_silent_audio_preserved(self):
        inbox = self.root / "inbox"
        inbox.mkdir()
        placeholder = inbox / ".cloud recording.m4a.icloud"
        placeholder.touch()
        silent = inbox / "silent.m4a"
        silent.write_bytes(b"silent clip")
        with mock.patch("mobile_notes.subprocess.run") as download, \
                mock.patch("mobile_notes.process", side_effect=NoSpeechError) as asr:
            drain(inbox, self.root, self.root / "state")
        self.assertEqual(download.call_args.args[0], ["/usr/bin/brctl", "download", placeholder])
        self.assertEqual(asr.call_args.args[0], silent)
        copies = list((inbox / "Needs attention").glob("*.m4a"))
        self.assertEqual(len(copies), 1)
        self.assertEqual(copies[0].read_bytes(), b"silent clip")

    def test_history_deduplicates_concurrent_delivery(self):
        tmp_path = self.root
        store = HistoryStore(tmp_path / "history.sqlite")
        with ThreadPoolExecutor(2) as pool:
            ids = list(pool.map(lambda _: store.add_transcript(text="hello", capture_key="capture"), range(2)))
        assert ids[0] == ids[1]
        assert len(store.recent()) == 1


    def test_delivery_retries_after_note_without_retranscribing(self):
        tmp_path = self.root
        env = mock.patch.dict(os.environ, BLOVIATE_HOME=str(tmp_path / "support"))
        env.start()
        self.addCleanup(env.stop)
        vault = tmp_path / "vault"
        vault.mkdir()
        (vault / "daily note template.md").write_text("## Notes & Thoughts\n")
        source = tmp_path / "recording.m4a"
        source.write_bytes(b"input")
        state = tmp_path / "receipts"
        state.mkdir()
        config = dict(audio={"sample_rate": 16000}, history={"enabled": True},
                      achievements={"enabled": False}, training_capture={"enabled": True})
        audio = np.full(16000, .1, dtype=np.float32)
        output = dict(text="Note", original_text="Note", provider="whisper", post_processing_mode="verbatim")
        with mock.patch("settings_service.load_yaml_config", return_value=(config, None)), \
                mock.patch("mobile_notes.decode", return_value=audio), \
                mock.patch("mobile_notes.transcribe", return_value=output) as asr:
            original = TrainingCapture.record
            def fail_once(capture, **kwargs):
                original(capture, **kwargs)
                raise RuntimeError("interrupted after indexing")
            with mock.patch.object(TrainingCapture, "record", fail_once):
                with self.assertRaises(RuntimeError):
                    process(source, vault, state)
            assert source.exists()
            process(source, vault, state)
            assert asr.call_count == 1
        assert not source.exists()
        assert sum(p.read_text().count("<!-- bloviate:") for p in vault.rglob("*.md")) == 1
        assert len(HistoryStore().recent()) == 1
        entries = TrainingCapture(config).captures_path.read_text().splitlines()
        assert len(entries) == 1 and json.loads(entries[0])["audio_device"] == "iPhone"
        assert not list(state.glob("*.json"))
