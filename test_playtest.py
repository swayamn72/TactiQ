import json
import unittest
from pathlib import Path
from unittest.mock import patch

from playtest import PlaytestSession, Response
from playtest_summary import read_exports


class PlaytestTests(unittest.TestCase):
    def test_summary_merges_repeat_exports_and_preserves_both_reasons(self):
        session = PlaytestSession(9000, 100, 0.25, 0.10)
        before = Response("Mid", "hold", "Stale.", "commit-b", "Clock is tight.")
        session.add(before)
        partial = session.export()
        session.add(Response("B Entry", "commit-b", "Close.", "commit-b", "Still close."))
        with patch.object(Path, "read_text", side_effect=[partial, session.export()]):
            sessions = read_exports([Path("partial.json"), Path("complete.json")])
        self.assertEqual(sessions, {session.session_id: session.responses})
        self.assertEqual(sessions[session.session_id]["Mid"], before)

    def test_summary_rejects_demo_responses(self):
        session = PlaytestSession(9000, 100, 0.25, 0.10, session_id="demo")
        with patch.object(Path, "read_text", return_value=session.export()):
            with self.assertRaisesRegex(ValueError, "worked-example"):
                read_exports([Path("demo.json")])

    def test_export_records_before_after_and_configuration(self):
        session = PlaytestSession(9000, 100, 0.25, 0.10)
        session.add(Response("Mid", "hold", "The sighting is stale.", "commit-b", "Clock mattered.", "Clock label."))
        session.add(Response("B Entry", "commit-b", "Already close.", "commit-b", "No benefit to moving."))
        payload = json.loads(session.export())
        self.assertEqual(payload["session_id"], session.session_id)
        self.assertEqual(payload["data_source"], "synthetic simulator")
        self.assertEqual(payload["rounds_per_call_and_assumption"], 100)
        self.assertEqual([item["changed_call"] for item in payload["responses"]], [True, False])
        self.assertEqual(payload["responses"][0]["reason_before"], "The sighting is stale.")

    def test_invalid_and_duplicate_responses_are_rejected(self):
        with self.assertRaises(ValueError):
            Response("Mid", "hold", " ", "commit-b", "Use the clock.")
        with self.assertRaises(ValueError):
            Response("Mid", "hold", "Stale sighting.", "", "Use the clock.")
        session = PlaytestSession(9000, 100, 0.25, 0.10)
        response = Response("Mid", "hold", "Stale sighting.", "commit-b", "Use the clock.")
        session.add(response)
        with self.assertRaises(ValueError):
            session.add(response)
        self.assertEqual(len(session.responses), 1)
