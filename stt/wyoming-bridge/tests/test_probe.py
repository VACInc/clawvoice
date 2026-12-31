"""Run the probe entry point with only in-memory HA events and synthetic audio."""
import asyncio
import contextlib
import io
import runpy
import sys
import unittest
from pathlib import Path
from unittest import mock

import aiohttp

PROBE = Path(__file__).parents[1] / "ha_stt_probe.py"


class Probe(unittest.TestCase):
    def probe(self, events, files=("one",), auth="auth_ok"):
        ws = mock.AsyncMock()
        ws.receive_json.side_effect = [
            {"type": "auth_required"}, {"type": auth},
            {"id": 1, "result": {"pipelines": [{"id": 10, "name": "MAIN-LOCAL", "stt_engine": "test"}]}},
            *events,
        ]
        session = mock.MagicMock()
        session.ws_connect.return_value.__aenter__.return_value = ws
        with mock.patch.object(aiohttp, "ClientSession") as client, mock.patch("subprocess.run") as run, \
                mock.patch.object(sys, "argv", [str(PROBE), *files]), contextlib.redirect_stdout(io.StringIO()):
            client.return_value.__aenter__.return_value = session
            run.side_effect = [mock.Mock(stdout=""), *(mock.Mock(stdout=b"") for _ in files)]
            try:
                runpy.run_path(str(PROBE), run_name="__main__")
            except SystemExit as exc:
                return exc.code
            return 0

    @staticmethod
    def success(mid):
        return [{"id": mid, "event": {"type": "stt-end", "data": {"stt_output": {"text": "hello"}}}},
                {"id": mid, "event": {"type": "run-end"}}]

    def test_exit_status(self):
        self.assertEqual(self.probe(self.success(2)), 0)
        for failure in [{"type": "result", "success": False}, {"event": {"type": "error"}},
                        {"event": {"type": "run-end"}}]:
            with self.subTest(failure=failure):
                self.assertEqual(self.probe([{"id": 2, **failure}, *self.success(3)], ("a", "b")), 1)

    def test_probe_streams_paced_audio_and_terminator(self):
        probe = runpy.run_path(str(PROBE))["probe"]
        ws = mock.AsyncMock()
        start = {"type": "run-start", "data": {"runner_data": {"stt_binary_handler_id": 7}}}
        ws.receive_json.side_effect = [{"id": 2, "event": start}, *self.success(2)]
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=b"")), \
                mock.patch.object(asyncio, "sleep") as pace:
            self.assertIs(asyncio.run(probe(ws, 2, {"id": 10}, "clip")), True)
        self.assertEqual(ws.send_bytes.await_args_list,
                         [mock.call(b"\x07" + bytes(3200))] * 5 + [mock.call(b"\x07")])
        self.assertEqual(pace.await_args_list, [mock.call(0.005)] * 5)

    def test_rejected_run_returns_false(self):
        probe = runpy.run_path(str(PROBE))["probe"]
        ws = mock.AsyncMock()
        ws.receive_json.return_value = {"id": 2, "type": "result", "success": False}
        with mock.patch("subprocess.run", return_value=mock.Mock(stdout=b"")):
            self.assertIs(asyncio.run(probe(ws, 2, {"id": 10}, "clip")), False)

    def test_unrelated_messages_cannot_extend_deadline(self):
        receive = runpy.run_path(str(PROBE))["receive"]

        async def exercise():
            ws = mock.AsyncMock()
            ws.receive_json.return_value = {"id": 0}
            with self.assertRaises(asyncio.TimeoutError):
                await receive(ws, asyncio.get_running_loop().time() + 0.05, 1)
            self.assertGreater(ws.receive_json.await_count, 0)

        async def bounded():
            await asyncio.wait_for(exercise(), 1)

        asyncio.run(bounded())

    def test_auth_and_timeout(self):
        self.assertEqual(self.probe([], auth="auth_invalid"), 1)
        self.assertEqual(self.probe([TimeoutError()]), 1)


if __name__ == "__main__":
    unittest.main()
