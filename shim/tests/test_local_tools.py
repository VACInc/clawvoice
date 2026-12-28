"""Hermetic tests for tars-realtime-shim local clock, HA Assist tool, and tool_call_id dedup."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import sys
import unittest
from pathlib import Path

os.environ["RTSHIM_VAD"] = "energy"

SHIM_DIR = Path(__file__).resolve().parents[1]
if str(SHIM_DIR) not in sys.path:
    sys.path.insert(0, str(SHIM_DIR))

from local_tools import (  # noqa: E402
    LOCAL_TOOL_HOME_ASSISTANT,
    HomeAssistantLocalClient,
    build_runtime_system_addendum,
    is_blocked_ha_command,
)
import server  # noqa: E402


class FakeWebSocket:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict] = []

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)


class FakeRequest:
    query: dict[str, str] = {"model": "tars-local"}


class TestLocalTools(unittest.TestCase):
    def test_runtime_addendum_has_clock_and_tool_rules(self) -> None:
        fixed = dt.datetime(2026, 12, 11, 14, 30, tzinfo=dt.timezone.utc)
        text = build_runtime_system_addendum(
            now=fixed,
            ha_enabled=True,
            has_external_tools=True,
        )
        self.assertIn("December 11, 2026", text)
        self.assertIn("9:30 AM EST", text)
        self.assertIn("home_assistant", text)
        self.assertIn("openclaw_agent_consult", text)
        self.assertIn("Let me check that for you", text)

    def test_blocked_ha_commands(self) -> None:
        self.assertIsNone(is_blocked_ha_command("turn off the office lights"))
        self.assertIsNone(is_blocked_ha_command("what lights are on"))
        self.assertIsNone(is_blocked_ha_command("set thermostat to 69"))
        self.assertIsNotNone(is_blocked_ha_command("unlock the front door"))
        self.assertIsNotNone(is_blocked_ha_command("disarm the alarm"))
        self.assertIsNotNone(is_blocked_ha_command("open the garage door"))
        self.assertIsNotNone(is_blocked_ha_command("reboot home assistant"))

    def test_function_call_output_updates_same_call_id_in_place(self) -> None:
        async def run() -> None:
            ws = FakeWebSocket()
            session = server.RealtimeSession(FakeRequest(), ws)
            try:
                await session.handle(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": "call_123",
                            "output": json.dumps({"status": "working"}),
                        },
                    }
                )
                await session.handle(
                    {
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": "call_123",
                            "output": json.dumps({"result": "It is 72 degrees."}),
                        },
                    }
                )
                tool_msgs = [m for m in session.messages if m.get("role") == "tool"]
                self.assertEqual(len(tool_msgs), 1)
                self.assertEqual(tool_msgs[0]["tool_call_id"], "call_123")
                self.assertIn("72 degrees", tool_msgs[0]["content"])
            finally:
                await session.close()

        asyncio.run(run())

    def test_local_ha_tool_runs_internally_without_leaking_to_client(self) -> None:
        async def run() -> None:
            ws = FakeWebSocket()
            session = server.RealtimeSession(FakeRequest(), ws)
            session.ha_client = HomeAssistantLocalClient(enabled=True, auth_loader=lambda: "dummy")
            ha_calls: list[str] = []

            async def fake_ha_exec(_http, command: str) -> dict:
                ha_calls.append(command)
                return {"ok": True, "response_type": "action_done", "speech": "Turned off the lights"}

            session.ha_client.execute = fake_ha_exec  # type: ignore[method-assign]
            session.tools = [
                {
                    "type": "function",
                    "name": "openclaw_agent_consult",
                    "description": "Consult OpenClaw",
                    "parameters": {"type": "object", "properties": {"question": {"type": "string"}}},
                }
            ]

            round_idx = {"n": 0}

            async def fake_stream_chat(messages, tools=None):
                round_idx["n"] += 1
                tool_names = [t.get("name") for t in (tools or []) if isinstance(t, dict)]
                self.assertIn(LOCAL_TOOL_HOME_ASSISTANT, tool_names)
                if round_idx["n"] == 1:
                    yield {
                        "type": "tool_calls",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_ha_1",
                                "function": {
                                    "name": LOCAL_TOOL_HOME_ASSISTANT,
                                    "arguments": '{"command": "turn off office lights"}',
                                },
                            }
                        ],
                    }
                else:
                    yield {"type": "content", "text": "Office lights are off."}

            async def fake_tts(sentence: str):
                yield b"\x00\x00" * 48

            session.pipeline.stream_chat = fake_stream_chat  # type: ignore[method-assign]
            session.pipeline.stream_tts_pcm = fake_tts  # type: ignore[method-assign]

            try:
                session.messages.append({"role": "user", "content": "Turn off the office lights"})
                await session.run_response("resp_test_ha")
                self.assertEqual(ha_calls, ["turn off office lights"])
                sent_types = [e.get("type") for e in ws.sent]
                self.assertNotIn("response.function_call_arguments.done", sent_types)
                transcript_done = [e for e in ws.sent if e.get("type") == "response.audio_transcript.done"]
                self.assertEqual(len(transcript_done), 1)
                self.assertEqual(transcript_done[0]["transcript"], "Office lights are off.")
            finally:
                await session.close()

        asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
