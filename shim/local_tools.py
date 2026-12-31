"""Fast local tools and live runtime context for tars-realtime-shim."""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import aiohttp


LOCAL_TOOL_HOME_ASSISTANT = "home_assistant"
DEFAULT_TZ_NAME = "America/New_York"
DEFAULT_HA_URL = "http://homeassistant.local:8123"
DEFAULT_HA_AGENT_ID = "conversation.home_assistant"
DEFAULT_HA_SECRET_HELPER = "/opt/clawvoice/scripts/read-ha-token.sh"

HOME_ASSISTANT_TOOL_DEF: dict[str, Any] = {
    "type": "function",
    "name": LOCAL_TOOL_HOME_ASSISTANT,
    "description": (
        "Control or inspect smart-home devices immediately via Home Assistant Assist "
        "(lights, switches, fans, thermostat, scenes, sensors, rooms). "
        "Do NOT use for unlocking doors, disarming alarms, opening garage doors, or destructive actions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": (
                    "Natural English Home Assistant command or state query, e.g. "
                    "'turn off the office lights', 'what lights are on', or 'set the thermostat to 69'."
                ),
            }
        },
        "required": ["command"],
    },
}

_BLOCKED_HA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unlock", re.compile(r"\bunlock(?:ing|ed)?\b", re.IGNORECASE)),
    ("disarm", re.compile(r"\bdisarm(?:ing|ed)?\b", re.IGNORECASE)),
    ("garage", re.compile(r"\bopen(?:ing)?\b.*\bgarage\b|\bgarage\b.*\bopen(?:ing)?\b", re.IGNORECASE)),
    ("alarm", re.compile(r"\b(?:disable|turn\s+off|deactivate)\b.*\balarm\b", re.IGNORECASE)),
    ("destructive", re.compile(r"\b(?:reboot|restart|wipe|delete|factory\s+reset)\b", re.IGNORECASE)),
)


def is_blocked_ha_command(command: str) -> str | None:
    """Return a refusal reason if a smart-home command is security-sensitive or destructive."""
    text = (command or "").strip()
    if not text:
        return "Empty Home Assistant command."
    for label, pattern in _BLOCKED_HA_PATTERNS:
        if pattern.search(text):
            return (
                f"Blocked voice-only Home Assistant action ({label}). "
                "Security-sensitive or destructive actions require OpenClaw consult with text approval."
            )
    return None


def format_local_clock(now: dt.datetime | None = None, tz_name: str = DEFAULT_TZ_NAME) -> str:
    tz = ZoneInfo(tz_name)
    current = now.astimezone(tz) if now is not None else dt.datetime.now(tz)
    hour = current.strftime("%I").lstrip("0") or "12"
    return (
        f"{current.strftime('%A, %B')} {current.day}, {current.year}, "
        f"{hour}:{current.strftime('%M %p %Z')} ({tz_name})"
    )


def build_runtime_system_addendum(
    *,
    now: dt.datetime | None = None,
    tz_name: str = DEFAULT_TZ_NAME,
    ha_enabled: bool = False,
    has_external_tools: bool = False,
) -> str:
    """Build compact runtime clock and anti-ghost tool rules for local DeepSeek."""
    lines = [
        "Runtime rules:",
        f"- Current local date and time: {format_local_clock(now, tz_name)}. Answer time/date questions directly using this clock.",
    ]
    if ha_enabled:
        lines.append(
            "- For smart-home lights, switches, fans, scenes, thermostat, or home sensor state, "
            "call the `home_assistant` tool directly instead of `openclaw_agent_consult`."
        )
    if has_external_tools:
        lines.append(
            "- CRITICAL TOOL RULE: Never say 'Let me check that for you' or promise to look something up "
            "without emitting an actual function tool call in the SAME response. "
            "When you need OpenClaw context, reminders, tasks, calendar, email, music/Spotify, web info, "
            "or deeper work, emit `openclaw_agent_consult` immediately."
        )
    return "\n".join(lines)


class HomeAssistantLocalClient:
    """Fast local Home Assistant Assist API client for direct voice commands."""

    def __init__(
        self,
        *,
        url: str | None = None,
        agent_id: str | None = None,
        helper_path: str | None = None,
        enabled: bool | None = None,
        timeout_sec: float = 4.0,
        auth_loader: Callable[[], str] | None = None,
    ) -> None:
        self.url = (url if url is not None else os.environ.get("RTSHIM_HA_URL", DEFAULT_HA_URL)).rstrip("/")
        self.agent_id = agent_id if agent_id is not None else os.environ.get("RTSHIM_HA_AGENT_ID", DEFAULT_HA_AGENT_ID)
        self.helper_path = helper_path if helper_path is not None else os.environ.get("RTSHIM_HA_SECRET_HELPER", DEFAULT_HA_SECRET_HELPER)
        if enabled is None:
            raw_flag = os.environ.get("RTSHIM_HA_ENABLED", "1").strip().lower()
            self.enabled = raw_flag not in {"0", "false", "no", "off"}
        else:
            self.enabled = enabled
        self.timeout_sec = timeout_sec
        self._auth_loader = auth_loader
        self._cached_auth: str | None = None

    def is_available(self) -> bool:
        if not self.enabled or not self.url:
            return False
        if self._cached_auth or self._auth_loader is not None:
            return True
        if os.environ.get("HA_TOKEN"):
            return True
        return Path(self.helper_path).is_file()

    def _load_auth_sync(self) -> str:
        if self._cached_auth:
            return self._cached_auth
        if self._auth_loader is not None:
            val = self._auth_loader().strip()
            self._cached_auth = val
            return val
        env_val = os.environ.get("HA_TOKEN", "").strip()
        if env_val:
            self._cached_auth = env_val
            return env_val
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k.lower() not in {"http_proxy", "https_proxy", "all_proxy"}
        }
        out = subprocess.check_output([self.helper_path], env=clean_env, timeout=10)
        val = out.decode("utf-8").strip()
        if not val:
            raise RuntimeError("Home Assistant credential helper returned empty value")
        self._cached_auth = val
        return val

    async def execute(self, http: aiohttp.ClientSession, command: str) -> dict[str, Any]:
        blocked = is_blocked_ha_command(command)
        if blocked:
            return {"ok": False, "blocked": True, "error": blocked}
        if not self.is_available():
            return {"ok": False, "error": "Local Home Assistant tool is not configured."}
        try:
            bearer = await asyncio.to_thread(self._load_auth_sync)
            timeout = aiohttp.ClientTimeout(total=self.timeout_sec)
            body = {
                "text": command.strip(),
                "language": "en",
                "agent_id": self.agent_id,
            }
            async with http.post(
                f"{self.url}/api/conversation/process",
                json=body,
                headers={"Authorization": f"Bearer {bearer}", "Content-Type": "application/json"},
                timeout=timeout,
                proxy=None,
            ) as resp:
                raw = await resp.text()
                if resp.status >= 400:
                    return {"ok": False, "error": f"Home Assistant HTTP {resp.status}"}
                data = json.loads(raw)
        except Exception as exc:
            return {"ok": False, "error": f"Home Assistant request failed: {exc}"}

        response = data.get("response") if isinstance(data, dict) else {}
        speech = (
            ((response.get("speech") or {}).get("plain") or {}).get("speech")
            if isinstance(response, dict)
            else ""
        )
        rtype = response.get("response_type") if isinstance(response, dict) else ""
        return {
            "ok": rtype != "error",
            "response_type": str(rtype or ""),
            "speech": str(speech or "").strip() or "Done.",
        }
