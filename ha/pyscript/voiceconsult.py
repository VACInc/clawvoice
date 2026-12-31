"""Authenticated, bounded replacement for the raw voice REST command.

Registered through the native HA API: a service-data `context` must never
replace the trusted ServiceCall.context, as it can in a pyscript decorator.
"""
from custom_components.pyscript.function import Function

# Give your test turns a conversation ID with this prefix. Home Assistant
# makes its own IDs for people, so a real question never carries this prefix.
TEST_PREFIX = "voicetest-"
UNKNOWN = "Voice consult completion unknown. An administrator must check the previous request."

# A room speaker has no Home Assistant user, so its question passes only on the owner's voice.
# Scores come from custom_components/voiceturn. How the numbers were measured:
# "Speaker gate" in the tars repo, projects/realtime-voice/docs/ha-voice-current.md.
VOICE = "owner"
PERSON = "person.owner"
MIN_SCORE = 0.60    # whole turn
MIN_WINDOW = 0.50   # every 1.2 s of speech, so a second voice in the turn fails
MIN_PIECE = 0.30    # every separate stretch of speech, for a guest who adds two words
MIN_SPEECH_MS, MAX_SPEECH_MS = 1200, 60000
MAX_AGE = 15        # seconds since the words were heard
MIN_MARGIN = 0.10
MAX_WAIT = 0.25      # seconds for a voice result that is still on its way
WRONG_VOICE = ("other voice", "low score", "mixed voices", "ambiguous voice")
STRIKES, STRIKE_SECONDS = 3, 600
GATE_LOG = "/share/voice/speakergate.jsonl"


@pyscript_compile
def gate_mode(value):
    """off, watch or on. YAML reads a bare on as true; anything unexpected is off."""
    if value is True:
        return "on"
    return value if value in ("on", "watch") else "off"


@pyscript_compile
def person_router(scores, ha_user, states, mode):
    """Choose a candidate from trusted context. Admission still needs the checks below."""
    if ha_user is not None:
        for profile, entity in (("owner", PERSON), ("member", "person.member")):
            person = states.get(entity)
            if person is not None and ha_user and person.attributes.get("user_id") == ha_user:
                return profile, "on" if profile == "owner" else "watch"
        return "unknown", "off"
    candidate = scores.get("user") if isinstance(scores, dict) else None
    if candidate == VOICE:
        return "owner", mode
    if candidate == "member":
        return "member", "watch"
    return "unknown", "off"


@pyscript_compile
def refusal(turn, voice, now, said, home, satellites, *, expected=VOICE):
    """Check one speaker. Personal TARS consultations always use the owner default."""
    def within(key, low, high):
        # A missing value, text, true, NaN or an impossible number is not a measurement.
        value = voice.get(key)
        return type(value) in (int, float) and low <= value <= high

    if turn is None or turn.heard is None:
        return "no spoken turn"
    if not 0 <= now - turn.heard_at < MAX_AGE:
        return "too old"
    if not isinstance(said, str) or said.split() != turn.heard.split():
        return "not the words heard"
    if not isinstance(voice, dict):
        return "no voice result"
    if voice.get("user") != expected:
        return "other voice"
    if not within("speech_ms", MIN_SPEECH_MS, MAX_SPEECH_MS):
        return "too little speech"
    if not within("score", MIN_SCORE, 1):
        return "low score"
    # A single enrolled speaker has no runner-up. With a second match the
    # tee also sends the gap, even when the highest score alone looks good.
    runners = voice.get("top2")
    if runners is not None and not isinstance(runners, list):
        return "ambiguous voice"
    if (voice.get("margin") is not None or (runners and len(runners) >= 2)) and not within("margin", MIN_MARGIN, 2):
        return "ambiguous voice"
    if not within("lowest_window", MIN_WINDOW, 1) or not within("lowest_piece", MIN_PIECE, 1):
        return "mixed voices"
    # Someone quiet or far away can be written down without having been scored.
    if not within("unscored_ms", 0, 0):
        return "speech not checked"
    if not home:
        return "not home"
    if turn.satellite is None or turn.satellite not in satellites:
        return "speaker not listed"
    return None


@pyscript_compile
def conversation(log):
    """The user's latest words, and whether web results appeared in the conversation."""
    said, searched = None, False
    for item in log.content if log is not None else ():
        if item.role == "user":
            said = item.content
        elif item.role == "tool_result" and item.tool_name == "web_search":
            searched = True
    return said, searched


@pyscript_compile
def message(question, spoken=None):
    """What the voice agent reads: the question and how its chat post must look.

    spoken is set for a room speaker: where it stands and the voice score.
    """
    question = " ".join(question.split())
    quote = question if len(question) <= 200 else question[:199] + "\u2026"
    return (f"[VOICE-CONSULT-ASYNC] The user asked this by voice: {question}\n\n"
            "Your reply is posted in their chat, so it starts with this line, copied exactly:\n"
            f'Voice question: "{quote}"\n'
            'Then answer them directly as "you". This question is all there is: there are no records, '
            "files or tools to check, so answer now from what you know and name anything that is missing."
            + (f"\n\nAsked at the speaker {spoken['where']}. The voice matched the owner's with score "
               f"{spoken['score']:.2f}, which is not proof of identity."
               if spoken else ""))


@pyscript_compile
def install():
    hass = Function.hass
    # Stay inside compiled Python: Pyscript DEBUG logs interpreted call args.
    config = globals()["pyscript.app_config"]
    import asyncio
    import json
    import os
    import time
    import logging
    import uuid
    from aiohttp import ClientConnectorError
    from homeassistant.components.conversation.chat_log import current_chat_log
    from homeassistant.const import EVENT_SERVICE_REMOVED
    from homeassistant.core import SupportsResponse, callback
    from homeassistant.exceptions import HomeAssistantError, Unauthorized
    from homeassistant.helpers.aiohttp_client import async_get_clientsession
    from homeassistant.helpers.chat_session import current_session

    # Keep admission state across pyscript reloads. No persisted credentials.
    admission = hass.data.setdefault("voiceconsult_admission", {"until": 0.0, "busy": False})
    session = async_get_clientsession(hass, verify_ssl=True)
    mode = gate_mode(config.get("speaker_gate"))
    satellites = config.get("speaker_satellites") or []
    # The local reply voice has separate opt-ins for an account and each
    # tested microphone. Neither grants access to personal consultations.
    member = config.get("member_voice")
    member = member if isinstance(member, dict) else {}
    local_mics = member.get("satellites")
    local_mics = local_mics if isinstance(local_mics, list) else []
    strikes = hass.data.setdefault("voiceconsult_strikes", {})

    def write_log(entry):
        path = config.get("speaker_log") or GATE_LOG
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")

    def struck_out(satellite, reason, now):
        """Three wrong voices in ten minutes close that speaker for ten more."""
        record = strikes.setdefault(satellite, {"times": [], "until": 0.0})
        if now < record["until"]:
            return True
        if reason in WRONG_VOICE:
            record["times"] = [t for t in record["times"] if now - t < STRIKE_SECONDS] + [now]
            if len(record["times"]) >= STRIKES:
                record.update(times=[], until=now + STRIKE_SECONDS)
        return False

    async def identify(conversation_id, words, user_id, satellite):
        """Non-consuming preview. Only the consult service may admit a request."""
        if user_id is not None:
            user = await hass.auth.async_get_user(user_id) if user_id and not satellite else None
            if user and user.is_active:
                profile, status = person_router(None, user_id, hass.states, mode)
                if user.is_admin and (profile, status) == ("owner", "on"):
                    return {"X-Voice-Auth": "ha_user", "X-Voice-Person": "Owner"}
                if profile == "member" and member.get("companion") is True:
                    return {"X-Voice-Auth": "ha_user", "X-Voice-Person": "Member"}
            return {}
        turns = hass.data.get("voiceturn") or {}
        turn = turns.get(conversation_id)
        if (mode != "on" or not satellite or turn is None or turn.satellite != satellite
                or turn.used or turn.heard_at is None):
            return {}
        await asyncio.wait({turn.voice}, timeout=MAX_WAIT)
        if (turns.get(conversation_id) is not turn or turn.used
                or not turn.voice.done() or turn.voice.cancelled() or turn.voice.exception()):
            return {}
        scores = turn.voice.result()
        now = time.monotonic()
        expected, home, listed = VOICE, PERSON, satellites
        if isinstance(scores, dict) and scores.get("user") == "member":
            if scores.get("margin") is None:
                return {}
            expected, home, listed = "member", "person.member", local_mics
        if (now < strikes.get(satellite, {}).get("until", 0)
                or refusal(turn, scores, now, words, hass.states.is_state(home, "home"), listed,
                           expected=expected)):
            return {}
        headers = {
            "X-Voice-Auth": "biometric", "X-Voice-Person": expected,
            "X-Voice-Age-Secs": str(now - turn.heard_at),
            "X-Voice-Person-Home": "true", "X-Voice-Satellite-Listed": "true" if expected == VOICE else "false",
            "X-Voice-Score": str(scores["score"]),
            "X-Voice-Lowest-Window": str(scores["lowest_window"]),
            "X-Voice-Lowest-Piece": str(scores["lowest_piece"]),
            "X-Voice-Speech-Ms": str(int(scores["speech_ms"])), "X-Voice-Unscored-Ms": "0",
        }
        if scores.get("margin") is not None:
            headers["X-Voice-Margin"] = str(scores["margin"])
        return headers

    hass.data["voice_identify"] = identify

    async def speaker_gate(chat, said):
        """Decide one spoken turn. Returns (reason or None, details of the turn)."""
        turns = hass.data.get("voiceturn") or {}
        turn = turns.get(chat.conversation_id) if chat is not None else None
        voice = None
        if turn is not None and turn.used:
            reason = "already asked"
        else:
            if turn is not None:
                # Taken before any wait: one turn, one question.
                turn.used = True
                await asyncio.wait({turn.voice}, timeout=MAX_WAIT)
                if turn.voice.done() and not turn.voice.cancelled():
                    voice = turn.voice.result()
                if turns.get(chat.conversation_id) is not turn:
                    turn = None
            home = hass.states.is_state(PERSON, "home")
            reason = refusal(turn, voice, time.monotonic(), said, home, satellites)
        satellite = turn.satellite if turn is not None else None
        if mode == "on" and satellite and struck_out(satellite, reason, time.monotonic()):
            reason = "speaker blocked"
        scores = voice if isinstance(voice, dict) else {}
        profile, profile_mode = person_router(scores, None, hass.states, mode)
        await hass.async_add_executor_job(write_log, {
            "profile": profile, "profile_mode": profile_mode,
            "at": round(time.time(), 1), "mode": mode, "satellite": satellite,
            **{key: scores.get(key) for key in ("user", "score", "margin", "lowest_window", "lowest_piece", "speech_ms",
                                                  "unscored_ms")},
            "allowed": reason is None, "reason": reason,
            "test": chat is not None and chat.conversation_id.startswith(TEST_PREFIX)})
        if reason is not None:
            return reason, None
        state = hass.states.get(satellite)
        return None, {"where": " ".join((state.name if state else satellite).split()),
                      "score": voice["score"], "heard": " ".join(turn.heard.split())}

    async def checked(chat, said):
        """speaker_gate, with any failure of its own counted as a refusal."""
        try:
            return await speaker_gate(chat, said)
        except Exception:
            logging.getLogger(__name__).exception("Speaker check failed; refused")
            return "check failed", None

    def unknown_completion(call):
        # The voice script continues on service errors and loses their text.
        if getattr(call, "return_response", False):
            return {"status": 503, "content": {"ok": False, "reason": UNKNOWN}}
        raise HomeAssistantError(UNKNOWN) from None

    def checked_question(question):
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise HomeAssistantError("Voice question must contain 1 to 2000 characters")
        return question

    async def consult(call):
        user_id = call.context.user_id
        user = await hass.auth.async_get_user(user_id) if user_id else None
        chat = current_session.get()
        said, searched = conversation(current_chat_log.get())
        spoken = None
        if user_id is None and mode != "off":
            refused, spoken = await checked(chat, said)
            if refused or mode != "on":
                raise Unauthorized()
        elif (user is None or not user.is_active or not user.is_admin
              or person_router(None, user_id, hass.states, mode)[0] != "owner"):
            raise Unauthorized()
        if set(call.data) != {"question"}:
            raise HomeAssistantError("Voice consult accepts only question")
        question = checked_question(call.data["question"])
        # A web page must not be able to trigger or word a question to TARS,
        # either in the same turn or in a later turn of the same conversation.
        if searched or (chat is not None and chat.conversation_id in hass.data.get("voicesearch_used", ())):
            raise HomeAssistantError("Voice consult not available after a web search")
        # Nor may anything said earlier in the talk word it, by way of the assistant.
        # A speaker sends the words heard.
        if spoken:
            question = checked_question(spoken["heard"])
        # A test turn stops here, so it can neither post nor use up the slot
        # and cooldown that a real question needs during the same test run.
        if chat is not None and chat.conversation_id.startswith(TEST_PREFIX):
            held = {"conversation_id": chat.conversation_id, "question": question}
            if mode != "off" and spoken is None:
                refused, judged = await checked(chat, said)
                held["speaker_gate"] = refused or "allowed"
                if judged:
                    held["question"] = judged["heard"]
            hass.bus.async_fire("claw_voice_consult_held", held)
            return {"status": 200, "content": {"ok": True, "held": True}}
        now = time.monotonic()
        if admission["busy"]:
            task = admission.get("task")
            if task is None or task.done():
                return unknown_completion(call)
            raise HomeAssistantError("Voice consult already in progress")
        if now < admission["until"]:
            raise HomeAssistantError("Voice consult busy; retry after the cooldown")
        # No awaits between checking and reserving. One POST at a time and at
        # most one accepted attempt per minute across all callers, even on error.
        # Track the sender until the observer takes over. A held slot without
        # a live task is uncertain, including holds from before a reload.
        admission.update(busy=True, run_id=None, task=asyncio.current_task())
        admission["until"] = now + 60
        payload = {
            "message": message(question, spoken),
            "name": "HA-Voice-Consult", "agentId": config.get("agent_id", "voice"),
            "thinking": "low", "deliver": True,
            "channel": config.get("channel", "telegram"), "to": config["chat_id"],
            "timeoutSeconds": 45,
        }
        idem = str(uuid.uuid4())
        headers = {"Authorization": config["authorization"], "Idempotency-Key": idem}
        # Replaying the admitted request with the same key joins its completion;
        # it never creates a second turn. Hold the slot after the fast HA ACK.
        async def observe_completion(run_id):
            try:
                async with asyncio.timeout(90):
                    async with session.post(
                        config["url"], json={**payload, "waitForCompletion": True},
                        allow_redirects=False, headers=headers,
                    ) as response:
                        result = await response.json()
                        terminal = result.get("completion", {}).get("status")
                        if (response.status != 200 or result.get("ok") is not True
                                or result.get("runId") != run_id
                                or terminal not in {"ok", "error", "skipped"}):
                            raise HomeAssistantError("Voice completion receipt invalid")
                admission["busy"] = False
                admission["run_id"] = None
            except (Exception, asyncio.CancelledError) as exc:
                # Match the Gateway journal without logging arbitrary response text.
                try:
                    reference = str(uuid.UUID(run_id))
                except ValueError:
                    reference = "unavailable"
                logging.getLogger(__name__).error("Voice completion unknown. Admission held. runId=%s", reference)
                if isinstance(exc, asyncio.CancelledError):
                    raise

        dispatched = False
        accepted = False
        try:
            async with asyncio.timeout(15):
                dispatched = True
                async with session.post(
                    config["url"], json=payload, allow_redirects=False, headers=headers,
                ) as response:
                    if response.status != 200:
                        # A proxy 5xx can hide an accepted upstream run.
                        if response.status in {400, 401, 403, 404, 413, 429}:
                            dispatched = False
                            raise HomeAssistantError("Voice hook did not accept request")
                        return unknown_completion(call)
                    result = await response.json()
                    if result.get("ok") is not True or not isinstance(result.get("runId"), str):
                        return unknown_completion(call)
                    admission["run_id"] = result["runId"]
                    admission["task"] = hass.async_create_task(observe_completion(result["runId"]))
                    accepted = True
                    return {"status": 200, "content": result}
        except HomeAssistantError:
            raise
        except ClientConnectorError:
            # Refused, DNS or TLS setup: nothing was sent, so no run can exist.
            dispatched = False
            raise HomeAssistantError("Voice hook unreachable") from None
        except Exception:
            return unknown_completion(call)
        finally:
            if not accepted:
                admission["task"] = None
                admission["busy"] = dispatched
                if dispatched:
                    logging.getLogger(__name__).error("Voice completion unknown. Admission held. No acceptance receipt.")

    # Preserve the existing ask_tars target. The YAML raw service MUST be gone.
    @callback
    def register(_event=None):
        hass.services.async_register("rest_command", "claw_voice_consult", consult,
                                     supports_response=SupportsResponse.OPTIONAL)

    # rest_command.reload removes every rest_command service, this one included.
    @callback
    def removed(data):
        return data.get("domain") == "rest_command" and data.get("service") == "claw_voice_consult"

    unwatch()
    register()
    hass.data["voiceconsult_unwatch"] = hass.bus.async_listen(
        EVENT_SERVICE_REMOVED, register, event_filter=removed)


@pyscript_compile
def unwatch():
    stop_watching = Function.hass.data.pop("voiceconsult_unwatch", None)
    if stop_watching is not None:
        stop_watching()


@time_trigger("startup")
def start():
    install()


@pyscript_compile
def uninstall():
    Function.hass.data.pop("voice_identify", None)
    unwatch()
    Function.hass.services.async_remove("rest_command", "claw_voice_consult")


@time_trigger("shutdown")
def stop():
    uninstall()
