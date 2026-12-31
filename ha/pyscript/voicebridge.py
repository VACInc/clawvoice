"""Alternate Assist conversation agent. The original agent and local intents stay available."""
from custom_components.pyscript.function import Function

AGENT = "conversation.voice_engine"
URL = "http://voice-engine.local:8792/v1/chat/completions"
WATCHER = "tts.openai_tts_small"
PLAIN = "tts.openai_tts_main"
PROMPT = (
    "Answer in one or two short spoken sentences. Use words for numbers. "
    "Use the home tool for devices or their state even if asked to ask TARS. "
    "Only report a device action or state when the home tool confirms it. "
    "Never invent results or claim to have sent a question without confirmation. "
    "For a vague reference like 'that' with no context, ask one short clarifying question "
    "instead of contacting an assistant. Otherwise end with a statement."
)


@pyscript_compile
def turn_stream(hass, user, cid):
    """Find this run before speech starts. Never match by words or last device."""
    from homeassistant.components import tts
    from homeassistant.components.assist_pipeline.runtime import KEY_ASSIST_PIPELINE
    from homeassistant.exceptions import HomeAssistantError
    streams = []
    for runs in hass.data[KEY_ASSIST_PIPELINE].pipeline_debug.values():
        for run in runs.values():
            events = run.events
            if not events or events[0].type != "run-start" or events[-1].type != "intent-start":
                continue
            start, current = events[0].data, events[-1].data
            if (start.get("conversation_id") != cid or current.get("conversation_id") != cid
                    or current.get("engine") != AGENT or current.get("device_id") != user.device_id
                    or current.get("satellite_id") != user.satellite_id):
                continue
            output = start.get("tts_output")
            if output:
                streams.append(tts.async_get_stream(hass, output["token"]))
    if not streams:
        return None  # Intent-only requests have no audio stream.
    if len(streams) != 1 or not streams[0] or streams[0].engine not in (PLAIN, WATCHER):
        raise HomeAssistantError("Cannot identify this turn's speech stream")
    return streams[0]


@pyscript_compile
def acknowledge(hass, user, response, stream):
    """Keep HA's confirmation sound for a completed local action in this room."""
    from homeassistant.components.assist_pipeline.const import ACKNOWLEDGE_PATH
    from homeassistant.helpers import device_registry, entity_registry, intent

    if (stream is None or getattr(response, "response_type", None) is not intent.IntentResponseType.ACTION_DONE
            or not response.matched_states):
        return False

    entities = entity_registry.async_get(hass)

    def area(entity_id):
        entry = entities.async_get(entity_id)
        return entity_registry.async_get_effective_area_id(hass, entry) if entry else None

    room = None
    if user.satellite_id:
        room = area(user.satellite_id)
    elif user.device_id:
        device = device_registry.async_get(hass).async_get(user.device_id)
        if device:
            room = device_registry.async_get_effective_area_id(hass, device)
    if not room or not all(area(state.entity_id) == room for state in response.matched_states):
        return False

    # A custom agent still needs text to reach HA's TTS stage. The stream
    # plays the installed confirmation clip instead of reading the text.
    if not (response.speech.get("plain") or {}).get("speech", "").strip():
        response.async_set_speech("Done.")
    stream.async_override_result(ACKNOWLEDGE_PATH)
    return True


@pyscript_compile
async def apply_call(hass, user, cid, call, person, searched):
    """Use the three existing services under the original caller's context."""
    import json
    from homeassistant.exceptions import HomeAssistantError
    fn = call["function"]
    name = fn["name"]
    routes = {"home_assistant": ("voicehome", "command", "command"),
              "web_search": ("voicesearch", "search", "query"),
              "ask_tars": ("rest_command", "claw_voice_consult", "question")}
    if (name not in routes or (name == "ask_tars" and person != "owner")
            or (name != "web_search" and (searched or cid in hass.data.get("voicesearch_used", ())))):
        raise HomeAssistantError("That tool is unavailable in this conversation")
    domain, service_name, key = routes[name]
    args = json.loads(fn["arguments"])
    if not isinstance(args, dict) or set(args) != {key} or not isinstance(args[key], str):
        raise HomeAssistantError("Invalid voice tool arguments")
    try:
        result = await hass.services.async_call(domain, service_name, args, blocking=True,
                                                return_response=True, context=user.context)
    except HomeAssistantError:
        return {"ok":False, "answer":"Request not confirmed. Do not retry."}
    if name == "ask_tars":
        # No run IDs or other private receipt data go back to the model.
        return {"sent":bool((result or {}).get("content", {}).get("ok"))}
    return result


@pyscript_compile
async def converse(hass, user, chat_log):
    import asyncio
    import json
    from aiohttp import BasicAuth, ClientError
    from homeassistant.helpers.aiohttp_client import async_get_clientsession
    from homeassistant.exceptions import HomeAssistantError

    from homeassistant.components import conversation
    from homeassistant.helpers import intent

    cid = chat_log.conversation_id
    stream = turn_stream(hass, user, cid)
    watcher = (stream is not None and stream.engine == WATCHER) or (
        user.satellite_id == "assist_satellite.small")
    identity = {}
    if not watcher and (identify := hass.data.get("voice_identify")):
        identity = await identify(cid, user.text, user.context.user_id, user.satellite_id)
    surface = "watcher" if watcher else "room" if user.satellite_id else "ha"
    headers = {"X-Voice-Conversation-ID":cid, "X-Voice-Device":user.satellite_id or user.device_id or "companion",
               "X-Voice-Surface":surface, **identity}
    searched = cid in hass.data.get("voicesearch_used", ())
    session = async_get_clientsession(hass)
    messages = [{"role":"system", "content":PROMPT}, {"role":"user", "content":user.text}]
    route = None
    query_id = None

    async def request(body):
        nonlocal route, query_id
        if searched:
            headers["X-Voice-Searched"] = "1"
        async with session.post(URL, headers=headers, auth=BasicAuth("local", "none"),
                                allow_redirects=False,
                                json=body) as response:
            response.raise_for_status()
            payload = await response.json()
            query_id = response.headers.get("X-Voice-Query-Id")
            person = response.headers["X-Voice-Person"]
            voice = response.headers["X-Voice-TTS-Voice"]
            profile = response.headers.get("X-Voice-TTS-Profile")
        if ((person,voice) not in (("owner","tars"), ("unknown","house"), ("member","eve"))
                or (person != "unknown" and not identity)
                or (person == "owner" and identity.get("X-Voice-Person") not in ("Owner","owner"))
                or (person == "member" and identity.get("X-Voice-Person") not in ("Member","member"))
                or profile != ("small_speaker" if watcher else None)
                or route not in (None,(person,voice))):
            raise HomeAssistantError("Unexpected voice route")
        route = person, voice
        return payload

    async def remember_query(local):
        # Only the current spoken state answer belongs to this recognized
        # speaker. HA's chat log can span different people on the same device.
        if (not query_id or route[0] == "unknown"
                or getattr(local, "response_type", None) is not intent.IntentResponseType.QUERY_ANSWER
                or cid in hass.data.get("voicesearch_used", ())):
            return
        answer = (local.speech.get("plain") or {}).get("speech", "")
        if not answer.strip():
            return
        data = {"id":query_id, "question":user.text, "answer":answer}
        try:
            async with asyncio.timeout(.04):
                async with session.post(URL, headers=headers, auth=BasicAuth("local", "none"),
                                        allow_redirects=False, json={"voice_native_answer":data}) as response:
                    return response.status == 204
        except (TimeoutError, ClientError):
            # Losing follow-up context must not replay or delay the local intent.
            return False

    def finish(response, native=False, remembered=False):
        # Bind only this run, before HA hands any text to the speech stream.
        voice = route[1]
        if stream is not None:
            stream.options = {**stream.options, "voice":voice}
        chime = native and acknowledge(hass, user, response, stream)
        if cid.startswith("voicetest-"):
            receipt = {"conversation_id":cid, "voice":voice, "stream":stream is not None,
                       "profile":"small_speaker" if watcher else None}
            if native:
                receipt["native"] = True
                receipt["remembered"] = bool(remembered)
                receipt["acknowledge"] = chime
            hass.bus.async_fire("voice_engine_test", receipt)
        return response

    try:
        async with asyncio.timeout(30):
            # The trial defers HA's standard intents until the speaker and
            # both search ledgers have been checked. No text goes to the model
            # for a native hit. Preserve the device and satellite for timers.
            policy = await request({"voice_route_only":True})
            if type(policy.get("local_intents")) is not bool:
                raise HomeAssistantError("Missing local intent policy")
            if policy["local_intents"] and not searched:
                await conversation.async_prepare_intents(hass, user.language)
                if cid not in hass.data.get("voicesearch_used", ()):
                    local = await conversation.async_handle_intents(hass, user, chat_log)
                    if local is not None:
                        return finish(local, native=True, remembered=await remember_query(local))

            for attempt in range(5):
                payload = await request({"model":"local", "messages":messages})
                person = route[0]
                message = payload["choices"][0]["message"]
                calls = message.get("tool_calls")
                if not calls:
                    reply = message["content"].strip()
                    if not reply:
                        break
                    response = intent.IntentResponse(language=user.language)
                    response.async_set_speech(reply)
                    return finish(response)
                if len(calls) != 1 or attempt == 4:
                    break
                call = calls[0]
                call_id = call["id"]
                if not isinstance(call_id, str) or not call_id:
                    break
                result = await apply_call(hass, user, cid, call, person, searched)
                searched = searched or call["function"]["name"] == "web_search"
                messages = [{"role":"system","content":PROMPT},
                            {"role":"tool","tool_call_id":call_id,"content":json.dumps(result)}]
    except (TimeoutError, ClientError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise HomeAssistantError("Voice engine unavailable") from None
    raise HomeAssistantError("Voice engine returned no usable answer")


@pyscript_compile
async def install():
    from homeassistant.components import conversation
    from homeassistant.components.conversation.const import DATA_COMPONENT

    class VoiceEngine(conversation.ConversationEntity):
        _attr_name = "Voice engine"
        supported_languages = ["en"]

        async def _async_handle_message(self, user_input, chat_log):
            cid = chat_log.conversation_id
            response = await converse(self.hass, user_input, chat_log)
            reply = (response.speech.get("plain") or {}).get("speech", "")
            chat_log.async_add_assistant_content_without_tools(
                conversation.AssistantContent(agent_id=self.entity_id, content=reply))
            return conversation.ConversationResult(response=response, conversation_id=cid)

    hass = Function.hass
    if AGENT not in hass.data:
        agent = VoiceEngine()
        agent.entity_id = AGENT
        await hass.data[DATA_COMPONENT].async_add_entities([agent])
        hass.data[AGENT] = agent


@pyscript_compile
async def uninstall():
    agent = Function.hass.data.pop(AGENT, None)
    if agent is not None:
        await agent.async_remove()


@time_trigger("startup")
def start():
    install()


@time_trigger("shutdown")
def stop():
    uninstall()
