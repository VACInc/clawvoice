"""One attended room sample for the linked administrator. Idle until explicitly called."""
from custom_components.pyscript.function import Function

SATELLITES = {
    "assist_satellite.desk_assist_satellite": "switch.desk_mic_mute",
    "assist_satellite.first_speaker_assist_satellite": "switch.first_speaker_mute",
    "assist_satellite.second_speaker_assist_satellite": "switch.second_speaker_mute",
}
PHRASES = (
    "The kitchen window faces the garden behind the house.",
    "We are having dinner together at the table this evening.",
    "She left her jacket on the back of the chair.",
    "I would like a cup of coffee with my breakfast.",
    # Separate practice sentences for a read-only comparison.
    "The green book is on the table next to the window.",
    "Our friends walked along the beach on Saturday morning.",
    "A small red car was parked across the street.",
    "The flowers in the front yard are beautiful this spring.",
    "We put the fresh bread on the shelf this afternoon.",
)


@pyscript_compile
async def ask(satellite, phrase, mic_ready):
    """Use only the answer to this question, before Assist debug and Wyoming capture."""
    import asyncio
    import base64
    from homeassistant.components.assist_pipeline import PipelineEvent, PipelineEventType, PipelineStage
    from homeassistant.components.assist_pipeline.vad import VoiceCommandSegmenter
    from pymicro_vad import MicroVad

    # ESPHome dispatches each answer to this particular entity. Ordinary Assist
    # would save a second copy before STT, even for assist_satellite.ask_question.
    pcm = bytearray()
    active = True
    claimed = False
    limit = 7 * 16000 * 2

    async def receive(*, audio_stream, start_stage, wake_word_phrase=None,
                      wake_word_audio_ms=None, **kwargs):
        nonlocal claimed
        question = satellite._ask_question_future
        if not active or claimed or question is None or question.done():
            return
        claimed = True
        emit = satellite._internal_on_pipeline_event
        satellite._run_has_tts = False
        try:
            if not mic_ready() or wake_word_phrase or wake_word_audio_ms or start_stage != PipelineStage.STT:
                return
            emit(PipelineEvent(PipelineEventType.RUN_START, {}))
            emit(PipelineEvent(PipelineEventType.STT_START, {}))
            # Use HA's speech endpoint on 10 ms frames. Leaving the mic open
            # for the full seven seconds would penalize shorter answers.
            vad = MicroVad()
            segment = VoiceCommandSegmenter()
            offset = 0
            listening = True
            async with asyncio.timeout(9):
                async for frame in audio_stream:
                    if not active or question.done() or len(frame) % 2 or not mic_ready():
                        return
                    pcm.extend(frame[:limit - len(pcm)])
                    while offset + 320 <= len(pcm):
                        chunk = bytes(pcm[offset:offset + 320])
                        offset += 320
                        if not segment.process(.01, vad.Process10ms(chunk)):
                            del pcm[offset:]
                            listening = False
                            break
                    if not listening or len(pcm) == limit:
                        break
            if len(pcm) < 38400:
                return
            emit(PipelineEvent(PipelineEventType.STT_VAD_END, {"timestamp":len(pcm) // 32}))
            emit(PipelineEvent(PipelineEventType.STT_END, {"stt_output":{"text":"Sample"}}))
        except TimeoutError:
            return
        finally:
            if active and question is satellite._ask_question_future:
                emit(PipelineEvent(PipelineEventType.RUN_END))

    # Override one idle ESPHome instance, never a class, a selector or a global
    # recording setting. Remove it even if the call is cancelled during playback.
    satellite.async_accept_pipeline_from_satellite = receive
    try:
        async with asyncio.timeout(24):
            answer = await satellite.async_internal_ask_question(
                question="Recording one voice sample after this prompt. Please say, " + phrase)
        if not claimed or not answer or len(pcm) < 38400 or not mic_ready():
            return {"status":"retry"}
        return {"status":"sample", "satellite":satellite.entity_id, "phrase":phrase,
                "pcm":base64.b64encode(pcm).decode("ascii")}
    finally:
        active = False
        pcm.clear()
        if vars(satellite).get("async_accept_pipeline_from_satellite") is receive:
            del satellite.async_accept_pipeline_from_satellite


@pyscript_compile
def install():
    from homeassistant.core import SupportsResponse

    hass = Function.hass

    async def prompt(call):
        uid = call.context.user_id
        user = await hass.auth.async_get_user(uid) if uid else None
        owner = hass.states.get("person.owner")
        if (not user or not user.is_active or not user.is_admin
                or not owner or owner.attributes.get("user_id") != uid):
            return {"status":"denied"}
        data = call.data
        target, index = data.get("satellite"), data.get("prompt")
        if (set(data) != {"satellite", "prompt", "capture"} or target not in SATELLITES
                or type(index) is not int or not 0 <= index < len(PHRASES)):
            return {"status":"invalid"}
        if "voiceenroll_active" in hass.data:
            return {"status":"busy"}
        def mic_ready():
            state = hass.states.get(SATELLITES[target])
            return state is not None and state.state == "off"

        mute = hass.states.get(SATELLITES[target])
        if mute is not None and mute.state == "on":
            return {"status":"muted"}
        if not mic_ready():
            return {"status":"unavailable"}
        component = hass.data.get("assist_satellite")
        sat = next((e for e in component.entities if e.entity_id == target), None) if component else None
        if (sat is None or not sat.available or not sat.supported_features & 2
                or sat.platform.platform_name != "esphome"
                or not callable(getattr(sat, "async_accept_pipeline_from_satellite", None))
                or "async_accept_pipeline_from_satellite" in vars(sat)):
            return {"status":"unavailable"}
        if (sat.state != "idle" or sat._is_announcing or sat._ask_question_future is not None
                or (sat._pipeline_task is not None and not sat._pipeline_task.done())):
            return {"status":"busy"}
        if data["capture"] is not True:
            return {"status":"ready", "satellite":target, "phrase":PHRASES[index]}
        hass.data["voiceenroll_active"] = target
        try:
            return await ask(sat, PHRASES[index], mic_ready)
        except Exception:
            return {"status":"retry"}
        finally:
            hass.data.pop("voiceenroll_active", None)

    if not hass.services.has_service("voiceenroll", "prompt"):
        hass.services.async_register("voiceenroll", "prompt", prompt, supports_response=SupportsResponse.ONLY)


@time_trigger("startup")
def start():
    install()


@pyscript_compile
def uninstall():
    Function.hass.services.async_remove("voiceenroll", "prompt")


@time_trigger("shutdown")
def stop():
    uninstall()
