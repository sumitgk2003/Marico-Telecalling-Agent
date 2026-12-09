"""Voice + demo server.

    .venv/bin/python -m agent.voice_server        # then open http://localhost:8000

One WebSocket per call (/ws/call). Three modes share the same prompt and tools:
- hybrid (default): browser speech-to-text -> text agent -> Live model used only as the voice.
          Most reliable: the text agent decides, one reply per utterance, tools always before speech.
- voice: browser mic (16 kHz PCM16) <-> Gemini Live native-audio model (24 kHz PCM16 back).
         Speech-to-text, LLM and text-to-speech happen in one Live session; tool calls run here.
- text:  typed turns through the Step-1 SalesAgent (the fallback if Live audio fails).

Browser -> server: binary frames = mic PCM16 @16 kHz; JSON {"type":"text","text":...} | {"type":"hangup"}
Server -> browser: binary frames = agent PCM16 @24 kHz; JSON messages, see `Call.emit` callers.

A confirmed order is POSTed to the distributor OMS (mock at /oms/orders; set OMS_URL for a real one).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import os
import time
from contextlib import suppress
from pathlib import Path

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

from .data import ROOT, build_db, connect
from .fallback_lines import MAX_LLM_FAILURES, fallback_line
from .fillers import FillerBank, FillerPolicy, run_with_filler, topic_for
from .llm_agent import (DEFAULT_MODEL, QUOTA_STATS, SalesAgent, function_declarations, is_daily_quota_error,
                        run_tool)
from .prompts import CALL_CONNECTED, build_system_prompt
from .scheduler import build_call_list
from .tools import SalesTools

# 2.5 native-audio beat gemini-4-live on tool reliability (Dec 7 tests, see CLAUDE.md); both run on v1alpha.
LIVE_MODEL = os.environ.get("GEMINI_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025")
LIVE_VOICE = os.environ.get("GEMINI_LIVE_VOICE", "Kore")
# Hybrid mode's voice (TTS only). gemini-4-live, Dec 8 on 8 real lines (Hindi/Marathi/English): first audio
# 0.5-1.0 s (2.5 native-audio: 1.0-4.1 s), 8/8 word for word. As a full agent it was unreliable (Dec 7), but
# here it only reads lines. If it cannot be reached, LiveTTS falls back to LIVE_MODEL.
TTS_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-4-live")


def live_setup(model: str) -> tuple[str, types.ThinkingConfig]:
    """API version and thinking config per Live model: gemini-4 models are on v1beta and take a thinking
    level (a thinking budget is refused with 1007); the 2.5 native-audio previews only work on v1alpha."""
    if model.startswith("gemini-4"):
        return "v1beta", types.ThinkingConfig(thinking_level="minimal")
    return "v1alpha", types.ThinkingConfig(thinking_budget=0)
VAD_SILENCE_MS = int(os.environ.get("VAD_SILENCE_MS", "800"))
LIVE_THINKING_BUDGET = int(os.environ.get("LIVE_THINKING_BUDGET", "0"))
PORT = int(os.environ.get("PORT", "8000"))
OMS_URL = os.environ.get("OMS_URL", f"http://127.0.0.1:{PORT}/oms/orders")
WEB = ROOT / "web"

log = logging.getLogger("voice")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
app = FastAPI(title="Marico AI Telecalling Agent")
app.mount("/static", StaticFiles(directory=WEB), name="static")
OMS_RECEIVED: list[dict] = []          # what the mock distributor OMS has accepted
# cached "Ji, ek second" audio (§7.1), filled at startup; one cache per voice model so fillers sound like Priya
# (older voice's takes play until each line is re-recorded in the new voice)
FILLERS = (FillerBank(LIVE_VOICE) if TTS_MODEL == LIVE_MODEL
           else FillerBank(f"{LIVE_VOICE}@{TTS_MODEL}", fallback_voice=LIVE_VOICE))


@app.on_event("startup")
async def _cache_fillers():
    if FILLERS.missing() and os.environ.get("GEMINI_API_KEY"):
        asyncio.create_task(FILLERS.fill(synth_line, gap=3.0))


# ---------------------------------------------------------------- REST
@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/retailers")
def retailers():
    con = connect()
    rows = con.execute("""SELECT r.Retailer_ID, r.Retailer_Name, r.City, r.Preferred_Language,
                          r.Distributor_ID, p.Do_Not_Call_Flag, p.Preferred_Calling_Window
                          FROM retailers r JOIN preferences p USING(Retailer_ID) ORDER BY r.Retailer_ID""")
    return [dict(r) for r in rows]


@app.get("/api/call-list")
def call_list():
    calls, skipped = build_call_list()
    return {"calls": calls, "skipped": [{"retailer_id": r, "reason": w} for r, w in skipped]}


@app.get("/api/events")
def recent_events(limit: int = 50):
    rows = connect().execute("SELECT * FROM call_events ORDER BY event_id DESC LIMIT ?", (limit,))
    return [dict(r) for r in rows]


@app.post("/api/reset")
def reset():
    """Rebuild marico.db from the Excel (clears demo orders, events and DNC changes)."""
    build_db()
    OMS_RECEIVED.clear()
    return {"ok": True}


@app.post("/oms/orders")
async def oms_receive(order: dict):
    """Mock distributor OMS. A real DMS/ERP would validate, reserve stock and return its own id."""
    required = {"order_id", "retailer_id", "distributor_id", "lines", "total_value_inr"}
    missing = required - order.keys()
    if missing:
        return {"accepted": False, "error": f"missing fields: {sorted(missing)}"}
    oms_id = f"OMS-{order['distributor_id']}-{len(OMS_RECEIVED) + 1:05d}"
    OMS_RECEIVED.append({"oms_reference": oms_id, "received_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **order})
    return {"accepted": True, "oms_reference": oms_id}


@app.get("/oms/orders")
def oms_list():
    return OMS_RECEIVED


# ---------------------------------------------------------------- one call
def _jsonable(d):
    return json.loads(json.dumps(d, default=str, ensure_ascii=False))


class Call:
    def __init__(self, ws: WebSocket, tools: SalesTools):
        self.ws, self.tools = ws, tools
        self.ended = False
        self.closed = asyncio.Event()

    async def emit(self, **msg):
        with suppress(Exception):
            await self.ws.send_json(_jsonable(msg))

    async def emit_stage(self):
        """Sales stage pill in the UI (§7.5); sent only when it changes."""
        stage = self.tools.stage() if self.tools.s.retailer else None
        if stage and stage != getattr(self, "_stage", None):
            self._stage = stage
            await self.emit(type="stage", stage=stage)

    async def after_tool(self, name: str, args: dict, result: dict):
        """Push tool activity, cart and events to the UI; hand confirmed orders to the OMS."""
        await self.emit(type="tool", name=name, args=args, ok=result.get("ok"),
                        error=result.get("error"), result=result)
        if name in ("set_item_quantity", "confirm_order", "get_order_summary"):
            await self.emit(type="cart", **self.tools.view_cart())
        await self.emit(type="events", events=self.tools.s.events)
        if name == "confirm_order" and result.get("ok"):
            order = result["order"]
            await self.emit(type="order", order=order)
            await self.push_to_oms(order)
        if name == "end_call" and result.get("ok"):
            self.ended = True
        await self.emit_stage()

    async def push_to_oms(self, order: dict):
        try:
            async with httpx.AsyncClient(timeout=5) as c:
                r = (await c.post(OMS_URL, json=order)).json()
            self.tools._log("oms_push", {"order_id": order["order_id"], **r})
            await self.emit(type="oms", ok=r.get("accepted", False), response=r)
        except Exception as e:  # order is safe in SQLite + orders/*.json; a retry job would resend
            self.tools._log("oms_push_failed", {"order_id": order["order_id"], "error": str(e)})
            await self.emit(type="oms", ok=False, response={"error": str(e)})

    async def finish(self, reason: str):
        if not any(e["type"] == "call_ended" for e in self.tools.s.events):
            self.tools.close_call("no_order")          # keeps an earlier outcome (callback, escalated...)
        await self.emit_stage()
        await self.emit(type="call_ended", outcome=self.tools.s.outcome, order_id=self.tools.s.order_id,
                        reason=reason, events=self.tools.s.events)
        self.closed.set()


# ---------------------------------------------------------------- voice mode
async def run_voice(call: Call):
    client = genai.Client(http_options={"api_version": "v1alpha"})   # v1beta Live returns 404 (see CLAUDE.md)
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=build_system_prompt(call.tools.s.retailer),
        tools=[types.Tool(function_declarations=function_declarations())],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=LIVE_VOICE))),
        # Thinking added 2-5 s per turn in tests; a phone call can't afford it.
        thinking_config=types.ThinkingConfig(thinking_budget=LIVE_THINKING_BUDGET),
        # retailers pause between phrases ("haan 9 bhej do ... aur Parachute 500 ml"): wait a bit
        # longer before treating silence as the end of their turn
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                silence_duration_ms=VAD_SILENCE_MS)),
    )
    async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:
        await call.emit(type="status", text=f"connected to {LIVE_MODEL}")
        await session.send_realtime_input(text=CALL_CONNECTED)      # retailer picked up: agent speaks first
        state = {"last_user_audio": None, "awaiting_first_audio": False, "spoke_after_end": False}

        async def uplink():
            while True:
                msg = await call.ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    raise WebSocketDisconnect()
                if msg.get("bytes"):            # speech latency is measured in the browser (mic is always on)
                    await session.send_realtime_input(
                        audio=types.Blob(data=msg["bytes"], mime_type="audio/pcm;rate=16000"))
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    if data.get("type") == "hangup":
                        return "retailer_hung_up"
                    if data.get("type") == "text" and data.get("text", "").strip():
                        await call.emit(type="transcript", role="retailer", text=data["text"], final=True)
                        state["last_user_audio"] = time.monotonic()
                        state["awaiting_first_audio"] = True
                        call.tools.heard(data["text"])
                        await session.send_realtime_input(text=data["text"])

        async def downlink():
            while True:
                async for msg in session.receive():
                    if msg.data:
                        if state["awaiting_first_audio"] and state["last_user_audio"]:
                            ms = int((time.monotonic() - state["last_user_audio"]) * 1000)
                            await call.emit(type="latency", ms=ms)
                            state["awaiting_first_audio"] = False
                        await call.ws.send_bytes(msg.data)
                        if call.ended:
                            state["spoke_after_end"] = True
                    sc = msg.server_content
                    if sc and sc.model_turn:            # text/thought parts never reach the caller's ear
                        for part in sc.model_turn.parts or []:
                            if part.text:
                                kind = "thought" if part.thought else "text"
                                log.info("model %s part: %s", kind, part.text[:500])
                                await call.emit(type="debug", kind=kind, text=part.text)
                    if sc:
                        if sc.input_transcription and sc.input_transcription.text:
                            if state.get("new_retailer_turn", True):
                                call.tools.heard("")
                                state["new_retailer_turn"] = False
                            call.tools.s.last_retailer_text += sc.input_transcription.text
                            await call.emit(type="transcript", role="retailer", text=sc.input_transcription.text)
                        if sc.output_transcription and sc.output_transcription.text:
                            call.tools.s.agent_said += sc.output_transcription.text
                            await call.emit(type="transcript", role="agent", text=sc.output_transcription.text)
                        if sc.interrupted:
                            await call.emit(type="interrupted")      # barge-in: browser drops queued audio
                        if sc.turn_complete:
                            state["new_retailer_turn"] = True
                            await call.emit(type="turn_complete")
                            # some Live models finish a tool-only turn before speaking: hang up only
                            # after the goodbye has actually been spoken
                            if call.ended and state["spoke_after_end"]:
                                return "agent_ended_call"
                    if msg.tool_call:
                        responses = []
                        for fc in msg.tool_call.function_calls:
                            args = dict(fc.args or {})
                            result = await asyncio.to_thread(run_tool, call.tools, fc.name, args)
                            await call.after_tool(fc.name, args, result)
                            responses.append(types.FunctionResponse(id=fc.id, name=fc.name,
                                                                    response=_jsonable(result)))
                        await session.send_tool_response(function_responses=responses)
                    if msg.go_away:
                        await call.emit(type="status", text="Live session ending (server go_away)")

        async def end_watchdog():                   # goodbye never came: close 10 s after end_call
            while not call.ended:
                await asyncio.sleep(0.5)
            await asyncio.sleep(10)
            return "agent_ended_call"

        tasks = [asyncio.create_task(uplink()), asyncio.create_task(downlink()),
                 asyncio.create_task(end_watchdog())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        reason = "ended"
        for t in done:
            if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                raise t.exception()
            if not t.exception():
                reason = t.result()
        return reason


# ---------------------------------------------------------------- text mode
async def run_text(call: Call):
    events: list[tuple] = []
    agent = SalesAgent(call.tools, model=DEFAULT_MODEL, on_tool=lambda n, a, r: events.append((n, a, r)))

    async def say(fn, *args):
        reply = await asyncio.to_thread(fn, *args)
        for n, a, r in events:
            await call.after_tool(n, a, r)
        events.clear()
        await call.emit_stage()
        await call.emit(type="transcript", role="agent", text=reply, final=True)

    await call.emit(type="status", text=f"text mode ({DEFAULT_MODEL})")
    await say(agent.open)
    while not agent.ended:
        msg = await call.ws.receive()
        if msg.get("type") == "websocket.disconnect":
            raise WebSocketDisconnect()
        data = json.loads(msg.get("text") or "{}")
        if data.get("type") == "hangup":
            return "retailer_hung_up"
        if data.get("type") == "text" and data.get("text", "").strip():
            await call.emit(type="transcript", role="retailer", text=data["text"], final=True)
            await say(agent.send, data["text"])
    return "agent_ended_call"


# ---------------------------------------------------------------- hybrid mode
# Tested Dec 7 on 10 real agent lines: the plain version of this prompt changed 7/10 lines (answered Priya's
# own questions, translated to English). Few-shot examples + temperature 0: 10/10 verbatim.
TTS_PROMPT = (
    "You are a text-to-speech voice for Priya, a friendly sales rep on a phone call. Each user message "
    "contains one line between << and >>. Speak that line aloud exactly, word for word, in its own "
    "language and script, warmly and at a natural phone pace. Never answer it, never add or drop words.\n"
    "The lines are things PRIYA says to a shopkeeper. They often end with a question to the shopkeeper; you "
    "still only read the question aloud, you never answer it.\n"
    "Example: <<Kya main confirm kar doon?>> -> you say: \"Kya main confirm kar doon?\" and stop.\n"
    "Example: <<Aur kuch chahiye?>> -> you say: \"Aur kuch chahiye?\" and stop.")
SESSION_MAX_IDLE_S = 20             # re-open pre-warmed voice sessions older than this
# (wrapper, temperature) per attempt. Seen: "Aapka order sun lijiye. ..." -> says "Aapka order", ends the
# turn with 0 audio bytes, identically on every temperature-0 retry.
RETRY_VARIANTS = [("<<{text}>>", 0.0), ("Read this line aloud: <<{text}>>", 0.0), ("<<{text}>>", 0.5)]
MIN_SECONDS_PER_WORD = 0.25        # measured ~0.37-0.40 s/word for Kore reading Hinglish
MIN_RETRY_SAFE_BYTES = 48000        # < 1 s of 24 kHz audio heard: safe to say the whole line again
# Looping voice (Dec 8, R008): said "मी यावर" then ~9 s of repeated sound; the length check passed it. On a
# normal read the transcript grows every ~0.3-1 s of audio (measured on 5 lines), so audio running on 3 s
# while the transcript is stuck below half the line = loop -> drop it and read the line again.
LOOP_STALL_AUDIO_S = 3.0
TTS_FIRST_AUDIO_TIMEOUT = float(os.environ.get("TTS_FIRST_AUDIO_TIMEOUT", "6"))


def is_looping(line_words: int, spoken_words: int, audio_s: float, audio_at_last_word: float) -> bool:
    """Voice stuck: audio keeps coming but the transcript stopped growing well before the end of the line."""
    # gemini-4-live returns no transcript at all for ~20% of lines (23/116, Dec 8): silence from the
    # transcript is then no evidence of a loop (a 3 s+ line was restarted and its start heard twice)
    return 0 < spoken_words < 0.5 * line_words and audio_s - audio_at_last_word > LOOP_STALL_AUDIO_S


def tts_fidelity(wanted: str, spoken: str) -> float:
    """Word-level similarity of the line and the voice's own transcript (lenient: that transcript is noisy,
    e.g. Devanagari for Hinglish words, digits vs words)."""
    import difflib
    import re
    # gemini-4-live's transcript sometimes carries "<speaker:Priya>" or «»: not spoken, not part of the line
    # (only tag-like ASCII markers: "<<line>>" from the wrapper is punctuation around the real words)
    norm = lambda t: re.sub(r"[^\w\s]", " ", re.sub(r"</?[a-z_]+(?::[^<>]*)?/?>", " ", (t or "").lower())).split()
    if not spoken.strip():
        return 1.0                        # no transcript came back: nothing to compare
    return difflib.SequenceMatcher(None, norm(wanted), norm(spoken)).ratio()


class LiveTTS:
    """The Live native-audio model used only as a voice: one fresh session per line (a long session starts
    answering lines instead of reading them), always opened one line ahead so connect time is hidden."""

    def __init__(self, model: str = TTS_MODEL, fallback: bool = True):
        self.fallback = fallback        # off for cached fillers: never store the other voice under this one
        self._use(model)
        self._next: asyncio.Task | None = None

    def _use(self, model: str):
        version, thinking = live_setup(model)
        self.model = model
        self.client = genai.Client(http_options={"api_version": version})
        self.config = types.LiveConnectConfig(
            response_modalities=["AUDIO"], system_instruction=TTS_PROMPT, temperature=0.0,
            output_audio_transcription=types.AudioTranscriptionConfig(),   # to check what was really said
            thinking_config=thinking,
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=LIVE_VOICE))))

    async def _open(self):
        try:
            cm = self.client.aio.live.connect(model=self.model, config=self.config)
            return cm, await cm.__aenter__(), time.monotonic()
        except Exception as e:
            if self.model == LIVE_MODEL or not self.fallback:
                raise
            log.warning("tts model %s unavailable (%s), falling back to %s", self.model, str(e)[:120], LIVE_MODEL)
            self._use(LIVE_MODEL)
            cm = self.client.aio.live.connect(model=self.model, config=self.config)
            return cm, await cm.__aenter__(), time.monotonic()

    def prewarm(self):
        if self._next is None:
            self._next = asyncio.create_task(self._open())

    async def _take(self):
        self.prewarm()
        task, self._next = self._next, None
        try:
            cm, session, opened = await task
            if time.monotonic() - opened < SESSION_MAX_IDLE_S:
                return cm, session
            with suppress(Exception):           # idle sessions sometimes end the turn without audio
                await cm.__aexit__(None, None, None)
        except Exception:
            pass
        cm, session, _ = await self._open()
        return cm, session

    async def speak(self, text: str, on_audio, on_restart=None) -> tuple[float | None, str, float]:
        """Speak `text`; if the session ends the turn without audio (seen ~1 in 6 lines), say it again on a
        fresh session. The listener heard nothing, so the retry only costs ~1 s. If the voice loops, the
        listener's queued audio is dropped (`on_restart`) and the line is read again."""
        for attempt in range(len(RETRY_VARIANTS)):
            first, spoken, nbytes, cut_early = await self._speak_once(text, on_audio, attempt)
            if cut_early == "loop":
                log.warning("tts attempt %d looped (spoken=%r after %.1fs audio), restarting the line",
                            attempt + 1, spoken[:60], nbytes / 48000)
                if on_restart:
                    await on_restart(spoken)
                continue
            if nbytes > 0 and not cut_early:
                return first, spoken, nbytes / 48000
            log.warning("tts attempt %d: no/short audio (bytes=%d, cut_early=%s, spoken=%r), retrying",
                        attempt + 1, nbytes, cut_early, spoken[:60])
            if nbytes > MIN_RETRY_SAFE_BYTES:   # the listener already heard a real part: don't repeat it
                return first, spoken, nbytes / 48000
            if nbytes and on_restart:            # drop the stalled fragment so it isn't glued to the retry
                await on_restart(spoken)
        return first, spoken, nbytes / 48000

    async def _speak_once(self, text: str, on_audio, attempt: int = 0):
        """Stream `text` as 24 kHz PCM16 to on_audio. Returns (seconds to first audio, transcript of what was
        actually spoken, audio bytes, interrupted). Cancellable (barge-in).
        At temperature 0 a line that stalls stalls every time, so each retry changes wrapper/temperature."""
        wrapper, temperature = RETRY_VARIANTS[attempt]
        if attempt == 0:
            cm, session = await self._take()
            self.prewarm()
        else:
            cm = self.client.aio.live.connect(model=self.model, config=self.config.model_copy(
                update={"temperature": temperature}))
            session = await cm.__aenter__()
        t0, first, spoken, nbytes, cut_early = time.monotonic(), None, "", 0, False
        line_words, words_at, audio_at_last_word = len(text.split()), 0, 0.0
        try:
            await session.send_realtime_input(text=wrapper.format(text=text))
            receiver = session.receive().__aiter__()
            while True:
                timeout = TTS_FIRST_AUDIO_TIMEOUT if first is None else 30
                msg = await asyncio.wait_for(receiver.__anext__(), timeout)
                if msg.data:
                    first = first or time.monotonic() - t0
                    nbytes += len(msg.data)
                    await on_audio(msg.data)
                sc = msg.server_content
                if sc and sc.output_transcription and sc.output_transcription.text:
                    spoken += sc.output_transcription.text
                if len(spoken.split()) > words_at:
                    words_at, audio_at_last_word = len(spoken.split()), nbytes / 48000
                if is_looping(line_words, words_at, nbytes / 48000, audio_at_last_word):
                    return first, spoken, nbytes, "loop"
                if sc and sc.interrupted:
                    cut_early = True
                if sc and sc.turn_complete:
                    log.info("tts done: first=%s bytes=%d spoken=%r", first, nbytes, spoken[:80])
                    return first, spoken, nbytes, cut_early
        except StopAsyncIteration:
            log.info("tts stream ended early: first=%s bytes=%d spoken=%r", first, nbytes, spoken[:80])
            return first, spoken, nbytes, True
        except BaseException as e:
            log.info("tts aborted (%s): first=%s bytes=%d", type(e).__name__, first, nbytes)
            raise
        finally:
            with suppress(Exception):
                await cm.__aexit__(None, None, None)

    async def close(self):
        if self._next:
            task, self._next = self._next, None
            with suppress(Exception):
                cm, _, _ = await task
                await cm.__aexit__(None, None, None)


def quota_message(e) -> str:
    m = re.search(r"retry in ([\dhm.]+)", str(e))
    return (f"Gemini free-tier daily limit reached for {DEFAULT_MODEL}. "
            f"{'Resets in about ' + m.group(1).split('.')[0] + '. ' if m else ''}"
            "Options: wait for the reset, or enable billing on the API key.")


async def synth_line(text: str) -> bytes:
    """Whole line as PCM via a one-off LiveTTS session (for cached filler audio)."""
    chunks: list[bytes] = []

    async def keep(b):
        chunks.append(b)

    async def restart(_spoken):                 # looped take: keep only the clean re-read
        chunks.clear()
    tts = LiveTTS(fallback=False)
    try:
        _, spoken, _ = await tts.speak(text, keep, on_restart=restart)
    finally:
        await tts.close()
    if tts_fidelity(text, spoken) < 0.5:
        raise ValueError(f"voice said {spoken!r}")
    return b"".join(chunks)


async def run_hybrid(call: Call):
    """Browser speech-to-text -> text agent (reliable tool use) -> Live voice reads the reply.
    One reply per utterance; whatever the retailer says while the agent is thinking is merged into the
    next turn, so the agent never answers stale sentences one by one."""
    events: list[tuple] = []
    filler_policy = FillerPolicy()
    agent = SalesAgent(call.tools, model=DEFAULT_MODEL, on_tool=lambda n, a, r: events.append((n, a, r)))
    tts = LiveTTS()
    tts.prewarm()
    if FILLERS.uncovered():                      # startup caching failed for some lines: try again quietly
        asyncio.create_task(FILLERS.fill(synth_line, gap=3.0))
    inbox: asyncio.Queue = asyncio.Queue()
    speaking: dict = {"task": None, "interrupted": False}

    async def reader():
        while True:
            msg = await call.ws.receive()
            if msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect()
            data = json.loads(msg.get("text") or "{}")
            kind = data.get("type")
            if kind == "hangup":
                return "retailer_hung_up"
            if kind == "barge_in" and speaking["task"] and not speaking["task"].done():
                speaking["task"].cancel()
                speaking["interrupted"] = True
            if kind == "text" and data.get("text", "").strip():
                await inbox.put(data["text"].strip())

    async def play_filler(retailer_text: str = "", still: bool = False):
        """One short holding line about what is happening ("checking stock..."). Not part of the model
        history or the reply."""
        topic = topic_for(list(events), retailer_text)        # tools already run this turn (+ their results)
        if still:
            filler_policy.still_used()
        else:
            filler_policy.used()
        text, pcm = FILLERS.pick(agent.current_language, topic, filler_policy, still=still)
        await call.emit(type="filler", text=text, audio=pcm is not None)
        if pcm:
            await call.ws.send_bytes(pcm)
        call.tools._log("filler", {"text": text, "topic": topic, "still": still, "cached_audio": pcm is not None})

    llm = {"fails": 0}

    async def model_down(fn, e) -> str:
        """Gemini failed after its retries: say a fixed line and keep the call (§ reliability)."""
        llm["fails"] += 1
        lang = agent.current_language
        call.tools._log("llm_failure", {"error": f"{type(e).__name__}: {str(e)[:200]}", "count": llm["fails"]})
        await call.emit(type="status", text=f"(Gemini unavailable: {type(e).__name__}; fixed line used)")
        if fn == agent.open:
            line = fallback_line(lang, "greet", shop=call.tools.s.retailer["Retailer_Name"])
            agent.inject_opening(line)
            return line
        if is_daily_quota_error(e) or llm["fails"] >= MAX_LLM_FAILURES:
            if is_daily_quota_error(e):
                await call.emit(type="error", text=quota_message(e))
            call.tools.escalate_to_human("llm_unavailable")
            agent.ended = True
            return fallback_line(lang, "bye")
        return fallback_line(lang, "repeat")

    async def respond(fn, *args):
        t0, q0 = time.monotonic(), dict(QUOTA_STATS)
        await call.emit(type="agent_state", state="thinking")
        work = asyncio.ensure_future(asyncio.to_thread(fn, *args))
        filler_policy.new_turn()
        if fn != agent.open:                                 # never before the greeting
            said = args[0] if args else ""
            await run_with_filler(work, (lambda: play_filler(said)) if filler_policy.allowed() else None,
                                  (lambda: play_filler(said, still=True)) if filler_policy.still_allowed() else None)
        try:
            reply = await work
            llm["fails"] = 0
        except Exception as e:
            log.warning("agent turn failed: %r", e)
            reply = await model_down(fn, e)
        llm_ms = int((time.monotonic() - t0) * 1000)
        quota_wait_ms = int((QUOTA_STATS["wait_s"] - q0["wait_s"]) * 1000)
        requests = QUOTA_STATS["requests"] - q0["requests"]
        read_back = any(r.get("ok") and (n == "get_order_summary" or "order_summary" in r) for n, a, r in events)
        for n, a, r in events:
            await call.after_tool(n, a, r)
        events.clear()
        await call.emit_stage()
        if not inbox.empty() and not agent.ended:
            # The retailer kept talking while we were thinking: this reply is already stale. Don't say it;
            # answer everything they said in one go instead (no more replying to old sentences one by one).
            await call.emit(type="status", text="(retailer spoke again: reply dropped, answering everything together)")
            speaking["superseded"] = True
            return
        await call.emit(type="transcript", role="agent", text=reply, final=True)
        await call.emit(type="agent_state", state="speaking")
        async def restart(heard):                # looping voice: browser drops queued audio, line is re-read
            call.tools._log("tts_loop", {"line": reply, "heard": heard})
            await call.emit(type="tts_restart")
        speaking["task"] = asyncio.create_task(tts.speak(reply, call.ws.send_bytes, restart))
        tts_ms = None
        try:
            first, spoken, audio_s = await speaking["task"]
            tts_ms = int(first * 1000) if first else None
            fidelity = tts_fidelity(reply, spoken)
            # The voice's own transcript is often cut short even when the audio is complete; only a short
            # transcript AND audio too short for the sentence means words were really skipped or changed.
            if fidelity < 0.75 and audio_s < MIN_SECONDS_PER_WORD * len(reply.split()):
                log.warning("tts deviated (%.2f): wanted %r, said %r", fidelity, reply, spoken)
                call.tools._log("tts_deviation", {"wanted": reply, "spoken": spoken, "similarity": fidelity})
                await call.emit(type="spoken_differs", text=spoken, similarity=fidelity)
        except asyncio.CancelledError:
            if not speaking["interrupted"]:      # the call itself is being cancelled
                raise
            if read_back:                        # §7.2: a cut-off read-back can't be confirmed
                call.tools.s.readback_interrupted = True
                call.tools._log("readback_interrupted", {"line": reply})
        except Exception as e:                  # voice failed: browser reads the text with its own voice
            log.warning("tts failed: %r", e)
            await call.emit(type="tts_failed", text=reply)
        await call.emit(type="timing", llm_ms=llm_ms, quota_wait_ms=quota_wait_ms, llm_requests=requests,
                        tts_first_audio_ms=tts_ms)
        await call.emit(type="agent_state", state="listening")

    async def conversation():
        await call.emit(type="status", text=f"hybrid: browser STT → {DEFAULT_MODEL} → {TTS_MODEL} voice")
        await respond(agent.open)
        while not agent.ended:
            parts = [await inbox.get()]
            while not inbox.empty():             # said more while we were busy: one merged turn
                parts.append(inbox.get_nowait())
            text = " ".join(parts)
            await call.emit(type="transcript", role="retailer", text=text, final=True)
            if speaking["interrupted"]:
                text = "[You were interrupted mid-sentence.] " + text
                speaking["interrupted"] = False
            if speaking.get("superseded"):
                text = ("[Your previous reply was NOT heard: the retailer kept talking. Reply once to "
                        "everything below.] " + text)
                speaking["superseded"] = False
            await respond(agent.send, text)
        return "agent_ended_call"

    tasks = [asyncio.create_task(reader()), asyncio.create_task(conversation())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        for t in done:
            if t.exception():
                raise t.exception()
            return t.result()
    finally:
        await tts.close()


@app.websocket("/ws/call")
async def ws_call(ws: WebSocket, retailer_id: str, mode: str = "hybrid"):
    await ws.accept()
    tools = SalesTools(connect())
    start = tools.start_call(retailer_id)
    if not start["ok"]:
        await ws.send_json({"type": "blocked", **start})
        await ws.close()
        return
    call = Call(ws, tools)
    await call.emit(type="call_started", call_id=tools.s.call_id, mode=mode, **start)
    await call.emit_stage()
    reason = "ended"
    try:
        runner = {"voice": run_voice, "text": run_text, "hybrid": run_hybrid}.get(mode, run_hybrid)
        reason = await runner(call)
    except WebSocketDisconnect:
        reason = "browser_disconnected"
    except Exception as e:
        reason = f"error: {type(e).__name__}"
        tools.escalate_to_human(f"system_error: {type(e).__name__}")
        if is_daily_quota_error(e):
            text = quota_message(e)
        else:
            text = f"{type(e).__name__}: {str(e)[:300]}"
        await call.emit(type="error", text=text)
    await call.finish(reason)
    with suppress(Exception):
        await ws.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT)
