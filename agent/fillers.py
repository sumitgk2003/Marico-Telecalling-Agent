"""Short filler lines ("Ji, ek second...") played while the agent is thinking (CLAUDE.md §7.1).

Hybrid turns take 2-8 s on the free tier and each tool round trip adds ~1 s. Silence makes retailers say
"hello? hello?", which speech recognition then sends as a new utterance. One filler per turn fills the gap.

Audio is generated once with the same Live voice as the agent and cached on disk (filler_cache/), so a
filler plays instantly instead of waiting ~1 s for a TTS session. Fillers are not agent statements: they
never go into the model history or the transcript as a reply.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from pathlib import Path
from typing import Awaitable, Callable

from .data import ROOT
from .filler_lines import ALL_LINES, FILLERS, TOPICS  # noqa: F401

log = logging.getLogger("fillers")

# Tuned on a real Marathi call (Dec 8): at 1.2 s / on every tool call a filler played on all 5 turns and
# "wait, let me look" followed a plain "yes". The reply already comes ~2-4 s after the retailer stops, so a
# filler is only for the really slow turns, never two turns running, and at most a few per call.
FILLER_AFTER_S = 2.5            # no reply by then -> a filler (if the policy allows one)
MIN_TURNS_BETWEEN = 2           # filler on turn n -> none on turn n+1
MAX_PER_CALL = 3
# Free-tier Gemini turns sometimes take 10-45 s (R003, Dec 8: retailer said "hello?" twice). One apology line
# at 8 s, every turn regardless of the policy above: silence that long is worse than repetition.
STILL_AFTER_S = 8.0
CACHE_DIR = ROOT / "filler_cache"
MIN_FILLER_AUDIO_S = 0.35       # shorter than this = the voice stalled; don't cache it
# Longer than this = the voice looped/dragged (a Marathi 3-word line came out 10.7 s). Good reads: 0.3-0.64 s/word.
MAX_S_PER_WORD, MAX_EXTRA_S = 0.6, 0.6


MAX_S_PER_CHAR = 0.09          # Dravidian/Malayalam words are long: a per-word limit alone is too strict
MAX_STILL_PER_CALL = 3          # the 8 s apology: separate cap, so a slow call doesn't apologise every turn


def audio_ok(line: str, pcm: bytes) -> bool:
    """Plausible length for a clean read of `line` (24 kHz PCM16)."""
    seconds = len(pcm) / 48000
    limit = max(MAX_S_PER_WORD * len(line.split()), MAX_S_PER_CHAR * len(line.replace(" ", ""))) + MAX_EXTRA_S
    return MIN_FILLER_AUDIO_S <= seconds <= limit


# ---------------------------------------------------------------- what the filler talks about
# The line names the step IN PROGRESS ("checking stock"), never a result: the tool may still refuse.
# Tools run instantly when the model picks them, so when a filler is due we know the tool AND its result.
# (A filler per tool is the design of NVIDIA Nemotron VoiceChat, arXiv 2609.21967.)
TOOL_TOPIC = {
    "set_item_quantity": "stock", "search_products": "stock",
    "verify_identity": "history", "get_recommendations": "history", "suggest_products": "history",
    "get_order_summary": "summary", "view_cart": "summary",
    "confirm_order": "order", "log_complaint": "complaint", "schedule_callback": "callback",
    "request_discount": "request", "escalate_to_human": "request",
    "log_market_insight": "note", "set_do_not_call": "note", "cancel_order": "cancel",
}
TOPIC_RANK = ["order", "cancel", "complaint", "callback", "request", "summary", "stock", "history", "note"]
# These lines only fit a successful tool: a refused confirm_order is not "sending your order", and a first
# cancel_order only asks the retailer.
NEEDS_OK = {"order", "cancel", "callback"}

# No tool picked yet (model still thinking): "stock" only on clear signals (brand, pack unit, number).
_STOCK_HINTS = re.compile(
    r"\d|parachute|saffola|livon|set ?wet|nihar|oats|serum|litre|liter|bottle|piece|"
    r"पॅराशूट|पैराशूट|पेराशूट|सफोला|सफ़ोला|लिवॉन|लिव्हॉन|लिवोन|सेट वेट|निहार|ओट्स|सीरम|"
    r"लिटर|लीटर|बॉटल|बोतल|बाटली|पीस|डबा|डबे|"
    # not ek/do/एक/दो: "kar do", "de do", "ek second" are not quantities
    r"\b(?:teen|char|paanch|das|bees|pachaas|pandrah|baarah|terah|chhe|saat|aath|nau|gyarah|solah|pachchis|tees|chalis|sau)\b|"
    r"(?:^|\s)(?:दोन|तीन|चार|पाच|पांच|सहा|छह|सात|आठ|नऊ|नौ|दहा|दस|अकरा|ग्यारह|बारा|बारह|तेरा|तेरह|चौदा|चौदह|पंधरा|पंद्रह|सोळा|सोलह|वीस|बीस|पंचवीस|पच्चीस|तीस|चाळीस|चालीस|पन्नास|पचास|शंभर|सौ)(?=[\s,.?!]|$)",
    re.IGNORECASE)


_COMPLAINT_HINTS = re.compile(
    r"leak|kharab|galat|toot|tut[ai]|damage|broken|wrong|complain|shikayat|problem|expired|expiry|"
    r"लीक|खराब|गलत|टूट|तुट|फुट|शिकायत|तक्रार|चुकीच|प्रॉब्लेम|प्रोब्लेम|समस्या|एक्सपायर", re.IGNORECASE)


def topic_for(tool_events: list[tuple[str, dict, dict]], retailer_text: str = "") -> str:
    """Filler topic for this turn: from the tools already run (name, args, result), else from the words."""
    found = set()
    for name, _args, result in tool_events:
        topic = TOOL_TOPIC.get(name)
        if topic and (topic not in NEEDS_OK or (result or {}).get("ok")):
            found.add(topic)
    for topic in TOPIC_RANK:
        if topic in found:
            return topic
    if not tool_events and _COMPLAINT_HINTS.search(retailer_text or ""):
        return "complaint"                       # "ek bottle leak thi": not a stock question
    if not tool_events and _STOCK_HINTS.search(retailer_text or ""):
        return "stock"
    return "hold"


class FillerPolicy:
    """Per call: whether this turn may get a filler, and which line (variants in turn, so no line twice
    while an unused one exists)."""

    def __init__(self, min_gap: int = MIN_TURNS_BETWEEN, max_per_call: int = MAX_PER_CALL,
                 max_still: int = MAX_STILL_PER_CALL):
        self.min_gap, self.max, self.max_still = min_gap, max_per_call, max_still
        self.turn, self.last, self.count, self.still_count = 0, -99, 0, 0
        self._next: dict[str, int] = {}

    def new_turn(self):
        self.turn += 1

    def allowed(self) -> bool:
        return self.count < self.max and self.turn - self.last >= self.min_gap

    def used(self):
        self.last, self.count = self.turn, self.count + 1

    def still_allowed(self) -> bool:
        return self.still_count < self.max_still

    def still_used(self):
        self.still_count += 1

    def choose(self, key: str, lines: list[str]) -> str:
        i = self._next.get(key, 0)
        self._next[key] = i + 1
        return lines[i % len(lines)]


class FillerBank:
    """Cached filler audio (24 kHz PCM16) per voice and line."""

    def __init__(self, voice: str, cache_dir: Path = CACHE_DIR, fallback_voice: str | None = None):
        """`fallback_voice`: an older cache (e.g. the previous voice model) played until this voice has its
        own take of a line; fill() then records the line in this voice."""
        self.dir = Path(cache_dir) / voice
        self.audio: dict[str, bytes] = {}
        self.own: set[str] = set()
        self._filling = False
        for line in ALL_LINES:
            p = self._path(line)
            if p.exists():
                pcm = p.read_bytes()
                if audio_ok(line, pcm):
                    self.audio[line] = pcm
                    self.own.add(line)
                else:                                   # bad take cached by an older version: re-record it
                    log.warning("filler %r: cached audio %.1fs looks broken, dropping", line, len(pcm) / 48000)
                    p.unlink()
        if fallback_voice:
            for line in ALL_LINES:
                p = Path(cache_dir) / fallback_voice / self._path(line).name
                if line not in self.audio and p.exists() and audio_ok(line, p.read_bytes()):
                    self.audio[line] = p.read_bytes()

    def _path(self, line: str) -> Path:
        return self.dir / (hashlib.sha1(line.encode()).hexdigest()[:16] + ".pcm")

    def missing(self) -> list[str]:
        """Lines without a take in this voice (an older voice's take may still cover them)."""
        return [l for l in ALL_LINES if l not in self.own]

    def uncovered(self) -> list[str]:
        """Lines with no audio at all (the browser voice would have to read them)."""
        return [l for l in ALL_LINES if l not in self.audio]

    def store(self, line: str, pcm: bytes) -> bool:
        if not audio_ok(line, pcm):                        # stalled or looped take
            return False
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path(line).write_bytes(pcm)
        self.audio[line] = pcm
        self.own.add(line)
        return True

    def pick(self, language: str, topic: str = "hold", policy: FillerPolicy | None = None,
             still: bool = False) -> tuple[str, bytes | None]:
        """(text, cached audio or None -> browser voice speaks the text). `still` = long-wait apology,
        topic-specific where the language has one ("the stock check is taking a moment")."""
        table = FILLERS.get(language) or FILLERS["Hindi"]
        key = (f"still_{topic}" if f"still_{topic}" in table else "still") if still else topic
        lines = table.get(key) or table["hold"]
        line = (policy or FillerPolicy()).choose(f"{language}:{key}", lines)
        return line, self.audio.get(line)

    async def fill(self, synth: Callable[[str], Awaitable[bytes]], concurrency: int = 1, gap: float = 0.0):
        """Generate audio for every line this voice has no take of. gemini-4-live has a per-minute quota
        (Dec 8: 165 lines at concurrency 3 hit it in ~30 s), so go one line at a time with a `gap`, and on a
        quota error wait a minute."""
        sem = asyncio.Semaphore(concurrency)

        async def one(line):
            async with sem:
                for attempt in range(3):
                    try:
                        pcm = await synth(line)
                        if self.store(line, pcm):
                            await asyncio.sleep(gap)
                            return
                        log.warning("filler %r: take %.1fs has an implausible length, retrying",
                                    line, len(pcm) / 48000)
                    except Exception as e:                 # browser voice covers a missing line
                        log.warning("filler %r: %r", line, e)
                        if "quota" in str(e).lower():
                            await asyncio.sleep(60)
                    await asyncio.sleep(2 * (attempt + 1))    # DNS/network blips came in bursts
        if self._filling:
            return
        self._filling = True
        try:
            await asyncio.gather(*(one(l) for l in self.missing()))
        finally:
            self._filling = False
        log.info("filler audio: %d/%d lines cached", len(self.audio), len(self.audio) + len(self.missing()))


async def run_with_filler(work: asyncio.Future, play: Callable[[str], Awaitable[None]] | None,
                          play_still: Callable[[], Awaitable[None]] | None = None,
                          delay: float = FILLER_AFTER_S, still_after: float = STILL_AFTER_S) -> list[str]:
    """Wait for `work`. At `delay` s still running -> `play()` (if given: the per-call policy allows it);
    at `still_after` s still running -> `play_still()`. Returns what played, e.g. ["filler", "still"]."""
    loop, played = asyncio.get_running_loop(), []
    t0 = loop.time()
    if play:
        await asyncio.wait({work}, timeout=delay)
        if work.done():
            return played
        await play()
        played.append("filler")
    if play_still:
        await asyncio.wait({work}, timeout=max(0.0, still_after - (loop.time() - t0)))
        if work.done():
            return played
        await play_still()
        played.append("still")
    return played
