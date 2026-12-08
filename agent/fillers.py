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
from pathlib import Path
from typing import Awaitable, Callable

from .data import ROOT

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
# Tools that look something up: only then does "let me check" make sense.
LOOKUP_TOOLS = {"verify_identity", "get_recommendations", "search_products", "set_item_quantity", "view_cart"}

# hold = neutral "one second"; check = "let me check", only while a lookup runs; still = apology for a very
# long wait. Priya is female (रही, बघते).
FILLERS: dict[str, dict[str, str]] = {
    "Hindi": {"hold": "Ji, ek second.", "check": "Haan ji, dekh rahi hoon.",
                 "still": "Maaf kijiye, bas ek pal aur."},
    "English": {"hold": "Sure, just a moment.", "check": "One second, let me check.",
                 "still": "Sorry for the wait, almost there."},
    "Marathi": {"hold": "हो, एक सेकंद.", "check": "थांबा हं, बघते.",
                 "still": "माफ करा, अजून एक क्षण."},
    "Gujarati": {"hold": "હા, એક સેકન્ડ.", "check": "જરા જોઉં છું.",
                 "still": "માફ કરજો, બસ એક ક્ષણ."},
    "Bengali": {"hold": "হ্যাঁ, এক সেকেন্ড.", "check": "এক মিনিট, দেখছি.",
                 "still": "দুঃখিত, আর এক মুহূর্ত."},
    "Assamese": {"hold": "হয়, এক ছেকেণ্ড.", "check": "অলপ ৰ'ব, চাই আছোঁ.",
                 "still": "ক্ষমা কৰিব, আৰু এক মুহূৰ্ত."},
    "Odia": {"hold": "ହଁ, ଗୋଟିଏ ସେକେଣ୍ଡ.", "check": "ଟିକେ ରୁହନ୍ତୁ, ଦେଖୁଛି.",
                 "still": "କ୍ଷମା କରିବେ, ଆଉ ଟିକେ."},
    "Tamil": {"hold": "சரி, ஒரு நிமிஷம்.", "check": "கொஞ்சம் இருங்க, பார்க்கிறேன்.",
                 "still": "மன்னிக்கவும், இன்னும் ஒரு நிமிஷம்."},
    "Telugu": {"hold": "సరే, ఒక్క నిమిషం.", "check": "కొంచెం ఆగండి, చూస్తున్నాను.",
                 "still": "క్షమించండి, ఇంకొక్క క్షణం."},
    "Kannada": {"hold": "ಹೌದು, ಒಂದು ನಿಮಿಷ.", "check": "ಸ್ವಲ್ಪ ಇರಿ, ನೋಡ್ತಿದ್ದೀನಿ.",
                 "still": "ಕ್ಷಮಿಸಿ, ಇನ್ನೊಂದು ಕ್ಷಣ."},
    "Malayalam": {"hold": "ശരി, ഒരു നിമിഷം.", "check": "ഒന്ന് നിൽക്കൂ, നോക്കട്ടെ.",
                 "still": "ക്ഷമിക്കണം, ഒരു നിമിഷം കൂടി."},
}
ALL_LINES = [line for kinds in FILLERS.values() for line in kinds.values()]


class FillerPolicy:
    """Per call: whether this turn may get a filler, and which kind."""

    def __init__(self, min_gap: int = MIN_TURNS_BETWEEN, max_per_call: int = MAX_PER_CALL):
        self.min_gap, self.max = min_gap, max_per_call
        self.turn, self.last, self.count = 0, -99, 0

    def new_turn(self):
        self.turn += 1

    def allowed(self) -> bool:
        return self.count < self.max and self.turn - self.last >= self.min_gap

    def used(self):
        self.last, self.count = self.turn, self.count + 1

    @staticmethod
    def kind(tools_running: list[str]) -> str:
        return "check" if any(t in LOOKUP_TOOLS for t in tools_running) else "hold"


class FillerBank:
    """Cached filler audio (24 kHz PCM16) per voice and line."""

    def __init__(self, voice: str, cache_dir: Path = CACHE_DIR):
        self.dir = Path(cache_dir) / voice
        self.audio: dict[str, bytes] = {}
        self._filling = False
        for line in ALL_LINES:
            p = self._path(line)
            if p.exists():
                self.audio[line] = p.read_bytes()

    def _path(self, line: str) -> Path:
        return self.dir / (hashlib.sha1(line.encode()).hexdigest()[:16] + ".pcm")

    def missing(self) -> list[str]:
        return [l for l in ALL_LINES if l not in self.audio]

    def store(self, line: str, pcm: bytes) -> bool:
        if len(pcm) < MIN_FILLER_AUDIO_S * 48000:          # 24 kHz x 2 bytes
            return False
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path(line).write_bytes(pcm)
        self.audio[line] = pcm
        return True

    def pick(self, language: str, kind: str = "hold") -> tuple[str, bytes | None]:
        """(text, cached audio or None -> browser voice speaks the text)."""
        line = (FILLERS.get(language) or FILLERS["Hindi"])[kind]
        return line, self.audio.get(line)

    async def fill(self, synth: Callable[[str], Awaitable[bytes]], concurrency: int = 3):
        """Generate audio for every uncached line (run once at server start; the Live voice has no daily cap)."""
        sem = asyncio.Semaphore(concurrency)

        async def one(line):
            async with sem:
                for attempt in range(3):
                    try:
                        if self.store(line, await synth(line)):
                            return
                    except Exception as e:                 # browser voice covers a missing line
                        log.warning("filler %r: %r", line, e)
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
