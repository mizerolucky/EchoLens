"""Splits streamed LLM tokens into complete sentences as soon as they're
unambiguous, so TTS can start on sentence 1 while sentence 2 is still being
generated.

The core rule: a run of .!? only counts as a boundary once it's followed by
whitespace that's ALREADY in the buffer — not merely "end of buffer so far".
That single rule handles both of the tricky cases on its own:

- Decimals ("$19.99"): while the buffer reads "...$19." because that's as
  far as the stream has gotten, nothing follows the period yet, so it's not
  a candidate. By the time more tokens land, either the next character is a
  digit (still no whitespace — still rejected) or it's a space starting the
  next sentence (accepted). No decimal-specific regex needed.
- Abbreviations ("Dr. Smith", "e.g. this"): once a candidate passes the
  whitespace check, the word immediately before the punctuation is checked
  against a small abbreviation set (case-insensitive). A match skips this
  candidate and scanning continues for the next one in the same buffer.

This only applies mid-stream. Once the LLM stream ends, flush() emits
whatever's left regardless of trailing whitespace — there's nothing more
coming to disambiguate it.
"""

import re

# [.!?]+ then optional closing quote/paren/bracket, then required whitespace.
# The optional-closer bit is what makes `He said "Stop." Then left.` split
# correctly — without it the quote character sits between the period and the
# space and the match would never fire.
_BOUNDARY_RE = re.compile(r"[.!?]+[\"')\]]*\s")

# Not exhaustive — tuned for common conversational cases a voice assistant's
# own replies are likely to produce. Deliberately excludes "no": for this
# use case a standalone "No." as a complete reply is far more likely than
# "no." as in "see no. 5", and a false negative here only costs a fragment
# not deemed a boundary until end-of-stream flush — cheap either way, but
# treating "No." as a real sentence matters more for a voice assistant.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "e.g", "i.e", "inc", "ltd", "co", "corp", "approx",
    "u.s", "u.k", "ph.d", "b.a", "m.a", "a.m", "p.m",
}


def _word_before(text: str, pos: int) -> str:
    start = pos
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return text[start:pos]


def _find_sentence(text: str) -> tuple[str | None, str]:
    for match in _BOUNDARY_RE.finditer(text):
        word = _word_before(text, match.start()).strip("\"'([{").lower()
        if word in _ABBREVIATIONS:
            continue
        return text[: match.end()].strip(), text[match.end() :]
    return None, text


class SentenceSplitter:
    def __init__(self):
        self._buffer = ""

    def push(self, token: str) -> list[str]:
        """Feed one streamed token; returns zero or more complete sentences
        that became available."""
        self._buffer += token
        sentences = []
        while True:
            sentence, rest = _find_sentence(self._buffer)
            if sentence is None:
                break
            sentences.append(sentence)
            self._buffer = rest
        return sentences

    def flush(self) -> list[str]:
        """Call once after the LLM stream ends. Emits whatever's left as a
        final sentence/fragment, unconditionally."""
        remaining = self._buffer.strip()
        self._buffer = ""
        return [remaining] if remaining else []
