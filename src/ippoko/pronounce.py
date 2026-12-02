from __future__ import annotations

import calendar
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path

from ippoko.config import read_json, write_json_atomic

BUILTIN_WORDS: dict[str, str] = {
    "Qwen": "/tʃwˈɛn/",
    "UX": "U X",
    "CLI": "C L I",
    "TODO": "to do",
    "TODOs": "to dos",
}

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_TIME_RE = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])(\s*[AaPp]\.?[Mm]\b\.?)?")
_RANGE_RE = re.compile(r"(?<![\w.:-])(\d+)\s?[-–]\s?(\d+)(?![\w.:-])")
_INNER_DASH_RE = re.compile(r"(?<=[A-Za-z0-9])-(?=\d)|(?<=\d)-(?=[A-Za-z])")
_ABBREVIATIONS = [
    (re.compile(r"\be\.g\.(?=[\s,]|$)", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.(?=[\s,]|$)", re.IGNORECASE), "that is"),
    (re.compile(r"\bvs\.?(?=\s)", re.IGNORECASE), "versus"),
    (re.compile(r"\bw/o\b", re.IGNORECASE), "without"),
    (re.compile(r"\bw/(?=\s)", re.IGNORECASE), "with"),
]
_RESUME_RE = re.compile(
    r"\b(my|your|his|her|their|our|the|a|this)\s+"
    r"((?:updated|new|old|current|latest|whole|final|full|tech|technical)\s+)?"
    r"resum[eé](s?)\b",
    re.IGNORECASE,
)
_IPA_TOKEN_RE = re.compile(r"\[([^\]]+)\]\((/[^)\n]+/)\)")


def _say_time(m: re.Match[str]) -> str:
    hour, minute = int(m.group(1)), int(m.group(2))
    if hour > 24 or minute > 59:
        return m.group(0)
    ampm = m.group(3) or ""
    suffix = " " + re.sub(r"[.\s]", "", ampm).upper() if ampm else ""
    rest = m.string[m.end() :]
    if ampm.endswith(".") and (not rest.strip() or re.match(r"\s+[A-Z\[]", rest)):
        suffix += "."
    if minute == 0:
        return f"{hour}{suffix}" if suffix else f"{hour} o'clock"
    if minute < 10:
        return f"{hour} oh {minute}{suffix}"
    return f"{hour} {minute}{suffix}"


def _say_iso_date(m: re.Match[str], today: date) -> str:
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return m.group(0)
    ordinal = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    said = f"{calendar.month_name[month]} {day}{ordinal}"
    return said if year == today.year else f"{said}, {year}"


def apply_rules(text: str, *, today: date | None = None) -> str:
    if not text:
        return text
    today = today or date.today()
    rules = [
        (_ISO_DATE_RE, lambda m: _say_iso_date(m, today)),
        (_TIME_RE, _say_time),
        (_RANGE_RE, r"\1 to \2"),
        (_INNER_DASH_RE, " "),
        *_ABBREVIATIONS,
        (_RESUME_RE, lambda m: f"{m.group(1)} {m.group(2) or ''}résumé{m.group(3)}"),
    ]
    for pattern, replacement in rules:
        text = pattern.sub(replacement, text)
    return text


def apply_words(text: str, table: dict[str, str]) -> str:
    if not text:
        return text
    for key in sorted(table, key=len, reverse=True):
        word, said = key.strip(), table[key].strip()
        if not word or not said:
            continue
        flags = 0 if len(word) >= 2 and word.isupper() else re.IGNORECASE
        pattern = re.compile(rf"(?<![\w\[/])({re.escape(word)})(?![A-Za-z\]])", flags)
        if len(said) > 2 and said.startswith("/") and said.endswith("/"):
            text = pattern.sub(lambda m, ipa=said: f"[{m.group(1)}]({ipa})", text)
        else:
            text = pattern.sub(lambda _m, respelling=said: respelling, text)
    return text


def plain_text(text: str) -> str:
    return _IPA_TOKEN_RE.sub(r"\1", text)


def has_phonemes(text: str) -> bool:
    return bool(_IPA_TOKEN_RE.search(text))


def segments(text: str) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    pos = 0
    for m in _IPA_TOKEN_RE.finditer(text):
        if m.start() > pos:
            out.append((text[pos : m.start()], False))
        out.append((m.group(2).strip()[1:-1], True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], False))
    return out


def to_phonemes(text: str, phonemize: Callable[[str], str]) -> str:
    pieces = []
    for piece, is_phonemes in segments(text):
        if is_phonemes:
            pieces.append(piece)
        elif piece.strip():
            pieces.append(phonemize(piece))
    return " ".join(piece for piece in pieces if piece)


def load_table(path: Path | None) -> dict[str, str]:
    raw = read_json(path, {}) if path is not None else {}
    return {str(k).strip(): v.strip() for k, v in raw.items() if str(k).strip() and isinstance(v, str) and v.strip()}


class Pronouncer:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._sig: tuple[float, int] | None = None
        self._user: dict[str, str] = {}

    def user_table(self) -> dict[str, str]:
        if self.path is not None:
            try:
                st = self.path.stat()
                sig = (st.st_mtime, st.st_size)
            except OSError:
                sig = None
            if sig != self._sig:
                self._sig = sig
                self._user = load_table(self.path) if sig else {}
        return dict(self._user)

    def table(self) -> dict[str, str]:
        merged = dict(BUILTIN_WORDS)
        for word, said in self.user_table().items():
            merged = {k: v for k, v in merged.items() if k.lower() != word.lower()}
            merged[word] = said
        return merged

    def apply(self, text: str, *, today: date | None = None) -> str:
        return apply_words(apply_rules(text, today=today), self.table())

    def save_word(self, word: str, said: str) -> None:
        if self.path is None:
            raise RuntimeError("No pronunciations file configured")
        table = load_table(self.path)
        table[word.strip()] = said.strip()
        self._write(table)

    def remove_word(self, word: str) -> bool:
        if self.path is None:
            return False
        table = load_table(self.path)
        kept = {k: v for k, v in table.items() if k.lower() != word.strip().lower()}
        removed = len(kept) < len(table)
        if removed:
            self._write(kept)
        return removed

    def _write(self, table: dict[str, str]) -> None:
        assert self.path is not None
        write_json_atomic(self.path, dict(sorted(table.items(), key=lambda kv: kv[0].lower())))
