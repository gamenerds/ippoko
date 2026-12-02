"""Pronunciation pass: built-in rules, the word table (respellings + IPA), and the TTS wiring."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from ippoko.config import IppokoConfig
from ippoko.pronounce import Pronouncer, apply_rules, apply_words, plain_text, segments, to_phonemes
from ippoko.tts import SpeechSynthesizer, split_sentences

TODAY = date(2026, 11, 30)


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        # Clock times read like a person says them
        ("Back at 9:05.", "Back at 9 oh 5."),
        ("At 10:00 then 12:00.", "At 10 o'clock then 12 o'clock."),
        ("Alarm at 6:30 AM, nap at 7:30pm.", "Alarm at 6 30 AM, nap at 7 30 PM."),
        ("Up at 7:00 a.m. Then coffee.", "Up at 7 AM. Then coffee."),
        ("16:9 and 12:30:15 and 25:99", "16:9 and 12:30:15 and 25:99"),  # aspect ratios, h:m:s stamps, impossible values
        # Dates, ranges, dashes and abbreviations
        ("Due 2026-12-03.", "Due December 3rd."),
        ("Since 2025-11-21.", "Since November 21st, 2025."),
        ("Take 5-10 minutes.", "Take 5 to 10 minutes."),
        ("Qwen3-4B and COVID-19 and GPT-6.2", "Qwen3 4B and COVID 19 and GPT 6.2"),
        ("e.g. this, i.e. that, Opus vs. Sonnet, w/ notes, w/o tests",
         "for example this, that is that, Opus versus Sonnet, with notes, without tests"),
        # "resume" is the CV only after a determiner
        ("Open your resume.", "Open your résumé."),
        ("My updated resumes are done.", "My updated résumés are done."),
        ("Resume the build, then I'll resume it.", "Resume the build, then I'll resume it."),
    ],
)
def test_built_in_rules(text: str, spoken: str) -> None:
    assert apply_rules(text, today=TODAY) == spoken


def test_word_table_respellings_acronyms_and_ipa() -> None:
    table = {"Kyiv": "Keev", "UX": "U X", "Qwen": "/tʃwˈɛn/"}
    assert apply_words("I live in kyiv.", table) == "I live in Keev."
    # Acronyms only match in capitals: "us" is not "US"
    assert apply_words("Show us the UX, ux.", {"US": "U S", "UX": "U X"}) == "Show us the U X, ux."
    out = apply_words("Qwen3 runs Qwen's gate.", table)
    assert out == "[Qwen](/tʃwˈɛn/)3 runs [Qwen](/tʃwˈɛn/)'s gate."
    assert plain_text(out) == "Qwen3 runs Qwen's gate."
    assert segments("Hi [Qwen](/tʃwˈɛn/) now") == [("Hi ", False), ("tʃwˈɛn", True), (" now", False)]
    assert to_phonemes("Hi [Qwen](/tʃwˈɛn/) now", lambda t: f"<{t.strip()}>") == "<Hi> tʃwˈɛn <now>"


def test_user_file_overrides_builtins_and_reloads(tmp_path: Path) -> None:
    path = tmp_path / "pronunciations.json"
    pron = Pronouncer(path)
    assert "Qwen" in pron.table()
    pron.save_word("qwen", "Kwen")
    pron.save_word("Kyiv", "Keev")
    assert json.loads(path.read_text(encoding="utf-8")) == {"Kyiv": "Keev", "qwen": "Kwen"}
    table = pron.table()
    assert table["qwen"] == "Kwen" and "Qwen" not in table, "a user entry replaces the built-in one"
    assert pron.apply("Qwen in Kyiv at 9:05", today=TODAY) == "Kwen in Keev at 9 oh 5"
    assert pron.remove_word("KYIV") and "Kyiv" not in pron.user_table()
    path.write_text("not json", encoding="utf-8")
    assert pron.user_table() == {}, "a broken file is ignored, not fatal"


def test_pronounce_runs_before_sentence_split() -> None:
    # "e.g." would otherwise split the sentence in two
    sentences = split_sentences("Pick one, e.g. the résumé. Then rest.", lambda t: apply_rules(t, today=TODAY))
    assert sentences == ["Pick one, for example the résumé. Then rest."]
    # "5–10" (en dash) is a range, not a pause
    assert split_sentences("Take 5–10 minutes.") == ["Take 5 to 10 minutes."]


class _FakeTokenizer:
    def phonemize(self, text: str, lang: str = "en-us") -> str:
        return f"<{text.strip()}>"


class _FakeKokoro:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.calls: list[tuple[str, bool]] = []

    def create(self, text, voice, speed=1.0, lang="en-us", is_phonemes=False):  # noqa: ANN001
        self.calls.append((text, is_phonemes))
        return [0.0], 24000


def test_tts_sends_ipa_overrides_as_phonemes(tmp_path: Path) -> None:
    tts = SpeechSynthesizer(IppokoConfig(root_dir=tmp_path))
    tts._kokoro = _FakeKokoro()
    tts._kokoro_create("Plain words.", None, 1.0, "en-us")
    tts._kokoro_create("Hi [Qwen](/tʃwˈɛn/) there.", None, 1.0, "en-us")
    assert tts._kokoro.calls == [("Plain words.", False), ("<Hi> tʃwˈɛn <there.>", True)]
    assert tts._pronounce("Qwen at 9:05").startswith("[Qwen](/tʃwˈɛn/) at 9 oh 5")
