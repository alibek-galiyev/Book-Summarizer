"""Vocabulary cards: word statistics, the model's JSON, and the Anki export."""

import csv
import io

import pytest

from book_summarizer import config, vocab


def test_parse_word_cards_plain_array():
    text = '[{"word": "Obstinate", "definition": "stubborn", "translation": "упрямый"}]'
    cards = vocab.parse_word_cards(text)
    assert list(cards) == ["obstinate"]
    assert cards["obstinate"]["formed_from"] == ""
    assert set(cards["obstinate"]) == set(config.CARD_FIELDS)


def test_parse_word_cards_with_prose_and_fence():
    text = 'Sure! Here you go:\n```json\n[{"word": "terse", "definition": "brief\\n  and   curt"}]\n```\nEnjoy.'
    assert vocab.parse_word_cards(text)["terse"]["definition"] == "brief and curt"


def test_parse_word_cards_salvages_a_broken_array():
    text = '[{"word": "a1", "definition": "ok"} {"word": "b2", "definition": "fine"}, {"word": "c3", "defin'
    assert set(vocab.parse_word_cards(text)) == {"a1", "b2"}


def test_parse_word_cards_drops_incomplete_and_odd_items():
    text = (
        '[{"word": "x1", "definition": ""}, "string", 3, {"definition": "no word"}, {"word": "ok", "definition": "d"}]'
    )
    assert list(vocab.parse_word_cards(text)) == ["ok"]
    assert vocab.parse_word_cards("no json at all") == {}
    assert vocab.parse_word_cards('{"word": "single", "definition": "object"}') == {
        "single": {"word": "single", "definition": "object", "translation": "", "formed_from": "", "sentence": ""}
    }


def test_nlp_text_rejoins_broken_words():
    assert vocab.nlp_text("smok\xad\ning and consid-\nerable") == "smoking and considerable"
    assert vocab.nlp_text("well-known") == "well-known"
    assert vocab.nlp_text("New-\nYork") == "New-\nYork"  # capitals: probably a real hyphen


def test_find_vocabulary_merges_and_filters():
    chapter1 = {
        "obstinate": [3, 0, 2.0, "He was obstinate.", "obstinate"],
        "frodo": [4, 4, 1.0, "", ""],  # a name
        "house": [9, 0, 5.5, "", ""],  # too common
        "xqzt": [2, 0, 0.1, "", ""],  # noise
    }
    chapter2 = {"obstinate": [1, 0, 2.0, "", ""], "ephemeral": [4, 0, 2.5, "So ephemeral.", "ephemeral"]}
    words = vocab.find_vocabulary([chapter1, chapter2])
    assert [w["word"] for w in words] == ["obstinate", "ephemeral"]  # tie on count: rarer first
    assert words[0]["count"] == 4 and words[0]["quote"] == "He was obstinate."
    assert vocab.find_vocabulary([chapter1, chapter2], min_count=5) == []
    assert [w["word"] for w in vocab.find_vocabulary([chapter1], zipf_max=6)] == ["house", "obstinate"]


def _card(**extra):
    card = {
        "word": "obstinate",
        "definition": "stubborn <adj>",
        "translation": "упрямый",
        "formed_from": "",
        "sentence": "",
        "zipf": 2.0,
        "quote": "He was obstinate & proud.",
        "form": "obstinate",
    }
    card.update(extra)
    return card


def test_word_card_back():
    back = vocab.word_card_back(_card(), "ru")
    assert "<b>Translation (RU):</b> упрямый" in back
    assert "stubborn &lt;adj&gt;" in back
    assert "<i>He was <b>obstinate</b> &amp; proud.</i>" in back
    assert "Formed from" not in back  # empty fields are left out
    assert "<b>Importance (1–10):</b> 3" in back
    assert "Synonyms (EN)" in vocab.word_card_back(_card(), "en")


def test_build_words_csv():
    rows = list(csv.reader(io.StringIO(vocab.build_words_csv({"cards": [_card()], "language": "kk"})), delimiter=";"))
    assert rows[0][0] == "obstinate" and "Translation (KK)" in rows[0][1]


def test_save_vocabulary(tmp_path, monkeypatch):
    monkeypatch.setattr(vocab, "RESULTS_DIR", tmp_path)
    path = vocab.save_vocabulary(
        {"cards": [_card()], "language": "en", "book_title": "B/ook", "model": "m", "started": "s"}
    )
    assert path.parent == tmp_path and path.name == "B ook words (m, s).csv"


@pytest.mark.slow
def test_count_words_with_spacy():
    stats = vocab.count_words("The obstinate mules refused to move. Frodo laughed at the obstinate mule.")
    uses, as_name, zipf, quote, form = stats["obstinate"]
    assert uses == 2 and as_name == 0 and 0 < zipf < 4
    assert quote == "The obstinate mules refused to move."
    assert stats["mule"][0] == 2  # "mules" counted under its lemma
    assert stats["frodo"][1] == stats["frodo"][0]  # used as a name
    assert "the" not in stats  # stop word
