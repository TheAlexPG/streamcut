import numpy as np
import pytest

from streamcut import analyze, signals, tracks, vault
from streamcut.config import StreamDir
from streamcut.llm import LLMError, extract_json
from streamcut.transcribe import judge, split_on_pauses


def word(text, start, end):
    return {"w": text, "start": start, "end": end, "p": 0.9}


def test_phrases_split_on_long_pause():
    words = [word("під", 32.9, 33.2), word("музичку", 34.1, 34.6), word("ми", 44.8, 45.0), word("хотіли", 45.0, 45.3)]
    phrases = split_on_pauses(words)
    assert [[w["w"] for w in p] for p in phrases] == [["під", "музичку"], ["ми", "хотіли"]]


LINES = [
    {"id": "s0000", "start": 10.0, "end": 14.0, "kind": "speech", "text": "О, дивись, це ж Люсія їде"},
    {"id": "v0000", "start": 20.0, "end": 40.0, "at": 30.0, "kind": "visual", "activity": "геймплей",
     "text": "Жінка за кермом | у кадрі: Люсія, червона машина"},
    {"id": "s0001", "start": 50.0, "end": 55.0, "kind": "speech", "text": "Я Люсію не чіпав, чесно"},
    {"id": "s0002", "start": 300.0, "end": 304.0, "kind": "speech", "text": "А тепер про гонки"},
    {"id": None, "start": 50.0, "end": 60.0, "kind": "signal", "text": "голос гучніший"},
]


def test_ids_resolve_to_padded_times_and_reject_unknown():
    index = analyze.TimeIndex(LINES, duration=305.0)
    assert index.resolve("s0000", "s0001") == (9.8, 55.4)
    assert index.resolve("s0001", "s0000") == (9.8, 55.4)  # swapped order is tolerated
    assert index.resolve(" S0002 ", None) == (299.8, 304.4)
    assert index.resolve("s9999", "s0001") is None  # an ID the model made up
    assert index.resolve("s0000", "12:30") is None  # a timecode instead of an ID


def test_entity_found_in_speech_and_frames_despite_word_endings():
    found = analyze.find_appearances(["Люсія"], LINES)
    assert len(found) == 1  # three nearby hits merge into one range
    assert (found[0]["start"], found[0]["end"]) == (10.0, 55.0)
    assert found[0]["sources"] == ["кадр", "мова"]
    assert analyze.find_appearances(["Джейсон"], LINES) == []


def test_score_stays_in_range_and_signals_add_to_it():
    quiet = {"loud_z": 0.0, "chat_z": 0.0, "chat": 0}
    loud = {"loud_z": 4.0, "chat_z": 3.0, "chat": 9}
    scores = {"hook": 7, "emotion": 8, "payoff": 6, "standalone": 7}
    assert analyze.final_score(scores, quiet) == 56
    assert analyze.final_score(scores, loud) > analyze.final_score(scores, quiet)
    # an out-of-range 99 is clamped to 10: 100 * 0.8 + 9 (loudness) + 6 (chat)
    assert analyze.final_score({"hook": 99, "emotion": 10, "payoff": 10, "standalone": 10}, loud) == 95
    assert analyze.final_score({}, quiet) == 0


def test_log_is_cut_into_parts_within_budget():
    lines = [{"id": f"s{i:04d}", "start": i, "end": i + 1, "kind": "speech", "text": "x" * 60} for i in range(50)]
    parts = analyze.chunk(lines, budget=1000)
    assert sum(len(p) for p in parts) == 50 and len(parts) == 5


def test_chat_is_shifted_back_by_reaction_lag():
    messages = [{"t": 25.0, "emotes": 2}, {"t": 26.0, "emotes": 0}, {"t": 3.0, "emotes": 0}]
    msgs, emotes = signals.chat_bins(messages, duration=40.0)
    assert list(msgs) == [0, 2, 0, 0]  # 25 s minus 10 s lag lands in the 10-20 s bin; 3 s falls before the start
    assert list(emotes) == [0, 2, 0, 0]


def test_robust_z_flags_the_outlier_only():
    z = signals.robust_z(np.array([-30.0, -31, -29, -30, -30, -10]))
    assert z[-1] > 5 and abs(z[0]) < 1


def metric(index, level, speech, contrast, silent=0.1, sum_fit=None):
    return {"index": index, "level_db": level, "speech_share": speech, "speech_contrast_db": contrast,
            "silent_share": silent, "sum_fit": sum_fit}


def test_single_track_is_both_voice_and_mix():
    roles, notes = tracks.propose_roles([metric(0, -20, 0.5, 6.0)], np.eye(1))
    assert roles == {"speech": 0, "mix": 0, "game": None}
    assert "окремого мікрофона немає" in notes[0]


def test_obs_style_tracks_get_roles():
    # 0 = full mix, 1 = bare microphone, 2 = game sound, 3 = unused
    metrics = [metric(0, -18, 0.45, 5.0, sum_fit=0.97), metric(1, -24, 0.40, 38.0, silent=0.5, sum_fit=0.6),
               metric(2, -20, 0.02, None, sum_fit=0.7), metric(3, -91, 0.0, None, silent=1.0)]
    corr = np.array([[1, .7, .8, 0], [.7, 1, .05, 0], [.8, .05, 1, 0], [0, 0, 0, 1]])
    roles, notes = tracks.propose_roles(metrics, corr)
    assert roles == {"speech": 1, "mix": 0, "game": 2}
    assert any("Доріжка 3: тиша" in n for n in notes)


def test_separate_mic_and_game_without_a_mix_track():
    metrics = [metric(0, -24, 0.40, 38.0, silent=0.5, sum_fit=0.05), metric(1, -20, 0.02, None, sum_fit=0.05)]
    roles, notes = tracks.propose_roles(metrics, np.array([[1, .05], [.05, 1]]))
    assert roles == {"speech": 0, "mix": None, "game": 1}
    assert any("доріжки треба буде зводити" in n for n in notes)


def test_json_is_pulled_out_of_a_chatty_reply():
    assert extract_json('Ось результат:\n```json\n{"a": [1, 2]}\n```\nГотово') == {"a": [1, 2]}
    assert extract_json('<think>hmm</think>{"a": 1}') == {"a": 1}
    with pytest.raises(LLMError):
        extract_json("вибач, не можу")


def test_own_text_survives_regeneration():
    body = f"# Назва\n\nмоє зверху\n\n{vault.AUTO_START}\nстаре\n{vault.AUTO_END}\n\n## Нотатки\n\nмоє знизу\n"
    updated = vault.replace_auto(body, "нове")
    assert "старе" not in updated and "нове" in updated
    assert "моє зверху" in updated and "моє знизу" in updated
    assert vault.manual_text(updated) == "# Назва\n\nмоє зверху\n\n\n\n## Нотатки\n\nмоє знизу"


def make_stream(root, name):
    stream = StreamDir(root / "Стріми" / name).ensure()
    stream.write("stream.json", {"title": name, "date": "2026-11-22", "channel": "test", "game": "GTA 6", "duration": 600.0})
    stream.write("transcript.json", {"segments": [{"id": "s0000", "start": 10.0, "end": 14.0, "text": "це ж Люсія", "words": []}]})
    moment = {"id": "M01", "title": "Люсія тікає", "kind": "смішне", "start": 9.8, "end": 55.4, "duration": 45.6,
              "why": "смішно", "hook": "О, дивись", "quote": None, "entities": ["Люсія"],
              "scores": {"hook": 7, "emotion": 7, "payoff": 7, "standalone": 7},
              "signals": {"loud_z": 2.0, "chat_z": 0.0, "chat": 0}, "score": 59}
    stream.write("analysis.json", {
        "summary": "Тест.", "game": "GTA 6", "chapters": [], "arc": [], "moments": [moment], "rejected": [],
        "entities": [{"name": "Люсія", "type": "персонаж", "aliases": ["Lucia"], "description": "Героїня гри.",
                      "appearances": [{"start": 10.0, "end": 55.0, "sources": ["мова"], "ids": ["s0000"]}]}],
        "ideas": [{"title": "Усе про Люсію", "format": "кліп", "pitch": "п", "hook": "г", "seconds": 45.6, "parts": [],
                   "clips": [{"start": 9.8, "end": 55.4, "moment": "M01", "note": ""}]}],
        "streamer_notes": {"catchphrases": [{"text": "та ну", "at": 12.0}], "humor": None, "habits": [], "running_jokes": []},
    })
    return stream


def test_checkbox_decides_whether_a_stream_joins_the_base(tmp_path):
    stream = make_stream(tmp_path, "2026-11-22 Тест")
    other = make_stream(tmp_path, "2026-11-23 Інший")
    character = tmp_path / "Персонажі" / "Люсія.md"

    report = vault.sync(tmp_path)
    assert report["in_base"] == [] and not character.exists()
    note = stream.note.read_text(encoding="utf-8")
    assert "в_базі: false" in note and "[[Люсія]]" not in note and "Люсія" in note

    vault.set_in_base(stream, True)
    report = vault.sync(tmp_path)
    assert report["in_base"] == ["2026-11-22 Тест"] and report["standalone"] == ["2026-11-23 Інший"]
    assert "[[Люсія]]" in stream.note.read_text(encoding="utf-8")
    assert "[[Люсія]]" not in other.note.read_text(encoding="utf-8")
    linked = character.read_text(encoding="utf-8")
    assert "2026-11-22 Тест" in linked and "2026-11-23 Інший" not in linked and "Lucia" in linked
    assert "та ну" in (tmp_path / "Стрімер.md").read_text(encoding="utf-8")

    character.write_text(character.read_text(encoding="utf-8") + "\nмоя примітка про Люсію\n", encoding="utf-8")
    vault.set_in_base(stream, False)
    vault.sync(tmp_path)
    unlinked = character.read_text(encoding="utf-8")
    assert "2026-11-22 Тест" not in unlinked and "моя примітка про Люсію" in unlinked
    assert "[[Люсія]]" not in stream.note.read_text(encoding="utf-8")


def test_find_returns_moments_first_and_respects_the_base(tmp_path):
    stream = make_stream(tmp_path, "2026-11-22 Тест")
    vault.sync(tmp_path)
    assert vault.find(tmp_path, "Люсія") == []  # standalone streams are not searched by default
    hits = vault.find(tmp_path, "Люсію", include_standalone=True)
    assert [h["kind"] for h in hits] == ["момент", "поява", "репліка"]
    assert hits[1]["text"].endswith("моменти: M01")
    vault.set_in_base(stream, True)
    assert len(vault.find(tmp_path, "lucia")) == 1  # alias finds the appearance


def test_invented_and_repeated_phrases_are_dropped_and_shaky_ones_flagged():
    assert judge("Дякую за перегляд!", -0.2, 0.1, None) == "drop"       # stock phrase over music
    assert judge("Доброго дня!", -0.3, 0.1, "Доброго дня!") == "drop"   # the model looping
    assert judge("Ти маєш зробити щось таке", -0.58, 0.74, None) == "drop"  # probably not speech at all
    assert judge("Немо Крекерс", -0.80, 0.41, None) == "uncertain"
    assert judge("Вау, яка тачка", -0.37, 0.31, None) == "ok"


def test_only_the_voice_counts_as_loudness():
    rate = 16000
    samples = np.concatenate([np.full(10 * rate, 0.5), np.full(10 * rate, 0.05), np.full(10 * rate, 0.2)]).astype(np.float32)
    words = [{"start": 12.0, "end": 15.0}, {"start": 22.0, "end": 26.0}]
    loud = signals.loudness_bins(samples, 30.0, words)
    assert np.isnan(loud[0])  # loud game sound, nobody talking: not a voice peak
    assert loud[2] > loud[1]
    assert list(signals.voice_z(loud)) == [0.0, 0.0, 0.0]  # too few speech bins to call anything unusual


def test_recording_inside_the_stream_folder_is_stored_relative(tmp_path):
    stream = StreamDir(tmp_path / "Стріми" / "x").ensure()
    inside = stream.data / "source.mp4"
    assert stream.portable(inside) == "data/source.mp4"
    stream.write("stream.json", {"source": "data/source.mp4"})
    assert stream.source() == inside.resolve()
    outside = tmp_path / "obs" / "raw.mkv"
    assert stream.portable(outside) == str(outside.resolve())


def test_cut_from_a_frame_line_is_pulled_to_the_phrases():
    lines = [
        {"id": "v0000", "start": 420.0, "end": 440.0, "at": 430.0, "kind": "visual", "activity": "геймплей", "text": "гонка"},
        {"id": "s0000", "start": 432.0, "end": 436.0, "kind": "speech", "text": "ми просто пролюбили свої гроші"},
        {"id": "v0001", "start": 480.0, "end": 500.0, "at": 490.0, "kind": "visual", "activity": "геймплей", "text": "кювет"},
        {"id": "s0001", "start": 497.0, "end": 503.0, "kind": "speech", "text": "та бляха, ну ладно"},
        {"id": "v0002", "start": 600.0, "end": 620.0, "at": 610.0, "kind": "visual", "activity": "геймплей", "text": "тиша"},
    ]
    index = analyze.TimeIndex(lines, duration=700.0)
    assert index.resolve("v0000", "v0001") == (419.8, 500.4)  # chapters keep the frame grid
    # start moves up to just before the first phrase; the last phrase is not cut in half
    assert index.resolve("v0000", "v0001", tighten=True) == (430.3, 503.4)
    assert index.resolve("v0002", "v0002", tighten=True) == (599.8, 620.4)  # nobody speaks: left alone


def test_overlapping_pieces_of_one_idea_merge():
    clips = [{"start": 420.0, "end": 500.0, "moment": "M02", "note": "фейл"},
             {"start": 420.0, "end": 520.0, "moment": None, "note": "старт і перевертання"},
             {"start": 700.0, "end": 740.0, "moment": "M04", "note": ""}]
    merged = analyze.merge_clips(clips)
    assert [(c["start"], c["end"], c["moment"]) for c in merged] == [(420.0, 520.0, "M02"), (700.0, 740.0, "M04")]


def test_viewer_is_found_through_chat():
    lines = LINES + [{"id": None, "start": 70.0, "end": 70.0, "kind": "chat", "text": "PapaGelu: ставки робим?"}]
    assert analyze.find_appearances(["PapaGelu"], lines) == [{"start": 70.0, "end": 70.0, "sources": ["чат"], "ids": []}]


def test_alias_added_by_hand_in_the_note_is_searchable(tmp_path):
    stream = make_stream(tmp_path, "2026-11-22 Тест")
    vault.set_in_base(stream, True)
    vault.sync(tmp_path)
    assert [h["kind"] for h in vault.find(tmp_path, "героїня")] == []
    note = tmp_path / "Персонажі" / "Люсія.md"
    front, body = vault.read_note(note)
    front["aliases"] = [*front["aliases"], "героїня"]
    note.write_text(vault.join_note(front, body), encoding="utf-8")
    assert [h["kind"] for h in vault.find(tmp_path, "героїня")] == ["поява"]
    vault.sync(tmp_path)  # a sync must not wipe the hand-written alias
    assert "героїня" in vault.read_note(note)[0]["aliases"]
