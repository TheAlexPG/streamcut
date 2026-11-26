import numpy as np
import pytest

from streamcut import analyze, clip, signals, tracks, vault, visual
from streamcut.config import StreamDir
from streamcut.llm import LLMError, extract_json
from streamcut.transcribe import judge, release, split_on_pauses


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


def make_stream(root, name, game="GTA 6"):
    stream = StreamDir(root / "Стріми" / name).ensure()
    stream.write("stream.json", {"title": name, "date": name[:10], "channel": "test", "game": game, "duration": 600.0})
    stream.write("transcript.json", {"segments": [{"id": "s0000", "start": 10.0, "end": 14.0, "text": "це ж Люсія", "words": []}]})
    stream.write("chat.json", [{"t": 20.0, "user": "PapaGelu", "text": "ставки робим?", "emotes": 0},
                               {"t": 30.0, "user": "PapaGelu", "text": "ахах", "emotes": 0}])
    moment = {"id": "M01", "title": "Люсія тікає", "kind": "смішне", "start": 9.8, "end": 55.4, "duration": 45.6,
              "why": "смішно", "hook": "О, дивись", "quote": None, "entities": ["Люсія", "Заправка"],
              "scores": {"hook": 7, "emotion": 7, "payoff": 7, "standalone": 7},
              "signals": {"loud_z": 2.0, "chat_z": 0.0, "chat": 0}, "score": 59}
    spot = [{"start": 10.0, "end": 55.0, "sources": ["мова"], "ids": ["s0000"]}]
    stream.write("analysis.json", {
        "headline": "Люсія тікає від копів", "summary": "Тест.", "game": game, "chapters": [], "arc": [],
        "moments": [moment], "rejected": [],
        "entities": [{"name": "Люсія", "type": "персонаж", "aliases": ["Lucia"], "description": "Героїня гри.", "appearances": spot},
                     {"name": "Заправка", "type": "прикол", "aliases": [], "description": "Жарт про бензин.", "appearances": spot},
                     {"name": "PapaGelu", "type": "глядач", "aliases": [], "description": "Глядач.", "appearances": []}],
        "ideas": [{"title": "Усе про Люсію", "format": "кліп", "pitch": "п", "hook": "г", "seconds": 45.6, "parts": [],
                   "clips": [{"start": 9.8, "end": 55.4, "moment": "M01", "note": ""}]}],
        "streamer_notes": {"catchphrases": [{"text": "та ну", "at": 12.0}], "humor": None, "habits": [], "running_jokes": []},
    })
    return stream


def text_of(path):
    return path.read_text(encoding="utf-8")


def test_stream_note_is_named_after_the_stream_and_keeps_its_checkbox(tmp_path):
    stream = make_stream(tmp_path, "2026-11-22 сирий запис")
    vault.sync(tmp_path)
    assert stream.note.name == "2026-11-22 Люсія тікає від копів.md"
    vault.set_in_base(stream, True)
    meta = stream.read("stream.json")
    stream.write("stream.json", {**meta, "headline": "Втеча на пікапі"})  # the owner renames it by hand
    vault.sync(tmp_path)
    assert stream.note.name == "2026-11-22 Втеча на пікапі.md"
    assert len(list(stream.path.glob("*.md"))) == 4  # the note and its three sections; the old name is gone
    assert "в_базі: true" in text_of(stream.note)


def test_checkbox_decides_whether_a_stream_joins_the_base(tmp_path):
    stream = make_stream(tmp_path, "2026-11-22 Тест")
    other = make_stream(tmp_path, "2026-11-23 Інший")
    character = tmp_path / "Ігри" / "GTA 6" / "Персонажі" / "Люсія.md"
    in_game = stream.path / "У грі.md"

    report = vault.sync(tmp_path)
    assert report["in_base"] == [] and not character.exists() and not (tmp_path / "Ігри").exists()
    assert "[[" not in text_of(in_game) and "Люсія" in text_of(in_game)  # standalone: names, no links out

    vault.set_in_base(stream, True)
    report = vault.sync(tmp_path)
    assert report["in_base"] == ["2026-11-22 Тест"] and report["standalone"] == ["2026-11-23 Інший"]
    assert "[[Ігри/GTA 6/Персонажі/Люсія|Люсія]]" in text_of(in_game)
    assert "[[" not in text_of(other.path / "У грі.md")
    linked = text_of(character)
    assert "2026-11-22" in linked and "2026-11-23" not in linked and "Lucia" in linked
    assert "та ну" in text_of(tmp_path / "Стрімер.md")

    character.write_text(text_of(character) + "\nмоя примітка про Люсію\n", encoding="utf-8")
    vault.set_in_base(stream, False)
    vault.sync(tmp_path)
    assert "2026-11-22" not in text_of(character) and "моя примітка про Люсію" in text_of(character)
    assert "[[" not in text_of(in_game)


def test_graph_is_a_tree_of_sections_not_a_star(tmp_path):
    stream = make_stream(tmp_path, "2026-11-22 Тест")
    vault.set_in_base(stream, True)
    vault.sync(tmp_path)
    note = text_of(stream.note)
    # the stream points at its sections and its game, never at single characters, viewers or moments
    assert "/Моменти/Моменти|Моменти]]" in note and "/Глядачі|Глядачі]]" in note
    assert "[[Ігри/GTA 6/GTA 6|GTA 6]]" in note
    assert "Персонажі/Люсія" not in note and "Глядачі/PapaGelu" not in note and "Моменти/M01" not in note
    # a character belongs to its game: character -> game, game -> its characters section -> character
    assert "гра: '[[Ігри/GTA 6/GTA 6|GTA 6]]'" in text_of(tmp_path / "Ігри/GTA 6/Персонажі/Люсія.md")
    assert "[[Ігри/GTA 6/Персонажі/Люсія|Люсія]]" in text_of(tmp_path / "Ігри/GTA 6/Персонажі/Персонажі.md")
    assert "Ігри/GTA 6/Персонажі/Персонажі|Персонажі]]" in text_of(tmp_path / "Ігри/GTA 6/GTA 6.md")
    # viewers come from the chat log and hang off two roots: the stream's own list and the channel's
    assert "[[Глядачі/PapaGelu|PapaGelu]] — 2 повідомл." in text_of(stream.path / "Глядачі.md")
    assert "[[Глядачі/PapaGelu|PapaGelu]]" in text_of(tmp_path / "Глядачі/Глядачі каналу.md")
    assert not (tmp_path / "Персонажі").exists()  # nothing game-scoped lives at the top level
    # a running joke belongs to the channel, and the profile is the root of everything
    assert "[[Приколи/Заправка|Заправка]]" in text_of(tmp_path / "Приколи/Приколи.md")
    profile = text_of(tmp_path / "Стрімер.md")
    assert all(root in profile for root in ("[[Стріми/Стріми|", "[[Ігри/Ігри|", "[[Глядачі/Глядачі каналу|", "[[Приколи/Приколи|"))


def test_same_name_in_two_games_stays_two_notes(tmp_path):
    for name, game in (("2026-11-22 Перший", "GTA 6"), ("2026-11-23 Другий", "Stalker")):
        vault.set_in_base(make_stream(tmp_path, name, game), False)
    vault.sync(tmp_path)
    for stream in vault.all_streams(tmp_path):
        vault.set_in_base(stream, True)
    vault.sync(tmp_path)
    assert (tmp_path / "Ігри/GTA 6/Персонажі/Люсія.md").exists() and (tmp_path / "Ігри/Stalker/Персонажі/Люсія.md").exists()
    assert [e["name"] for e in vault.known_entities(tmp_path, "Stalker") if e["type"] == "персонаж"] == ["Люсія"]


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
    vault.sync(tmp_path)
    vault.set_in_base(stream, True)
    vault.sync(tmp_path)
    assert [h["kind"] for h in vault.find(tmp_path, "героїня")] == []
    note = tmp_path / "Ігри" / "GTA 6" / "Персонажі" / "Люсія.md"
    front, body = vault.read_note(note)
    front["aliases"] = [*front["aliases"], "героїня"]
    note.write_text(vault.join_note(front, body), encoding="utf-8")
    assert [h["kind"] for h in vault.find(tmp_path, "героїня")] == ["поява"]
    vault.sync(tmp_path)  # a sync must not wipe the hand-written alias
    assert "героїня" in vault.read_note(note)[0]["aliases"]


def test_nick_misread_from_the_chat_overlay_is_not_a_character():
    assert analyze.looks_like_viewer("ParaGelli", {"PapaGelu", "Honey_BunUA"})
    assert analyze.looks_like_viewer("papagelu", {"PapaGelu"})
    assert not analyze.looks_like_viewer("Lucia", {"PapaGelu", "Honey_BunUA"})


def cap(text, start, end, seg="s0000", scream=False):
    return {"seg": seg, "text": text, "start": start, "end": end, "doubt": False, "scream": scream}


def test_caption_groups_are_short_and_never_cross_a_phrase():
    words = [cap("та", 14.4, 14.6, "s1"), cap("бляха", 14.9, 15.4, "s1"), cap("та", 15.6, 15.8, "s2"),
             cap("бля", 17.6, 17.9, "s2"), cap("ААААА", 30.3, 31.3, "s3", scream=True), cap("ну", 31.4, 31.6, "s3")]
    groups = clip.group_words(words, duration=40.0)
    assert [[w["text"] for w in g["words"]] for g in groups] == [["та", "бляха"], ["та"], ["бля"], ["ААААА"], ["ну"]]
    assert all(a["end"] <= b["start"] + 0.06 for a, b in zip(groups, groups[1:]))  # one group on screen at a time


def test_scream_is_shortened_and_words_are_rebased_to_the_clip():
    segments = [{"id": "s0031", "uncertain": False, "words": [
        {"w": "А" * 42, "start": 502.5, "end": 503.6, "p": 0.9}, {"w": "ладно", "start": 600.0, "end": 600.4, "p": 0.9}]}]
    words = clip.caption_words(segments, start=472.0, end=512.0)
    assert [(w["text"], w["start"], w["scream"]) for w in words] == [("ААААА", 30.5, True)]


def test_game_window_avoids_the_facecam_overlay(tmp_path):
    class S:
        vault = tmp_path
    (tmp_path / "Стрімер.md").write_text("---\nвебка: {x: 18, y: 530, w: 448, h: 250}\n---\n", encoding="utf-8")
    layout = clip.read_layout(S, 1920, 1080)
    assert layout["cam_h"] == 603 and layout["game"]["w"] == 886
    assert layout["game"]["x"] >= 18 + 448  # the picture-in-picture box is not repeated in the game pane
    (tmp_path / "Стрімер.md").write_text("---\nтип: стрімер\n---\n", encoding="utf-8")
    assert clip.read_layout(S, 1920, 1080)["cam"] is None  # no facecam known: a game-only clip


def test_sections_have_plain_names_and_old_dated_ones_are_renamed(tmp_path):
    stream = make_stream(tmp_path, "2026-11-22 Тест")
    vault.set_in_base(stream, True)
    vault.sync(tmp_path)
    names = sorted(p.name for p in stream.path.rglob("*.md") if vault.read_note(p)[0].get("тип") == "розділ")
    assert names == ["Глядачі.md", "Моменти.md", "Теми.md", "У грі.md"]
    # a vault made before the rename: the dated note is moved, not left behind as a duplicate
    plain, dated = stream.path / "У грі.md", stream.path / "У грі 2026-11-22.md"
    plain.write_text(text_of(plain).replace("# У грі", "# У грі 2026-11-22") + "моя примітка", encoding="utf-8")
    plain.rename(dated)
    vault.sync(tmp_path)
    assert not dated.exists() and "моя примітка" in text_of(plain) and text_of(plain).splitlines().count("# У грі") == 1


def test_speech_model_is_unloaded_and_an_old_runtime_is_not_fatal(capsys):
    class Engine:
        loaded = True

        def unload_model(self):
            self.loaded = False

    class Model:
        model = Engine()

    release(Model)
    assert Model.model.loaded is False

    class Old:  # a runtime that cannot unload: recognition must still finish
        model = object()

    release(Old)
    assert "не вдалося вивантажити" in capsys.readouterr().err


def quiet_signals(bins, loud_at=()):
    return {"bin_seconds": 10.0, "chat_lag_seconds": 10.0,
            "bins": [{"t": i * 10.0, "loud_z": 3.0 if i in loud_at else 0.0} for i in range(bins)]}


def test_frames_are_a_sparse_grid_plus_dense_looks_where_something_happened():
    chat = [{"t": 1235.0}, {"t": 1238.0}, {"t": 2400.0}]  # two messages about one event, one about another
    frames = visual.plan(3600.0, quiet_signals(360, loud_at={60}), chat, sparse=180, dense=8, budget=60)
    grid = [f["t"] for f in frames if f["reason"] == "сітка"]
    assert len(grid) == 20 and grid[0] == 90.0 and grid[1] - grid[0] == 180.0
    for moment, why in ((1225.0, "чат"), (600.0, "голос"), (2390.0, "чат")):  # chat points 10 s back: reaction lag
        near = [f for f in frames if abs(f["t"] - moment) <= 20 and f["reason"] == why]
        assert len(near) >= 3, (moment, why)
    assert len(frames) <= 60 and [f["t"] for f in frames] == sorted(f["t"] for f in frames)


def test_budget_goes_to_the_hottest_windows_first():
    chat = [{"t": 500.0 + n} for n in range(6)] + [{"t": 3000.0}]  # a busy moment and a lone message
    frames = visual.plan(3600.0, quiet_signals(360), chat, sparse=600, dense=8, budget=12)
    dense = [f["t"] for f in frames if f["reason"] != "сітка"]
    assert dense and all(450 <= t <= 530 for t in dense)  # the lone message did not fit, the busy moment did
    assert len(frames) <= 12


def test_without_signals_the_plan_is_just_the_grid():
    frames = visual.plan(1000.0, None, None, sparse=100, dense=8, budget=40)
    assert [f["reason"] for f in frames] == ["сітка"] * 10


def test_unchanged_frames_are_not_looked_at_twice():
    menu, road = np.full(576, 40.0, dtype=np.float32), np.full(576, 120.0, dtype=np.float32)
    drift = [np.full(576, 40.0 + 3 * n, dtype=np.float32) for n in range(4)]  # each step small, the sum is not
    assert visual.mark_repeats([menu, menu + 1, menu + 2, road, road]) == [None, 0, 0, None, 3]
    assert visual.mark_repeats(drift) == [None, 0, None, 2]  # judged against the last frame really looked at


def test_each_frame_stands_for_its_surroundings_but_not_for_minutes():
    assert visual.spans([90.0, 270.0, 274.0, 278.0], 400.0) == [(60.0, 120.0), (240.0, 272.0), (272.0, 276.0), (276.0, 308.0)]


def test_repeated_frame_extends_the_earlier_line_in_the_log(tmp_path):
    stream = StreamDir(tmp_path / "s").ensure()
    stream.write("stream.json", {"duration": 600.0})
    stream.write("transcript.json", {"segments": []})
    stream.write("visual.json", {"frames": [
        {"id": "v0000", "t": 100.0, "span": [70.0, 130.0], "scene": "меню паузи", "activity": "меню"},
        {"id": "v0001", "t": 280.0, "span": [250.0, 310.0], "scene": "меню паузи", "activity": "меню", "same_as": 100.0},
        {"id": "v0002", "t": 460.0, "span": [430.0, 490.0], "scene": "гонка", "activity": "геймплей"}]})
    lines = analyze.build_lines(stream)
    assert [(l["id"], l["start"], l["end"]) for l in lines] == [("v0000", 70.0, 310.0), ("v0002", 430.0, 490.0)]


def test_places_named_by_the_text_pass_are_looked_at_before_chat_spots():
    chat = [{"t": 3000.0 + n} for n in range(6)]  # a busy chat moment
    text = [{"start": 1000.0, "end": 1030.0, "heat": 5}, {"start": 2000.0, "end": 2010.0, "heat": 2}]
    frames = visual.plan(3600.0, quiet_signals(360), chat, sparse=600, dense=8, budget=6 + 5 + 3, candidates=text)
    by_text = [f["t"] for f in frames if f["reason"] == "текст"]
    assert [t for t in by_text if 990 <= t <= 1040] == [996.0, 1005.5, 1015.0, 1024.5, 1034.0]  # lead-in to tail
    assert len([t for t in by_text if 1990 <= t <= 2020]) == 3  # a short place still gets three looks
    assert not [f for f in frames if f["reason"] == "чат"]  # the budget ran out before the chat spot


def test_text_only_log_has_no_frame_lines(tmp_path):
    stream = StreamDir(tmp_path / "s").ensure()
    stream.write("stream.json", {"duration": 600.0})
    stream.write("transcript.json", {"segments": [{"id": "s0000", "start": 10.0, "end": 12.0, "text": "та ну"}]})
    stream.write("visual.json", {"step": 20, "frames": [{"id": "v0000", "t": 10.0, "scene": "гонка"}]})
    assert [l["kind"] for l in analyze.build_lines(stream)] == ["visual", "speech"]
    assert [l["kind"] for l in analyze.build_lines(stream, with_visual=False)] == ["speech"]


def test_a_finished_pass_is_not_asked_again_after_a_failure(tmp_path):
    class Model:
        calls = 0

        def chat_json(self, model, messages, **options):
            Model.calls += 1
            return {"n": Model.calls}

    class S:
        text_model = "m"

    cache = tmp_path / "llm_cache"
    first = analyze._ask(Model(), S, "частина 1", "тест", cache)
    again = analyze._ask(Model(), S, "частина 1", "тест", cache)  # the rerun after a crash
    other = analyze._ask(Model(), S, "частина 2", "тест", cache)
    assert (first, again, other, Model.calls) == ({"n": 1}, {"n": 1}, {"n": 2}, 2)
    analyze._forget(cache)
    assert not cache.exists()  # a completed stage leaves nothing behind: the next run is fresh


def test_blank_answer_is_asked_again_and_a_cut_one_gets_more_room(monkeypatch):
    from streamcut.llm import LLM

    replies = [{"finish_reason": "stop", "content": ""}, {"finish_reason": "length", "content": ""},
               {"finish_reason": "stop", "content": "готово"}]
    seen = []

    def fake_complete(self, payload, timeout):
        seen.append(payload["max_tokens"])
        r = replies[len(seen) - 1]
        return r["finish_reason"], r["content"], ""

    monkeypatch.setattr(LLM, "_complete", fake_complete)
    llm = LLM.__new__(LLM)
    assert llm.chat("m", [], max_tokens=1000) == "готово"
    assert seen == [1000, 1000, 2000]


def _scripted(monkeypatch, replies):
    """A model server that answers from a script; records (effort, max_tokens) of every request."""
    from streamcut.llm import LLM

    seen = []

    def fake_complete(self, payload, timeout):
        seen.append((payload["reasoning_effort"], payload["max_tokens"]))
        temperatures.append(payload["temperature"])
        return replies[len(seen) - 1]

    monkeypatch.setattr(LLM, "_complete", fake_complete)
    return LLM.__new__(LLM), seen


temperatures: list[float] = []


def test_thinking_in_circles_gets_less_thinking_not_more_room(monkeypatch):
    stuck = "Розбираю журнал по порядку. " * 30 + "Also «Дякую». Also «Так». Also «Ні». Also «Бляха». Also «Окей». " * 20
    llm, seen = _scripted(monkeypatch, [("length", "", stuck), ("stop", "готово", "коротко")])
    temperatures.clear()
    assert llm.chat("m", [], effort="medium", max_tokens=16000, temperature=0.2) == "готово"
    assert seen == [("medium", 16000), ("low", 16000)]
    assert temperatures == [0.2, 0.7]  # and a livelier temperature: a cold one is what gets it stuck


def test_stuck_at_the_lowest_level_is_asked_again_warmer(monkeypatch):
    stuck = "Maybe intended: «поріши йому найскотніше» = «поріши йому найскотніше»? Hmm.\n" * 40
    llm, seen = _scripted(monkeypatch, [("length", "", stuck), ("stop", "готово", "")])
    temperatures.clear()
    assert llm.chat("m", [], effort="minimal", max_tokens=6000, temperature=0.2) == "готово"
    assert (seen, temperatures) == ([("minimal", 6000), ("minimal", 6000)], [0.2, 0.7])


def test_long_honest_thinking_gets_more_room_until_there_is_none_left(monkeypatch):
    honest = " ".join(f"пункт {n}: щось своє" for n in range(400))
    llm, seen = _scripted(monkeypatch, [("length", "", honest), ("length", "", honest), ("stop", "готово", "")])
    assert llm.chat("m", [], effort="low", max_tokens=16000) == "готово"
    assert seen == [("low", 16000), ("low", 32000), ("minimal", 32000)]  # 64000 is over the ceiling


def test_thinking_aloud_inside_the_answer_is_not_an_answer(monkeypatch):
    aloud = "<think>" + "- «Як вовк?»\n" * 200 + "</think>"
    llm, seen = _scripted(monkeypatch, [("length", aloud, ""), ("stop", '<think>так</think>{"a": 1}', "")])
    assert llm.chat("m", [], effort="low", max_tokens=8000) == '{"a": 1}'
    assert seen == [("low", 8000), ("minimal", 8000)]


def test_streamer_notes_from_several_parts_become_one_short_list():
    lines = [{"kind": "speech", "text": t} for t in
             ["Ну це абсолютне кіно!", "Дякую.", "Оце так, абсолютне кіно", "Дякую", "дай зберегти гру", "Дякую"]]
    lines += [{"kind": "speech", "text": "Звучить музика."}] * 3  # the recogniser captions game music, confidently
    notes = analyze.tidy_notes({
        "catchphrases": [{"text": "Дякую", "at": 1.0}, {"text": "абсолютне кіно", "at": 2.0}, {"text": "Абсолютне кіно!", "at": 9.0},
                         {"text": "дай зберегти гру", "at": 3.0}, {"text": "Звучить музика.", "at": 4.0}, {"text": "звучить музика", "at": 7.0}],
        "humor": "самоіронія",
        "habits": ["читає повідомлення чату вголос і реагує на них", "читає чат уголос, реагує", "коментує графіку під час їзди"],
        "running_jokes": [{"text": "Різдвяна серія", "at": 5.0}, {"text": "різдвяна серія", "at": 6.0}],
    }, lines)
    # one word is not a catchphrase, said once is not one either, and neither is a mishearing
    assert [(c["text"], c["said"]) for c in notes["catchphrases"]] == [("абсолютне кіно", 2)]
    assert notes["habits"] == ["читає повідомлення чату вголос і реагує на них", "коментує графіку під час їзди"]
    assert [j["at"] for j in notes["running_jokes"]] == [5.0]


def _events(pieces, kind="reasoning_content", finish="stop"):
    """A streamed reply as the server sends it: one line per piece of text, then the end."""
    import json as _json

    for piece in pieces:
        yield ("data: " + _json.dumps({"choices": [{"index": 0, "delta": {"content": "", kind: piece}}]})).encode("utf-8")
        yield b""
    yield ("data: " + _json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})).encode("utf-8")
    yield b"data: [DONE]"


def test_a_streamed_reply_is_put_together_from_its_pieces():
    from streamcut.llm import read_stream

    lines = list(_events(["Думаю ", "про це."])) + list(_events(['{"a"', ": 1}"], kind="content"))
    assert read_stream(lines) == ("stop", '{"a": 1}', "Думаю про це.")


def test_a_reply_going_in_circles_is_hung_up_on_long_before_its_limit():
    from streamcut.llm import read_stream

    honest = [f"Рядок {n} журналу: стрімер каже щось своє і їде далі. " for n in range(60)]
    circle = ["Maybe intended: «поріши йому найскотніше» = «поріши йому найскотніше»? Hmm.\n"] * 2000
    read = []

    def served():
        for line in _events(honest + circle, finish="length"):
            read.append(line)
            yield line

    finish, answer, thought = read_stream(served())
    assert (finish, answer) == ("loop", "")
    assert len(thought) < len("".join(honest)) + 1500  # stopped within a few repeats, not after 2000 of them
    assert read_stream(_events(honest, finish="stop"))[0] == "stop"  # long honest thinking is left alone


def test_a_reply_cut_off_as_a_loop_is_asked_again_with_less_thinking_and_warmer(monkeypatch):
    llm, seen = _scripted(monkeypatch, [("loop", "", "по колу"), ("stop", "готово", "")])
    temperatures.clear()
    assert llm.chat("m", [], effort="low", max_tokens=16000, temperature=0.2) == "готово"
    assert (seen, temperatures) == ([("low", 16000), ("minimal", 16000)], [0.2, 0.7])


def test_an_editors_verdicts_are_applied_like_the_models():
    segments = [{"id": "s0001", "words": [{"w": "Бля,", "start": 1.0, "end": 1.2, "p": 0.9}, {"w": "яка", "start": 1.2, "end": 1.4, "p": 0.9},
                                          {"w": "багнюка", "start": 1.4, "end": 2.0, "p": 0.9}]},
                {"id": "s0002", "words": [{"w": "Абсолют", "start": 5.0, "end": 5.5, "p": 0.9}, {"w": "-Цінемат", "start": 5.5, "end": 6.0, "p": 0.9}]},
                {"id": "s0003", "words": [{"w": "УТДВ", "start": 8.0, "end": 8.5, "p": 0.9}]}]
    words = clip.caption_words(segments, 0.0, 10.0)
    assert clip.numbered(words) == "s0001: [0]Бля, [1]яка [2]багнюка\ns0002: [0]Абсолют [1]-Цінемат\ns0003: [0]УТДВ"
    kept, report = clip.apply_review(words, {"phrases": [
        {"id": "s0001", "verdict": "ok"}, {"id": "s0002", "verdict": "fix", "text": "Абсолют сінема"}, {"id": "s0003", "verdict": "hide"}]})
    assert [(w["text"], w["start"]) for w in kept] == [("Бля,", 1.0), ("яка", 1.2), ("багнюка", 1.4), ("Абсолют", 5.0), ("сінема", 5.5)]
    assert report == {"hidden": ["УТДВ"], "fixed": ["Абсолют -Цінемат → Абсолют сінема"]}


def test_caption_groups_never_share_the_screen():
    words = [{"text": t, "start": s, "end": e, "seg": "s1", "scream": False}
             for t, s, e in [("я", 19.46, 19.66), ("не", 19.66, 19.84), ("можу", 19.84, 19.96), ("ооо", 19.96, 21.56),
                             ("слухайте", 21.56, 22.0), ("це", 22.0, 22.2), ("нормальні", 22.2, 22.9), ("бабки", 22.9, 23.4)]]
    groups = clip.group_words(words, 30.0)
    assert len(groups) >= 3
    assert all(a["end"] <= b["start"] for a, b in zip(groups, groups[1:]))


def _stream_with(vault_dir, name, entities, moments):
    stream = StreamDir(vault_dir / "Стріми" / name).ensure()
    stream.write("stream.json", {"title": name, "date": "2026-11-22", "channel": "c", "game": "GTA VI", "duration": 600.0})
    stream.write("transcript.json", {"segments": []})
    stream.write("analysis.json", {"headline": name, "summary": "", "game": "GTA VI", "chapters": [], "arc": [],
                                   "entities": entities, "moments": moments, "ideas": [], "streamer_notes": {}, "rejected": []})
    vault.write_stream_notes(stream, vault_dir)
    vault.set_in_base(stream, True)
    return stream


def _moment(n, entities):
    return {"id": f"M{n:02d}", "title": f"момент {n}", "kind": "смішне", "start": 10.0 * n, "end": 10.0 * n + 5, "duration": 5.0,
            "why": "", "hook": "", "quote": None, "entities": entities,
            "scores": {"hook": 5, "emotion": 5, "payoff": 5, "standalone": 5},
            "signals": {"loud_z": 0.0, "chat_z": 0.0, "chat": 0}, "score": 50}


def _entity(name, spans, aliases=()):
    return {"name": name, "type": "персонаж", "aliases": list(aliases), "description": f"опис {name}",
            "appearances": [{"start": a, "end": b, "sources": ["мова"]} for a, b in spans]}


def test_a_duplicate_entity_is_folded_into_the_right_one(tmp_path):
    stream = _stream_with(tmp_path, "s1", [_entity("Moses", [(10, 20)]), _entity("Moses Watkin", [(10, 20), (40, 50)], ["Мозес"])],
                          [_moment(1, ["Moses Watkin"]), _moment(2, ["Moses", "Moses Watkin"])])
    vault.sync(tmp_path)
    folder = tmp_path / "Ігри" / "GTA VI" / "Персонажі"
    assert (folder / "Moses Watkin.md").exists()
    report = vault.merge_entities(tmp_path, "moses watkin", ["Moses"])
    analysis = stream.read("analysis.json")
    assert [e["name"] for e in analysis["entities"]] == ["Moses"]
    assert [(a["start"], a["end"]) for a in analysis["entities"][0]["appearances"]] == [(10, 20), (40, 50)]
    assert analysis["entities"][0]["aliases"] == ["Moses Watkin", "Мозес"]  # still found by the old name
    assert [m["entities"] for m in analysis["moments"]] == [["Moses"], ["Moses"]]
    assert report["removed"] == ["Ігри/GTA VI/Персонажі/Moses Watkin.md"] and not (folder / "Moses Watkin.md").exists()
    assert vault.read_note(folder / "Moses.md")[0]["aliases"] == ["Moses Watkin", "Мозес"]


def test_a_pair_recorded_as_one_is_split_between_its_members(tmp_path):
    stream = _stream_with(tmp_path, "s1", [_entity("Jason & Lucia", [(10, 20)], ["Лусія", "Джей"]),
                                           _entity("Lucia", [(30, 40)], ["Jason & Lucia", "Луїшка"])],
                          [_moment(1, ["Jason & Lucia"])])
    vault.sync(tmp_path)
    pair = tmp_path / "Ігри" / "GTA VI" / "Персонажі" / "Jason & Lucia.md"
    pair.write_text(pair.read_text(encoding="utf-8") + "\nЦе я дописав сам.\n", encoding="utf-8")
    report = vault.merge_entities(tmp_path, "Jason & Lucia", ["Jason", "Lucia"])
    analysis = stream.read("analysis.json")
    by_name = {e["name"]: e for e in analysis["entities"]}
    assert sorted(by_name) == ["Jason", "Lucia"]
    assert [(a["start"], a["end"]) for a in by_name["Lucia"]["appearances"]] == [(10, 20), (30, 40)]
    assert by_name["Lucia"]["aliases"] == ["Луїшка"] and by_name["Jason"]["aliases"] == []
    assert analysis["moments"][0]["entities"] == ["Jason", "Lucia"]
    assert report["loose_aliases"] == ["Джей", "Лусія"]  # whose they are is the owner's call
    assert report["kept"] == ["Ігри/GTA VI/Персонажі/Jason & Lucia.md"] and pair.exists()  # the owner's text is not thrown away
    assert vault.read_note(pair.with_name("Lucia.md"))[0]["aliases"] == ["Луїшка"]  # the note no longer answers to the pair's name
