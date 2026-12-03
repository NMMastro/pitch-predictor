import csv
import json
import sys

import pandas as pd
import pytest

from demo import export_rounds as demo


@pytest.fixture
def context_export(tmp_path):
    clean = tmp_path / "pitches.parquet"
    output = tmp_path / "rounds.csv"
    manifest = tmp_path / "footage.csv"
    raw = []
    clips = []
    rounds = []
    # The first top-half pitch has a different state from its target pitch,
    # and both target pitches change the score after they are thrown.
    games = [
        (2, "Top", (0, 0, 0), 1, 4, (1, 0, 1), 2, 4, 5),
        (3, "Bot", (1, 1, 0), 4, 5, (0, 1, 0), 4, 5, 7),
    ]
    for ab, half, old_bases, old_bat, old_fld, bases, bat, fld, post_bat in games:
        key = (100, ab, 2)
        id_fields = dict(zip(demo.PITCH_KEY, key, strict=True))
        play_id = f"00000000-0000-4000-8000-{ab:012}"
        clip = {
            **id_fields, "pitcher_id": "12", "batter_id": "34", "pitcher": "Pitcher",
            "batter": "Batter", "play_id": play_id, "category": "",
            "mlb_url": f"https://baseballsavant.mlb.com/sporty-videos?playId={play_id}",
            "mp4_url": f"https://sporty-clips.mlb.com/{play_id}.mp4", "embed_url": "",
        }
        clips.append(clip)
        rounds.append({
            **dict.fromkeys(demo.LEGACY_ROUND_FIELDS, ""),
            **id_fields, "pitcher": "Pitcher", "batter": "Batter", "actual": "FF",
            "history": ' [ {"n":1,"type":"SL","x":0,"z":2} ] ',
            "choices": '["FF","SL"]', "transformer": '{"FF":0.75,"SL":0.25}',
            **{field: clip[field] for field in demo.URL_FIELDS},
        })
        for n, flags, bat_score, fld_score in ((1, old_bases, old_bat, old_fld), (2, bases, bat, fld)):
            diff = bat_score - fld_score
            raw.append({
                **id_fields, "pitch_number": n, "rid": len(raw), "game_year": 2025,
                "split": "test", "eligible": True, "pitcher": 12, "batter": 34,
                "pitch_class": "FF" if n == 2 else "SL", "inning_topbot": half,
                "game_date": pd.Timestamp("2025-11-01"), "balls": 0, "strikes": n - 1,
                "inning": ab, "away_team": "LAD", "home_team": "TOR",
                "sz_bot": 1.5, "sz_top": 3.5, "plate_x": 0.0, "plate_z": 2.0,
                "events": None, "description": "called_strike", "bb_type": None,
                **dict(zip(demo.RUNNER_FIELDS, flags, strict=True)),
                "bat_score": bat_score, "fld_score": fld_score, "bat_score_diff": diff,
                "home_score_diff": -diff if half == "Top" else diff,
                "post_bat_score": post_bat if n == 2 else bat,
                "post_fld_score": fld,
                "outs_when_up": ab - 1 if n == 2 else 0,
                "post_outs": ab if n == 2 else 0,
            })
    pd.DataFrame(raw).to_parquet(clean, index=False)
    demo.write_csv(manifest, demo.MANIFEST_FIELDS, clips)
    demo.write_csv(output, demo.LEGACY_ROUND_FIELDS, reversed(rounds))
    return clean, output, manifest


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def test_update_context_appends_pre_pitch_fields_and_preserves_all_existing_values(
    context_export, monkeypatch,
):
    clean, output, manifest = context_export
    old_header, old_rows = read_csv(output)
    monkeypatch.setattr(sys, "argv", [
        "export_rounds.py", "--clean", str(clean), "--manifest", str(manifest),
        "--output", str(output), "--update-context",
    ])
    demo.main()

    new_header, new_rows = read_csv(output)
    appended = [
        "on_1b", "on_2b", "on_3b", "runner_count", "home_score", "away_score",
        "bat_score", "fld_score", "home_score_diff", "bat_score_diff",
        "outs_when_up",
    ]
    assert new_header == old_header + appended
    assert not any(column.startswith("post_") for column in new_header)
    assert [{field: row[field] for field in old_header} for row in new_rows] == old_rows
    source = pd.read_parquet(clean).set_index(demo.PITCH_KEY)
    for row in new_rows:
        target = source.loc[tuple(int(row[field]) for field in demo.PITCH_KEY)]
        values = {field: int(row[field]) for field in appended}
        flags = [values[field] for field in ("on_1b", "on_2b", "on_3b")]
        assert all(flag in (0, 1) for flag in flags)
        assert flags == [target.on_1b, target.on_2b, target.on_3b]
        assert 0 <= values["runner_count"] <= 3
        assert values["runner_count"] == sum(flags)
        assert values["bat_score"] == target.bat_score != target.post_bat_score
        assert values["fld_score"] == target.fld_score
        home, away = (target.fld_score, target.bat_score) if target.inning_topbot == "Top" else (
            target.bat_score, target.fld_score,
        )
        assert (values["home_score"], values["away_score"]) == (home, away)
        assert values["home_score_diff"] == home - away == target.home_score_diff
        assert values["bat_score_diff"] == target.bat_score - target.fld_score == target.bat_score_diff
        assert 0 <= values["outs_when_up"] <= 2
        assert values["outs_when_up"] == target.outs_when_up != target.post_outs
    saved = output.read_bytes()
    demo.main()
    assert output.read_bytes() == saved


def test_new_round_uses_target_context_and_only_earlier_pitches_for_history(context_export):
    clean, _, manifest = context_export
    key = (100, 2, 2)
    row = demo.observed_fields(clean, key, demo.read_footage(manifest)[key])
    assert (row["on_1b"], row["on_2b"], row["on_3b"], row["runner_count"]) == (1, 0, 1, 2)
    assert (row["away_score"], row["home_score"]) == (2, 4)
    assert row["outs_when_up"] == 1
    assert [pitch["n"] for pitch in json.loads(row["history"])] == [1]
    assert not any(column.startswith("post_") for column in row)


@pytest.mark.parametrize(("field", "value", "message"), [
    ("on_2b", None, "missing pre-pitch on_2b"),
    ("on_1b", 123456, "must be a 0 or 1 occupancy flag"),
    ("bat_score", None, "missing pre-pitch bat_score"),
    ("fld_score", 1.5, "must be an integer"),
    ("bat_score_diff", 99, "bat_score_diff is 99, expected -2"),
    ("home_score_diff", 99, "home_score_diff is 99, expected 2"),
    ("inning_topbot", None, "missing pre-pitch inning_topbot"),
    ("outs_when_up", None, "missing pre-pitch outs_when_up"),
    ("outs_when_up", 3, "outs_when_up must be between 0 and 2"),
])
def test_invalid_pre_pitch_source_identifies_the_target(context_export, field, value, message):
    clean, _, _ = context_export
    key = (100, 2, 2)
    source = pd.read_parquet(clean).set_index(demo.PITCH_KEY).loc[key].copy()
    source[field] = value
    with pytest.raises(ValueError, match=f"game_pk=100, at_bat_number=2, pitch_number=2: .*{message}"):
        demo.pre_pitch_context(key, source)
