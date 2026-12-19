"""Regression tests for bugs and optimizations found during repository audit."""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

from stream_log import games, listing, output, sync, twitch
from stream_log.engine import chapters, first_run, panel
from stream_log.engine import events as ev
from stream_log.engine.ingest.chat import (
    ChatMessage,
    parse_twitchdownloader,
    parse_youtube_live_chat,
)
from stream_log.engine.signals import audio as sig_audio
from stream_log.engine.signals import chat as sig_chat
from stream_log.engine.signals import common as sig_common
from stream_log.engine.signals import fusion as sig_fusion
from stream_log.listing import Block, Line, StreamList


def test_peaks_excludes_nans():
    assert sig_common.peaks(np.array([np.nan, np.nan]), threshold=10.0) == []
    assert sig_common.peaks(np.array([np.nan, 2.0]), threshold=0.0) == [1]
    assert sig_common.peaks(np.array([np.nan, 2.0, -1.0]), threshold=-0.5) == [1]
    assert sig_common.peaks(np.array([1.0, np.nan, 5.0]), threshold=0.5, min_gap=1) == [0, 2]
    assert sig_common.peaks(np.array([1.0, 2.0]), threshold=0.0, limit=0) == []


def test_counts_per_second_drops_out_of_range_times():
    counts = sig_common.counts_per_second(np.array([-5.0, -0.1, 0.2, 1.9, 5.0, 100.0, np.nan]), 5)
    assert counts.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert sig_common.counts_per_second(np.array([0.0]), 0).size == 0


def test_robust_z_all_nan_returns_all_nan():
    z = sig_common.robust_z(np.full(50, np.nan, dtype=np.float32))
    assert z.shape == (50,) and np.all(np.isnan(z))


def test_reaction_evidence_handles_nan_arousal():
    arousal = np.zeros(1000, dtype=np.float32)
    arousal[10] = np.nan
    arousal[500] = 5.0
    found = listing.reaction_evidence({"arousal": arousal})
    assert [(e.t, e.tags) for e in found] == [(500.0, ["loud"])]


def test_output_rejects_non_http_urls():
    sl = StreamList(
        name="n", title="t", channel="c", date="d", duration=60.0,
        url="javascript:alert(1)", video="v.mp4", summary="", games=0,
        game_seconds=0.0, per_hour=14,
        blocks=[Block(0.0, 60.0, "Stream", "stretch",
                      lines=[Line(20.0, "moment", ["topic"], 1.0)])],
        others=[{"label": "other", "url": "javascript:evil()", "map": lambda t: t}],
    )
    rendered = output.to_html(sl, "v.mp4")
    assert "javascript:" not in rendered
    assert "other 0:00:20" in rendered


def test_sync_envelope_empty_wav_and_jump_point_equivalence(tmp_path):
    import wave

    empty_wav = tmp_path / "empty.wav"
    with wave.open(str(empty_wav), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"")
    assert sync.envelope(empty_wav).size == 0

    rng = np.random.default_rng(7)
    env_a = rng.normal(size=6000).astype(np.float32)
    env_b = env_a.copy()
    env_b[3000:] = np.roll(env_a, 200)[3000:]
    # Must match naive O(n^2) split evaluation on synthetic diff.
    times = np.arange(0.0, 200.0, 5.0)
    diff = np.array([sync._score(env_a, env_b, t, 0.0, 30.0)
                     - sync._score(env_a, env_b, t, -10.0, 30.0) for t in times])
    best, best_k = -np.inf, 0
    for k in range(len(times) + 1):
        val = diff[:k].sum() - diff[k:].sum()
        if val > best:
            best, best_k = val, k
    expected = float(times[best_k] + 15.0) if best_k < len(times) else float(times[-1] + 30.0)
    assert sync.jump_point(env_a, env_b, 0.0, -10.0, 0.0, 230.0) == expected


def test_twitch_download_chat_keeps_comments_without_ids(monkeypatch, tmp_path):
    pages = [{
        "data": {"video": {"comments": {
            "pageInfo": {"hasNextPage": False},
            "edges": [
                {"cursor": "1", "node": {"id": None, "contentOffsetSeconds": 1,
                                         "message": {"fragments": [{"text": "first"}]}}},
                {"cursor": "2", "node": {"id": None, "contentOffsetSeconds": 2,
                                         "message": {"fragments": [{"text": "second"}]}}},
                {"cursor": "3", "node": {"id": "dup", "contentOffsetSeconds": 3,
                                         "message": {"fragments": [{"text": "a"}]}}},
                {"cursor": "4", "node": {"id": "dup", "contentOffsetSeconds": 4,
                                         "message": {"fragments": [{"text": "b"}]}}},
            ],
        }}}
    }]
    monkeypatch.setattr(twitch, "_post", lambda body: pages.pop(0))
    vod = twitch.Vod(id="12345", title="t", created_at="2026-11-14T18:00:00Z", length=60)
    dest = tmp_path / "chat.json"
    count = twitch.download_chat(vod, dest)
    saved = json.loads(dest.read_text(encoding="utf-8"))
    assert count == 3
    assert [c["message"]["body"] for c in saved["comments"]] == ["first", "second", "a"]


def test_games_detect_recovers_from_corrupt_cache(tmp_path, monkeypatch):
    class FakePaths:
        models = tmp_path

    class FakeProject:
        def path(self, name):
            return tmp_path / name

    (tmp_path / "proxy.mp4").write_bytes(b"proxy")
    (tmp_path / games.CACHE).write_text("{broken json", encoding="utf-8")
    monkeypatch.setattr(games, "frame_embeddings",
                        lambda models, proxy: np.zeros((10, games.load_classifier()["w"].shape[0]),
                                                       dtype=np.float32))
    found = games.detect(FakePaths(), FakeProject())
    assert isinstance(found, list)
    stored = json.loads((tmp_path / games.CACHE).read_text(encoding="utf-8"))
    assert stored["games"] == found


def test_speech_signals_clamps_negative_word_times():
    lines = [{"id": 0, "words": [{"start": -1.5, "end": 0.5}]}]
    sig = sig_audio.speech_signals(lines, {}, 5)
    assert sig["speech_rate"].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert sig["speech"][0] == pytest.approx(0.5)
    assert sig["speech"][-1] == 0.0
    assert sig_audio.speech_signals(lines, {}, 0)["speech_rate"].size == 0


def test_window_unique_matches_naive_and_drops_out_of_range_chat():
    rng = np.random.default_rng(9)
    dur = 120
    msgs = [ChatMessage(float(rng.uniform(-5, dur + 5)), f"u{rng.integers(0, 15)}", "hi")
            for _ in range(300)]
    got = sig_chat._window_unique(msgs, dur, window=10)
    buckets = [set() for _ in range(dur)]
    for m in msgs:
        t = int(m.t)
        if 0 <= t < dur:
            buckets[t].add(m.user.lower())
    expected = np.array([
        len(set().union(*buckets[max(0, t - 5):min(dur, t + 6)])) for t in range(dur)
    ], dtype=np.float32)
    assert np.array_equal(got, expected)


def test_vibe_windows_ignores_negative_interaction_and_all_nan_slices():
    signals = {
        "loudness": np.zeros(60, dtype=np.float32),
        "pitch_std": np.full(60, np.nan, dtype=np.float32),
        "speech": np.ones(60, dtype=np.float32),
        "streamer_speech": np.ones(60, dtype=np.float32),
        "fused": np.zeros(60, dtype=np.float32),
        "laughter": np.zeros(60, dtype=np.float32),
        "scream": np.zeros(60, dtype=np.float32),
        "music": np.full(60, np.nan, dtype=np.float32),
    }
    windows = sig_fusion.vibe_windows(signals, [], [{"t": -2.0}], 0.5)
    assert windows[-1]["interactions"] == 0
    assert windows[0]["music"] == 0.0
    assert sig_fusion.vibe_windows({k: np.zeros(0, dtype=np.float32) for k in signals}, [], [], 0.0) == []


def test_events_find_quote_index_equivalence():
    lines = [
        {"id": 0, "start": 10.0, "end": 14.0, "text": "Bramble is still playable today"},
        {"id": 1, "start": 15.0, "end": 19.0, "text": "because the horse rules are very strong"},
    ]
    chat = [ChatMessage(25.0, "viewer", "what a wild augment roll")]
    idx = ev._build_norm_index(lines, chat)
    for quote, t in [
        ("Bramble is still playable because the horse rules", 12.0),
        ("wild augment roll", 20.0),
        ("completely fabricated sentence", 12.0),
    ]:
        assert ev.find_quote(quote, t, lines, chat, _index=idx) == ev.find_quote(quote, t, lines, chat)


def test_events_structure_clamps_negative_segment_start():
    quiet = np.zeros(120, dtype=np.float32)
    segments = [{"start": -10, "end": 90, "mode": "static", "confidence": 0.9}]
    out = ev.structure_events(segments, [], quiet, 120)
    assert any(e["start"] == 0.0 and e["type"] == "starting_soon" for e in out)


def test_panel_handles_empty_evidence_and_unhashable_verdict_id():
    a = {"start": 10.0, "category": "conversation", "title": "alpha", "description": "beta",
         "evidence": []}
    b = {"start": 15.0, "category": "gameplay", "title": "gamma", "description": "delta",
         "evidence": [{"quote": "hi"}]}
    assert panel.same_event(a, b) is False

    class BadLlm:
        def chat_json(self, *args, **kwargs):
            return {"verdicts": [None, {"id": ["bad"], "supported": True, "reason": "x"},
                                 {"id": 0, "supported": True, "reason": "ok"}]}

    claim = panel.Claim(0, "event", "ch_01", "author", "something")
    panel.check(BadLlm(), "checker", [claim],
                [{"id": "ch_01", "start": 0.0, "end": 60.0}], [], {}, [])
    assert claim.yes == ["checker"]


def test_chapters_clamps_negative_start_and_short_fused():
    assert chapters.blocks([{"start": -5.0, "text": "hello"}], 120)[0] == "hello"
    built = chapters.build_chapters(
        [{"start": 0.0, "text": "hi"}], 600,
        type("E", (), {"embed": lambda self, ts: np.ones((len(ts), 4), dtype=np.float32)})(),
        [{"start": 0.0, "end": 600.0, "mode": "chatting"}], [], np.zeros(10, dtype=np.float32),
    )
    assert all(not np.isnan(v) for c in built for v in c["energy_curve"])


def test_safe_extractall_blocks_path_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    dest = tmp_path / "out"
    dest.mkdir()
    with zipfile.ZipFile(archive) as zf, pytest.raises(RuntimeError, match="unsafe zip path"):
        first_run._safe_extractall(zf, dest)
    assert not (tmp_path / "escape.txt").exists()


def test_chat_parsers_handle_null_nested_fields():
    assert parse_twitchdownloader({"comments": [{"message": None}]})[0].text == ""
    assert parse_youtube_live_chat([json.dumps({"replayChatItemAction": None})]) == []
