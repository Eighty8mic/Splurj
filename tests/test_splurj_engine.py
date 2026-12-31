import builtins
import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from engine.audio import GeneratedSegment
from splurj_engine import (
    DISCLAIMER,
    MAX_PREVIOUS_REQUEST_IDS,
    MUSIC_BED_LENGTH_MS,
    build_description,
    build_shorts_title,
    build_thumbnail_prompts,
    load_blueprint,
    load_env,
    run_pipeline,
    slugify,
    _generate_all_audio,
    _generate_one_segment_audio,
    _validate_blueprint,
)


def _fake_generate_segment(fixture_audio):
    """side_effect for a mocked AudioGenerator.generate_segment -- writes the
    fixture audio and returns a real GeneratedSegment, echoing back a
    deterministic request_id derived from the call count so tests can assert
    on exactly which request_id was used where."""
    call_count = [0]

    def _generate(text, output_path, directive="", max_retries=4, previous_request_ids=None):
        call_count[0] += 1
        shutil.copy2(fixture_audio, output_path)
        return GeneratedSegment(path=output_path, request_id=f"req-{call_count[0]}")

    return _generate


def _valid_blueprint(day=1):
    return {
        "day": day,
        "format": "long",
        "metadata": {
            "title": "Why Your Brain Feels No Pain When You Tap a Card",
            "description": "A hook description.",
            "tags": ["money psychology", "splurj"],
        },
        "voiceover": {"directive": "calm, curious", "full_text": "Seg one. Seg two. Seg three. Seg four."},
        "timeline": [
            {"start": 0, "end": 15, "text": "Seg one.", "poses": ["doodle pose one-a", "doodle pose one-b"], "is_short_candidate": True},
            {"start": 15, "end": 30, "text": "Seg two.", "poses": ["doodle pose two-a", "doodle pose two-b"], "is_short_candidate": True},
            {"start": 30, "end": 45, "text": "Seg three.", "poses": ["doodle pose three-a", "doodle pose three-b"], "is_short_candidate": False},
            {"start": 45, "end": 60, "text": "Seg four.", "poses": ["doodle pose four-a", "doodle pose four-b"], "is_short_candidate": False},
        ],
    }


def test_validate_blueprint_accepts_well_formed_blueprint():
    _validate_blueprint(_valid_blueprint())  # must not raise


def test_validate_blueprint_rejects_missing_top_level_key():
    bp = _valid_blueprint()
    del bp["voiceover"]
    with pytest.raises(SystemExit, match="missing required keys"):
        _validate_blueprint(bp)


def test_validate_blueprint_rejects_missing_segment_key():
    bp = _valid_blueprint()
    del bp["timeline"][0]["is_short_candidate"]
    with pytest.raises(SystemExit, match="is_short_candidate"):
        _validate_blueprint(bp)


def test_validate_blueprint_accepts_segment_with_sfx_cues():
    bp = _valid_blueprint()
    bp["timeline"][0]["sfx"] = [{"cue": "a coin drop", "at": 1.5}]
    _validate_blueprint(bp)  # must not raise


def test_validate_blueprint_rejects_sfx_cue_missing_at():
    bp = _valid_blueprint()
    bp["timeline"][0]["sfx"] = [{"cue": "a coin drop"}]
    with pytest.raises(SystemExit, match="sfx\\[0\\]"):
        _validate_blueprint(bp)


def test_validate_blueprint_rejects_negative_sfx_at():
    bp = _valid_blueprint()
    bp["timeline"][0]["sfx"] = [{"cue": "a coin drop", "at": -1}]
    with pytest.raises(SystemExit, match="must be a non-negative number"):
        _validate_blueprint(bp)


def test_validate_blueprint_rejects_oversized_metadata_description():
    # A huge metadata.description header would push the DISCLAIMER past
    # YouTube's 5000-char description slice (engine/youtube.py applies
    # description[:5000]) — this must be rejected at blueprint validation time.
    bp = _valid_blueprint()
    bp["metadata"]["description"] = "x" * 1001
    with pytest.raises(SystemExit, match="metadata.description"):
        _validate_blueprint(bp)


def test_validate_blueprint_rejects_missing_poses_key():
    bp = _valid_blueprint()
    del bp["timeline"][0]["poses"]
    with pytest.raises(SystemExit, match="poses"):
        _validate_blueprint(bp)


def test_validate_blueprint_rejects_non_list_poses():
    bp = _valid_blueprint()
    bp["timeline"][0]["poses"] = "not a list"
    with pytest.raises(SystemExit, match="poses"):
        _validate_blueprint(bp)


def test_validate_blueprint_rejects_empty_poses_list():
    bp = _valid_blueprint()
    bp["timeline"][0]["poses"] = []
    with pytest.raises(SystemExit, match="poses"):
        _validate_blueprint(bp)


def test_validate_blueprint_rejects_non_string_pose_entry():
    bp = _valid_blueprint()
    bp["timeline"][0]["poses"] = ["fine", 123]
    with pytest.raises(SystemExit, match="poses"):
        _validate_blueprint(bp)


def test_validate_blueprint_rejects_full_text_mismatch():
    bp = _valid_blueprint()
    bp["voiceover"]["full_text"] = "This does not match the segments at all."
    with pytest.raises(SystemExit, match="full_text"):
        _validate_blueprint(bp)


def test_load_blueprint_reads_utf8_regardless_of_platform_default(tmp_path, monkeypatch):
    """Windows defaults open() to cp1252, where a UTF-8 closing curly quote is
    undecodable and other smart punctuation silently turns into mojibake."""
    real_open = builtins.open

    def windows_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return real_open(file, mode, buffering, encoding, *args, **kwargs)

    text = "You said \u201cjust one more.\u201d It\u2019s gone \u2014 again."
    blueprint = {
        "day": 3,
        "format": "long",
        "metadata": {"title": "Test", "description": "A hook.", "tags": ["splurj"]},
        "voiceover": {"directive": "calm", "full_text": text},
        "timeline": [
            {"start": 0, "end": 15, "text": text, "poses": ["doodle pose"], "is_short_candidate": False},
        ],
    }
    bp_path = tmp_path / "next.json"
    bp_path.write_text(json.dumps(blueprint, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(builtins, "open", windows_open)

    assert load_blueprint(str(bp_path))[0]["timeline"][0]["text"] == text


def test_load_blueprint_returns_list_for_single_object(tmp_path):
    bp_path = tmp_path / "bp.json"
    bp_path.write_text(json.dumps(_valid_blueprint()))
    result = load_blueprint(str(bp_path))
    assert isinstance(result, list)
    assert result[0]["day"] == 1


def test_load_env_raises_when_keys_missing(monkeypatch):
    for key in ("ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID", "GEMINI_API_KEY", "YOUTUBE_CLIENT_SECRET"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit, match="Missing environment variables"):
        load_env()


def test_load_env_returns_dict_when_keys_present(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "a")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "b")
    monkeypatch.setenv("GEMINI_API_KEY", "c")
    monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", "d")
    env = load_env()
    assert env["ELEVENLABS_API_KEY"] == "a"


def test_build_description_always_appends_disclaimer():
    result = build_description("A hook description with no disclaimer.", "Full script text.", day=1)
    assert DISCLAIMER in result
    assert "A hook description" in result


def test_build_description_keeps_disclaimer_intact_for_long_scripts():
    # Real Splurj scripts run 1,800-2,500 words (~10-15k chars). The uploader
    # slices description[:5000] before sending to the API, so the disclaimer
    # must survive that slice on every real-length video.
    long_script = "Seg. " * 2000  # ~10,000 characters
    result = build_description("A hook description.", long_script, day=1)

    assert len(result) <= 5000
    assert result.rstrip().endswith(DISCLAIMER)


def test_build_shorts_title_keeps_hashtag_intact_after_uploader_truncation():
    # engine/youtube.py's uploader applies title[:100] before sending to the API.
    # The Shorts title must still end with "#Shorts" after that slice, even for
    # an overly long blueprint title.
    long_title = "Why Your Brain Feels No Pain When You Tap a Card " * 3  # >150 chars
    short_title = build_shorts_title(long_title)

    assert (short_title[:100]).endswith("#Shorts")


def test_build_thumbnail_prompts_returns_two_style_locked_variants():
    prompts = build_thumbnail_prompts("Why Your Brain Feels No Pain")
    assert len(prompts) == 2
    for p in prompts:
        assert "WHY YOUR BRAIN FEELS NO PAIN" in p
        assert "16:9 aspect ratio" in p
    assert prompts[0] != prompts[1]


def test_slugify_produces_filesystem_safe_string():
    assert slugify("Why Your Brain Feels No Pain!") == "why_your_brain_feels_no_pain"


def test_run_pipeline_end_to_end_with_mocked_apis(tmp_path, fixture_image, fixture_audio, monkeypatch):
    monkeypatch.setattr("splurj_engine.WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr("splurj_engine.OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr("splurj_engine.ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr("splurj_engine.CHANNEL_DATA", tmp_path / "channel_data")
    (tmp_path / "assets" / "ambient").mkdir(parents=True)
    (tmp_path / "channel_data").mkdir(parents=True)

    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0

    fake_image_gen = MagicMock()
    fake_image_gen.generate.side_effect = (
        lambda prompt, output_path, reference_image_path=None, max_retries=4: shutil.copy2(fixture_image, output_path) or output_path
    )

    fake_music_gen = MagicMock()
    fake_music_gen.compose.side_effect = (
        lambda prompt, duration_ms, output_path, max_retries=4: shutil.copy2(fixture_audio, output_path) or output_path
    )

    fake_uploader = MagicMock()
    fake_uploader.upload.return_value = {"id": "vid-fake"}

    with patch("splurj_engine.AudioGenerator", return_value=fake_audio_gen), \
         patch("splurj_engine.ImageGenerator", return_value=fake_image_gen), \
         patch("splurj_engine.MusicGenerator", return_value=fake_music_gen), \
         patch("splurj_engine.YouTubeUploader", return_value=fake_uploader):

        env = {
            "ELEVENLABS_API_KEY": "a", "ELEVENLABS_VOICE_ID": "b",
            "GEMINI_API_KEY": "c", "YOUTUBE_CLIENT_SECRET": "d",
        }
        result = run_pipeline(_valid_blueprint(), env, skip_upload=False)

    from engine.video import probe_video_resolution

    assert result["long_form"].exists()
    assert probe_video_resolution(result["long_form"]) == (1920, 1080)
    assert len(result["shorts"]) == 1  # segments 0-1 form one contiguous run

    # Long-form upload + one Short upload = 2 calls; each description carries the disclaimer.
    assert fake_uploader.upload.call_count == 2
    for _, call_kwargs in fake_uploader.upload.call_args_list:
        assert DISCLAIMER in call_kwargs["description"]

    # One thumbnail generated per variant (2), first one set as the video's default thumbnail.
    fake_uploader.set_default_thumbnail.assert_called_once()

    # 4 segments x 2 poses each (per _valid_blueprint) + 2 thumbnail variants.
    assert fake_image_gen.generate.call_count == 4 * 2 + 2


def test_run_pipeline_skip_upload_does_not_call_youtube(tmp_path, fixture_image, fixture_audio, monkeypatch):
    monkeypatch.setattr("splurj_engine.WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr("splurj_engine.OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr("splurj_engine.ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr("splurj_engine.CHANNEL_DATA", tmp_path / "channel_data")
    (tmp_path / "assets" / "ambient").mkdir(parents=True)
    (tmp_path / "channel_data").mkdir(parents=True)

    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0

    fake_image_gen = MagicMock()
    fake_image_gen.generate.side_effect = (
        lambda prompt, output_path, reference_image_path=None, max_retries=4: shutil.copy2(fixture_image, output_path) or output_path
    )

    fake_music_gen = MagicMock()
    fake_music_gen.compose.side_effect = (
        lambda prompt, duration_ms, output_path, max_retries=4: shutil.copy2(fixture_audio, output_path) or output_path
    )

    with patch("splurj_engine.AudioGenerator", return_value=fake_audio_gen), \
         patch("splurj_engine.ImageGenerator", return_value=fake_image_gen), \
         patch("splurj_engine.MusicGenerator", return_value=fake_music_gen), \
         patch("splurj_engine.YouTubeUploader") as mock_uploader_cls:

        env = {
            "ELEVENLABS_API_KEY": "a", "ELEVENLABS_VOICE_ID": "b",
            "GEMINI_API_KEY": "c", "YOUTUBE_CLIENT_SECRET": "d",
        }
        result = run_pipeline(_valid_blueprint(), env, skip_upload=True)

    assert result["long_form"].exists()
    mock_uploader_cls.assert_not_called()


def test_run_pipeline_generates_music_when_no_manual_ambient_track(tmp_path, fixture_image, fixture_audio, monkeypatch):
    monkeypatch.setattr("splurj_engine.WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr("splurj_engine.OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr("splurj_engine.ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr("splurj_engine.CHANNEL_DATA", tmp_path / "channel_data")
    (tmp_path / "assets" / "ambient").mkdir(parents=True)  # present but empty
    (tmp_path / "channel_data").mkdir(parents=True)

    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0

    fake_image_gen = MagicMock()
    fake_image_gen.generate.side_effect = (
        lambda prompt, output_path, reference_image_path=None, max_retries=4: shutil.copy2(fixture_image, output_path) or output_path
    )

    fake_music_gen = MagicMock()
    fake_music_gen.compose.side_effect = (
        lambda prompt, duration_ms, output_path, max_retries=4: shutil.copy2(fixture_audio, output_path) or output_path
    )

    with patch("splurj_engine.AudioGenerator", return_value=fake_audio_gen), \
         patch("splurj_engine.ImageGenerator", return_value=fake_image_gen), \
         patch("splurj_engine.MusicGenerator", return_value=fake_music_gen), \
         patch("splurj_engine.YouTubeUploader"):

        env = {
            "ELEVENLABS_API_KEY": "a", "ELEVENLABS_VOICE_ID": "b",
            "GEMINI_API_KEY": "c", "YOUTUBE_CLIENT_SECRET": "d",
        }
        result = run_pipeline(_valid_blueprint(), env, skip_upload=True)

    assert result["long_form"].exists()
    fake_music_gen.compose.assert_called_once()
    _, kwargs = fake_music_gen.compose.call_args
    assert kwargs["duration_ms"] == MUSIC_BED_LENGTH_MS


def test_run_pipeline_skips_music_generation_when_manual_ambient_track_present(tmp_path, fixture_image, fixture_audio, monkeypatch):
    monkeypatch.setattr("splurj_engine.WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr("splurj_engine.OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr("splurj_engine.ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr("splurj_engine.CHANNEL_DATA", tmp_path / "channel_data")
    ambient_dir = tmp_path / "assets" / "ambient"
    ambient_dir.mkdir(parents=True)
    shutil.copy2(fixture_audio, ambient_dir / "manual_drone.mp3")
    (tmp_path / "channel_data").mkdir(parents=True)

    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0

    fake_image_gen = MagicMock()
    fake_image_gen.generate.side_effect = (
        lambda prompt, output_path, reference_image_path=None, max_retries=4: shutil.copy2(fixture_image, output_path) or output_path
    )

    with patch("splurj_engine.AudioGenerator", return_value=fake_audio_gen), \
         patch("splurj_engine.ImageGenerator", return_value=fake_image_gen), \
         patch("splurj_engine.MusicGenerator") as mock_music_cls, \
         patch("splurj_engine.YouTubeUploader"):

        env = {
            "ELEVENLABS_API_KEY": "a", "ELEVENLABS_VOICE_ID": "b",
            "GEMINI_API_KEY": "c", "YOUTUBE_CLIENT_SECRET": "d",
        }
        result = run_pipeline(_valid_blueprint(), env, skip_upload=True)

    assert result["long_form"].exists()
    mock_music_cls.assert_not_called()


def test_run_pipeline_continues_without_music_if_generation_fails(tmp_path, fixture_image, fixture_audio, monkeypatch):
    monkeypatch.setattr("splurj_engine.WORKSPACE", tmp_path / "workspace")
    monkeypatch.setattr("splurj_engine.OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr("splurj_engine.ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr("splurj_engine.CHANNEL_DATA", tmp_path / "channel_data")
    (tmp_path / "assets" / "ambient").mkdir(parents=True)
    (tmp_path / "channel_data").mkdir(parents=True)

    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0

    fake_image_gen = MagicMock()
    fake_image_gen.generate.side_effect = (
        lambda prompt, output_path, reference_image_path=None, max_retries=4: shutil.copy2(fixture_image, output_path) or output_path
    )

    with patch("splurj_engine.AudioGenerator", return_value=fake_audio_gen), \
         patch("splurj_engine.ImageGenerator", return_value=fake_image_gen), \
         patch("splurj_engine.MusicGenerator", side_effect=RuntimeError("account has no music access")), \
         patch("splurj_engine.YouTubeUploader"):

        env = {
            "ELEVENLABS_API_KEY": "a", "ELEVENLABS_VOICE_ID": "b",
            "GEMINI_API_KEY": "c", "YOUTUBE_CLIENT_SECRET": "d",
        }
        result = run_pipeline(_valid_blueprint(), env, skip_upload=True)  # must not raise

    assert result["long_form"].exists()


def test_generate_one_segment_audio_overlays_sfx_when_cues_present(tmp_path, fixture_audio):
    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0

    fake_sfx_gen = MagicMock()
    fake_sfx_gen.generate.side_effect = (
        lambda text, output_path, duration_seconds=None, max_retries=4: shutil.copy2(fixture_audio, output_path) or output_path
    )

    segment = {"text": "Seg one.", "poses": ["doodle pose a", "doodle pose b"], "sfx": [{"cue": "coin drop", "at": 0.2}]}

    with patch("splurj_engine.overlay_cues") as mock_overlay:
        mock_overlay.side_effect = lambda voice, cues, output_path: shutil.copy2(voice, output_path) or output_path
        result, request_id = _generate_one_segment_audio(
            0, segment, "calm", fake_audio_gen, tmp_path, sfx_gen=fake_sfx_gen,
        )

    fake_sfx_gen.generate.assert_called_once()
    cue_args, _ = mock_overlay.call_args
    assert cue_args[1] == [(Path(tmp_path / "sfx_00_00.mp3"), 0.2)]
    assert result["audio"].exists()
    assert request_id == "req-1"


def test_generate_one_segment_audio_skips_sfx_when_no_cues(tmp_path, fixture_audio):
    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0

    fake_sfx_gen = MagicMock()
    segment = {"text": "Seg one.", "poses": ["doodle pose a"]}

    with patch("splurj_engine.overlay_cues") as mock_overlay:
        result, request_id = _generate_one_segment_audio(
            0, segment, "calm", fake_audio_gen, tmp_path, sfx_gen=fake_sfx_gen,
        )

    fake_sfx_gen.generate.assert_not_called()
    mock_overlay.assert_not_called()
    assert result["audio"].exists()


def test_generate_one_segment_audio_passes_previous_request_ids_through(tmp_path, fixture_audio):
    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0
    segment = {"text": "Seg one.", "poses": ["doodle pose a"]}

    _generate_one_segment_audio(
        1, segment, "calm", fake_audio_gen, tmp_path, previous_request_ids=["req-1"],
    )

    _, call_kwargs = fake_audio_gen.generate_segment.call_args
    assert call_kwargs["previous_request_ids"] == ["req-1"]


def test_generate_all_audio_chains_request_ids_sequentially(tmp_path, fixture_audio):
    """Regression/feature test for ElevenLabs 'request stitching': each
    segment's generation must be conditioned on the request IDs of the
    segments immediately before it (up to MAX_PREVIOUS_REQUEST_IDS), which
    requires generating audio sequentially rather than in the same thread
    pool as image generation."""
    fake_audio_gen = MagicMock()
    fake_audio_gen.generate_segment.side_effect = _fake_generate_segment(fixture_audio)
    fake_audio_gen.probe_duration.side_effect = lambda audio_path: 1.0

    timeline = [{"text": f"Seg {i}.", "poses": ["p"]} for i in range(5)]

    _generate_all_audio(timeline, "calm", fake_audio_gen, tmp_path)

    calls = fake_audio_gen.generate_segment.call_args_list
    assert len(calls) == 5
    assert calls[0].kwargs.get("previous_request_ids") in (None, [])  # first segment: nothing to stitch from
    assert calls[1].kwargs["previous_request_ids"] == ["req-1"]
    assert calls[2].kwargs["previous_request_ids"] == ["req-1", "req-2"]
    assert calls[3].kwargs["previous_request_ids"] == ["req-1", "req-2", "req-3"]
    # Windowed to MAX_PREVIOUS_REQUEST_IDS -- segment 5 does not see segment 1's id.
    assert len(calls[4].kwargs["previous_request_ids"]) == MAX_PREVIOUS_REQUEST_IDS
    assert calls[4].kwargs["previous_request_ids"] == ["req-2", "req-3", "req-4"]
