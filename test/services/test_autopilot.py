"""Unit tests for the autopilot pipeline (no LLM, ffmpeg, or network)."""

import json

import pytest

from autopilot import doctor, schedule
from autopilot.history import History
from autopilot.metadata import build_youtube_metadata
from autopilot.pipeline import make_videos, upload_pending
from autopilot.render import (
    RenderError,
    RenderResult,
    build_cli_args,
    parse_cli_output,
)
from autopilot.settings import Settings, SettingsError, parse_settings
from autopilot.topics import TopicError, parse_topics, pick_topics
from autopilot.youtube import YouTubeAuthError, build_upload_body

SETTINGS = Settings(niche="space facts")


@pytest.fixture
def history(tmp_path):
    return History(tmp_path / "history.sqlite3")


# --- settings ---------------------------------------------------------------


def test_parse_settings_applies_defaults_when_only_niche_given():
    settings = parse_settings({"channel": {"niche": "space facts"}})

    assert settings.privacy_status == "private"
    assert settings.video_source == "pexels"


@pytest.mark.parametrize(
    "data",
    [
        {"channel": {"niche": "  "}},
        {"channel": {"niche": "x"}, "video": {"videos_per_run": 0}},
        {"channel": {"niche": "x"}, "video": {"script_words": 5}},
        {"channel": {"niche": "x"}, "video": {"video_source": "local"}},
        {"channel": {"niche": "x"}, "upload": {"privacy_status": "everyone"}},
    ],
)
def test_parse_settings_rejects_invalid_values(data):
    with pytest.raises(SettingsError):
        parse_settings(data)


# --- topics -----------------------------------------------------------------


def test_parse_topics_extracts_array_wrapped_in_prose():
    topics = parse_topics('Sure!\n["Why is Mars red?", "How big is the Sun?"]')

    assert topics == ["Why is Mars red?", "How big is the Sun?"]


@pytest.mark.parametrize("response", ["no json here", "[1, 2]", "[broken", ""])
def test_parse_topics_raises_when_response_has_no_usable_topics(response):
    with pytest.raises(TopicError):
        parse_topics(response)


def test_pick_topics_drops_already_covered_topics_ignoring_case_and_punctuation():
    response = json.dumps(["Why is Mars red?", "How big is the Sun?", "What is a quasar?"])

    topics = pick_topics("space", 2, ["why is mars RED"], lambda prompt: response)

    assert topics == ["How big is the Sun?", "What is a quasar?"]


def test_pick_topics_raises_when_llm_returns_error_string():
    with pytest.raises(TopicError):
        pick_topics("space", 1, [], lambda prompt: "Error: quota exceeded")


def test_pick_topics_raises_when_every_topic_is_a_repeat():
    with pytest.raises(TopicError):
        pick_topics("space", 1, ["Why is Mars red?"], lambda prompt: '["Why is Mars red?"]')


# --- render -----------------------------------------------------------------


def test_build_cli_args_passes_local_materials_only_for_local_source():
    local = Settings(niche="x", video_source="local", local_materials=("/a.mp4", "/b.mp4"))

    assert "--video-materials" not in build_cli_args("topic", SETTINGS)
    local_args = build_cli_args("topic", local)
    assert local_args[local_args.index("--video-materials") + 1] == "/a.mp4,/b.mp4"


def test_parse_cli_output_reads_video_path_from_last_json_line():
    stdout = 'noise\n{"task_id": "t1", "result": {"videos": ["/v/final-1.mp4"], "script": "Hi"}}\n'

    result = parse_cli_output(stdout)

    assert result == RenderResult(task_id="t1", video_path="/v/final-1.mp4", script="Hi")


@pytest.mark.parametrize(
    "stdout", ["", "not json", '{"task_id": "t"}', '{"result": {"videos": []}}', "[1]"]
)
def test_parse_cli_output_raises_when_no_video_was_produced(stdout):
    with pytest.raises(RenderError):
        parse_cli_output(stdout)


# --- metadata ---------------------------------------------------------------


def test_build_youtube_metadata_adds_shorts_tag_and_strips_angle_brackets():
    social = {"title": "Mars <is> red", "caption": "Here is why.", "hashtags": ["#space"]}

    metadata = build_youtube_metadata(social, "topic")

    assert metadata["title"] == "Mars is red"
    assert metadata["description"] == "Here is why.\n\n#space #Shorts"
    assert metadata["tags"] == ["space", "Shorts"]


def test_build_youtube_metadata_falls_back_to_topic_and_caps_title_length():
    metadata = build_youtube_metadata({"title": "", "hashtags": ["#shorts"]}, "T" * 300)

    assert metadata["title"] == "T" * 100
    assert metadata["tags"] == ["shorts"]


def test_build_upload_body_uses_privacy_and_category_from_settings():
    body = build_upload_body({"title": "t", "description": "d", "tags": ["a"]}, SETTINGS)

    assert body["status"] == {"privacyStatus": "private", "selfDeclaredMadeForKids": False}
    assert body["snippet"]["categoryId"] == "27"


# --- pipeline ---------------------------------------------------------------


def _fake_render(tmp_path, failing_topic=None):
    def render(topic, settings):
        if topic == failing_topic:
            raise RenderError("boom")
        task_dir = tmp_path / topic
        task_dir.mkdir()
        return RenderResult(task_id=topic, video_path=str(task_dir / "final-1.mp4"), script="s")

    return render


def test_make_videos_records_renders_and_writes_metadata_file(tmp_path, history):
    summary = make_videos(
        SETTINGS,
        history,
        1,
        pick_topics=lambda niche, count, avoid: ["mars"],
        render=_fake_render(tmp_path),
        describe=lambda topic, script: {"title": "Mars", "caption": "c", "hashtags": []},
    )

    assert len(summary.rendered) == 1 and summary.failed == ()
    assert history.recent_topics() == ["mars"]
    saved = json.loads((tmp_path / "mars" / "youtube_metadata.json").read_text())
    assert saved["title"] == "Mars" and saved["script"] == "s"


def test_make_videos_continues_after_one_render_fails(tmp_path, history):
    summary = make_videos(
        SETTINGS,
        history,
        2,
        pick_topics=lambda niche, count, avoid: ["bad", "good"],
        render=_fake_render(tmp_path, failing_topic="bad"),
        describe=lambda topic, script: {"title": topic, "hashtags": []},
    )

    assert summary.failed == ("bad",)
    assert history.recent_topics() == ["good"]


def test_upload_pending_marks_success_and_keeps_failures_pending(history):
    history.add_rendered("a", "/a.mp4", {"title": "a"})
    history.add_rendered("b", "/b.mp4", {"title": "b"})

    def upload(path, metadata, settings):
        if path == "/a.mp4":
            raise OSError("network down")
        return "yt123"

    uploaded = upload_pending(SETTINGS, history, upload=upload)

    assert uploaded == ["yt123"]
    assert [record.topic for record in history.pending_uploads()] == ["a"]


def test_upload_pending_aborts_batch_on_auth_error(history):
    history.add_rendered("a", "/a.mp4", {"title": "a"})

    def upload(path, metadata, settings):
        raise YouTubeAuthError("login expired")

    with pytest.raises(YouTubeAuthError):
        upload_pending(SETTINGS, history, upload=upload)
    assert len(history.pending_uploads()) == 1


# --- doctor / schedule ------------------------------------------------------


def test_doctor_flags_missing_pexels_key_as_render_blocker(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[app]\nllm_provider = "openai"\npexels_api_keys = []\n')

    checks = doctor.run_checks(SETTINGS, config_path=config)

    blockers = [check.name for check in doctor.missing(checks, "render")]
    assert "pexels API key" in blockers


def test_doctor_passes_pexels_check_when_key_is_configured(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text('[app]\npexels_api_keys = ["k"]\n')

    checks = doctor.run_checks(SETTINGS, config_path=config)

    assert next(c for c in checks if c.name == "pexels API key").ok


def test_build_plist_schedules_daily_run_and_rejects_bad_time():
    plist = schedule.build_plist(9, 30)

    assert plist["StartCalendarInterval"] == {"Hour": 9, "Minute": 30}
    assert plist["ProgramArguments"][-3:] == ["-m", "autopilot", "run"]
    with pytest.raises(ValueError):
        schedule.build_plist(24, 0)


def test_upload_pending_with_only_id_leaves_other_videos_pending(history):
    history.add_rendered("a", "/a.mp4", {"title": "a"})
    wanted = history.add_rendered("b", "/b.mp4", {"title": "b"})

    uploaded = upload_pending(SETTINGS, history, upload=lambda p, m, s: "yt-b", only_id=wanted)

    assert uploaded == ["yt-b"]
    assert [record.topic for record in history.pending_uploads()] == ["a"]


def test_build_youtube_metadata_lists_real_image_sources_before_hashtags():
    social = {"title": "T", "caption": "Cap.", "hashtags": ["#art"]}

    metadata = build_youtube_metadata(social, "topic", ("Starry Night - http://c/x",))

    assert metadata["description"] == (
        "Cap.\n\nImages (public domain):\nStarry Night - http://c/x\n\n#art #Shorts"
    )


# --- delete after upload ----------------------------------------------------

from autopilot import cleanup  # noqa: E402


def test_upload_pending_calls_after_upload_only_for_videos_youtube_accepted(history):
    history.add_rendered("a", "/a.mp4", {"title": "a"})
    history.add_rendered("b", "/b.mp4", {"title": "b"})
    cleaned = []

    def upload(path, metadata, settings):
        if path == "/a.mp4":
            raise OSError("network down")
        return "yt123"

    upload_pending(SETTINGS, history, upload=upload, after_upload=cleaned.append)

    assert cleaned == ["/b.mp4"]


def test_remove_work_dir_deletes_a_generated_videos_task_folder(tmp_path):
    tasks, clips = tmp_path / "tasks", tmp_path / "clips"
    video = tasks / "abc" / "final-1.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"x")
    (tasks / "other").mkdir()

    assert cleanup.remove_work_dir(str(video), tasks, clips) is True
    assert not video.parent.exists() and (tasks / "other").exists()


def test_remove_work_dir_deletes_a_clip_folder_and_its_empty_parent(tmp_path):
    tasks, clips = tmp_path / "tasks", tmp_path / "clips"
    video = clips / "vid" / "120" / "final.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"x")

    assert cleanup.remove_work_dir(str(video), tasks, clips) is True
    assert not (clips / "vid").exists() and clips.exists()


def test_remove_work_dir_refuses_folders_outside_pipeline_storage(tmp_path):
    video = tmp_path / "Movies" / "holiday.mp4"
    video.parent.mkdir()
    video.write_bytes(b"x")

    assert cleanup.remove_work_dir(str(video), tmp_path / "tasks", tmp_path / "clips") is False
    assert video.exists()
