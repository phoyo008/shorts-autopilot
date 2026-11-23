"""Unit tests for the clipper (no yt-dlp, ffmpeg, or LLM)."""

import json

import pytest

from autopilot.clipper import run as clipper_run
from autopilot.clipper.highlights import (
    HighlightError,
    build_highlight_prompt,
    parse_highlights,
)
from autopilot.clipper.render_clip import build_ass, build_video_filter
from autopilot.clipper.run import (
    ClipRequest,
    build_clip_metadata,
    check_source,
    used_video_ids,
)
from autopilot.clipper.transcript import (
    Word,
    parse_json3,
    transcript_lines,
    words_between,
)
from autopilot.clipper.youtube_source import (
    SourceError,
    VideoInfo,
    is_creative_commons,
    parse_video_info,
)
from autopilot.history import History

CC_INFO = VideoInfo(
    id="abc123",
    url="https://www.youtube.com/watch?v=abc123",
    title="Deep Sea Lecture",
    channel="Ocean Lab",
    duration=3600,
    license="Creative Commons Attribution license (reuse allowed)",
)
STANDALONE_OK = json.dumps({"standalone": True, "reason": "complete thought"})


def _writer(highlights: str, standalone: str = STANDALONE_OK):
    """Fake script writer: highlight picks for one prompt, a verdict for the other."""

    def generate(prompt: str) -> str:
        return standalone if "Words spoken in the clip" in prompt else highlights

    return generate


STANDARD_INFO = VideoInfo(
    id="xyz", url="u", title="t", channel="c", duration=3600, license=""
)


def _words(count, spacing=0.5):
    return [Word(text=f"w{i}", start=i * spacing, end=(i + 1) * spacing) for i in range(count)]


# --- source -----------------------------------------------------------------


def test_parse_video_info_reads_license_and_builds_url_when_missing():
    info = parse_video_info({"id": "abc", "title": "T", "uploader": "U", "duration": 90})

    assert info.url == "https://www.youtube.com/watch?v=abc"
    assert info.channel == "U" and info.license == ""


def test_parse_video_info_raises_without_id():
    with pytest.raises(SourceError):
        parse_video_info({"title": "no id"})


def test_is_creative_commons_only_accepts_cc_license():
    assert is_creative_commons(CC_INFO)
    assert not is_creative_commons(STANDARD_INFO)


def test_check_source_rejects_standard_license_unless_own_video():
    assert "Creative Commons" in check_source(STANDARD_INFO, ClipRequest(count=1, url="u"))
    assert check_source(STANDARD_INFO, ClipRequest(count=1, url="u", own_video=True)) is None


def test_check_source_rejects_short_search_results_but_not_explicit_urls():
    short = VideoInfo(**{**CC_INFO.__dict__, "duration": 60})

    assert "duration" in check_source(short, ClipRequest(count=1, query="q"))
    assert check_source(short, ClipRequest(count=1, url="u")) is None


# --- transcript -------------------------------------------------------------


def test_parse_json3_uses_per_word_offsets_from_auto_captions():
    data = {"events": [{"tStartMs": 1000, "dDurationMs": 4000, "segs": [
        {"utf8": "hello"}, {"utf8": " world", "tOffsetMs": 500}, {"utf8": "\n"},
    ]}]}

    words = parse_json3(data)

    assert [(w.text, w.start) for w in words] == [("hello", 1.0), ("world", 1.5)]
    assert words[0].end == 1.5


def test_parse_json3_spreads_words_of_a_manual_caption_line_evenly():
    data = {"events": [{"tStartMs": 0, "dDurationMs": 2000, "segs": [{"utf8": "one two"}]}]}

    words = parse_json3(data)

    assert [(w.text, w.start) for w in words] == [("one", 0.0), ("two", 1.0)]


def test_parse_json3_caps_word_duration_across_a_long_pause():
    data = {"events": [
        {"tStartMs": 0, "dDurationMs": 100, "segs": [{"utf8": "before"}]},
        {"tStartMs": 30000, "dDurationMs": 100, "segs": [{"utf8": "after"}]},
    ]}

    assert parse_json3(data)[0].end == 1.2


def test_transcript_lines_groups_words_into_5_second_buckets():
    words = [Word("a", 1, 2), Word("b", 4, 5), Word("c", 16, 17)]

    assert transcript_lines(words) == ["[0] a b", "[15] c"]


def test_words_between_includes_start_and_excludes_end():
    words = _words(10, spacing=1)

    assert [w.text for w in words_between(words, 2, 4)] == ["w2", "w3"]


# --- highlights -------------------------------------------------------------


def test_build_highlight_prompt_contains_timestamped_transcript():
    prompt = build_highlight_prompt("My Talk", [Word("hello", 16, 17)], 2)

    assert "[15] hello" in prompt and "My Talk" in prompt


def test_parse_highlights_snaps_to_word_boundaries_and_keeps_fields():
    words = _words(400)  # 200 seconds of speech
    response = json.dumps([
        {"start": 10.2, "end": 50.1, "title": "Hook", "caption": "c", "hashtags": ["#a", "bad tag"]}
    ])

    [highlight] = parse_highlights(response, words, 3)

    assert highlight.start == 10.5 and highlight.end == pytest.approx(50.8)
    assert highlight.title == "Hook" and highlight.hashtags == ("#a",)


def test_parse_highlights_cuts_on_the_quoted_first_and_last_words():
    words = _words(400)  # word i is "w{i}" and starts at i * 0.5 seconds
    response = json.dumps([{
        "start": 10, "end": 48, "title": "Hook",
        "first_words": "w23 w24 w25 w26", "last_words": "W97, w98 w99.",
    }])

    [highlight] = parse_highlights(response, words, 1)

    assert highlight.start == 11.5
    assert highlight.end == pytest.approx(50.3)  # end of w99 plus padding


def test_highlight_words_stop_at_the_last_word_despite_the_audio_padding():
    from autopilot.clipper.highlights import highlight_words

    words = _words(400)
    response = json.dumps([{
        "start": 10, "end": 48, "title": "Hook",
        "first_words": "w23 w24 w25 w26", "last_words": "w97 w98 w99",
    }])
    [highlight] = parse_highlights(response, words, 1)

    spoken = highlight_words(words, highlight)

    assert spoken[0].text == "w23" and spoken[-1].text == "w99"


def test_parse_highlights_falls_back_to_the_times_when_a_quote_is_not_found():
    response = json.dumps([{
        "start": 10.2, "end": 50.1, "title": "Hook", "first_words": "not in the transcript",
    }])

    [highlight] = parse_highlights(response, _words(400), 1)

    assert highlight.start == 10.5


def test_parse_highlights_caps_clip_at_59_seconds():
    response = json.dumps([{"start": 0, "end": 150, "title": "Long"}])

    [highlight] = parse_highlights(response, _words(400), 1)

    assert highlight.end - highlight.start <= 59


def test_parse_highlights_drops_overlapping_and_malformed_items():
    response = json.dumps([
        {"start": 0, "end": 40, "title": "First"},
        {"start": 30, "end": 70, "title": "Overlaps first"},
        {"start": "x", "end": 90, "title": "Bad start"},
        {"start": 100, "end": 140, "title": ""},
        {"start": 100, "end": 140, "title": "Second"},
    ])

    highlights = parse_highlights(response, _words(400), 5)

    assert [h.title for h in highlights] == ["First", "Second"]


@pytest.mark.parametrize(
    "response",
    ["Error: quota", "no json", "[]", '[{"start": 0, "end": 5, "title": "Too short"}]'],
)
def test_parse_highlights_raises_when_nothing_usable(response):
    with pytest.raises(HighlightError):
        parse_highlights(response, _words(400), 3)


# --- captions / render ------------------------------------------------------


def test_build_ass_times_words_relative_to_clip_start_and_strips_markup():
    ass = build_ass([Word("{\\b1}Hi", 100.0, 100.5), Word("there", 100.5, 101.25)], 100.0)

    assert "Dialogue: 0,0:00:00.00,0:00:00.50,Word,b1Hi" in ass
    assert "Dialogue: 0,0:00:00.50,0:00:01.25,Word,there" in ass


def test_build_video_filter_crops_to_vertical_and_escapes_path(tmp_path):
    video_filter = build_video_filter(tmp_path / "a:b.ass")

    assert video_filter.startswith("crop='min(iw,ih*9/16)':ih,scale=1080:1920")
    assert "a\\:b.ass" in video_filter


# --- orchestration ----------------------------------------------------------


def test_build_clip_metadata_credits_creator_between_caption_and_hashtags():
    from autopilot.clipper.highlights import Highlight

    highlight = Highlight(0, 30, "Hook", "A caption.", ("#ocean",))

    metadata = build_clip_metadata(highlight, CC_INFO, own_video=False)

    caption, credit, hashtags = metadata["description"].split("\n\n")
    assert caption == "A caption." and hashtags == "#ocean #Shorts"
    assert 'Clip from "Deep Sea Lecture" by Ocean Lab' in credit
    assert CC_INFO.url in credit and "creativecommons.org" in credit


def test_build_clip_metadata_omits_credit_for_own_video():
    from autopilot.clipper.highlights import Highlight

    metadata = build_clip_metadata(Highlight(0, 30, "Hook", "Cap.", ()), CC_INFO, own_video=True)

    assert "Clip from" not in metadata["description"]


def test_used_video_ids_reads_only_clip_topics(tmp_path):
    history = History(tmp_path / "h.sqlite3")
    history.add_rendered("clip:abc123:40", "/a.mp4", {})
    history.add_rendered("Why is Mars red?", "/b.mp4", {})

    assert used_video_ids(history) == {"abc123"}


def test_make_clips_skips_non_cc_video_and_clips_the_next_one(tmp_path, monkeypatch):
    history = History(tmp_path / "h.sqlite3")
    words = _words(800)
    infos = {"u1": STANDARD_INFO, "u2": CC_INFO}
    source = clipper_run.youtube_source
    monkeypatch.setattr(source, "search_cc_video_urls", lambda query, limit: ["u1", "u2"])
    monkeypatch.setattr(source, "fetch_video_info", lambda url: infos[url])
    monkeypatch.setattr(source, "fetch_captions", lambda url: {})
    monkeypatch.setattr(clipper_run, "parse_json3", lambda data: words)
    monkeypatch.setattr(clipper_run, "CLIPS_DIR", tmp_path / "clips")

    def fake_cut(info, clip_words, highlight, curator_model=""):
        output = tmp_path / "clips" / info.id / "final.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"")
        return clipper_run.CutResult(output)

    monkeypatch.setattr(clipper_run, "_cut_one", fake_cut)
    response = json.dumps([{"start": 10, "end": 50, "title": "Hook", "caption": "c"}])

    rendered = clipper_run.make_clips(
        ClipRequest(count=1, query="ocean"), history, _writer(response)
    )

    assert len(rendered) == 1 and "abc123" in rendered[0]
    assert history.recent_topics() == ["clip:abc123:10"]


def test_make_clips_raises_when_no_source_is_usable(tmp_path, monkeypatch):
    source = clipper_run.youtube_source
    monkeypatch.setattr(source, "search_cc_video_urls", lambda query, limit: ["u1"])
    monkeypatch.setattr(source, "fetch_video_info", lambda url: STANDARD_INFO)

    with pytest.raises(clipper_run.ClipperError):
        clipper_run.make_clips(
            ClipRequest(count=1, query="q"), History(tmp_path / "h.sqlite3"), lambda p: "[]"
        )


def test_check_source_rejects_search_results_from_untrusted_channels():
    request = ClipRequest(count=1, query="q", trusted_channels=("NASA",))

    assert "trusted_channels" in check_source(CC_INFO, request)
    assert check_source(CC_INFO, ClipRequest(count=1, query="q", trusted_channels=("ocean lab",))) is None


# --- framing ----------------------------------------------------------------

from autopilot.clipper import framing  # noqa: E402
from autopilot.clipper.framing import (  # noqa: E402
    CropPlan,
    FramingError,
    Shot,
    ShotFraming,
    VideoSize,
    build_shots,
    choose_center,
    crop_x,
    parse_cut_off,
    parse_faces,
    parse_scene_times,
)

WIDE = VideoSize(width=1280, height=720, duration=40.0)


def _faces(*spans):
    return json.dumps({"faces": [{"bbox_2d": [left, 10, right, 200]} for left, right in spans]})


def test_video_size_gives_an_even_nine_by_sixteen_window():
    assert WIDE.crop_width == 404 and WIDE.needs_crop
    assert not VideoSize(1080, 1920, 10.0).needs_crop


def test_crop_x_follows_the_face_and_stays_inside_the_picture():
    assert crop_x(None, WIDE) == 438
    assert crop_x(0.25, WIDE) == 118
    assert crop_x(0.02, WIDE) == 0
    assert crop_x(0.99, WIDE) == 876


def test_build_shots_folds_very_short_shots_into_their_neighbour():
    shots = build_shots([6.5, 6.9, 14.0, 23.6], 24.0)

    assert shots == [Shot(0.0, 6.5), Shot(6.5, 14.0), Shot(14.0, 24.0)]


def test_build_shots_splits_a_long_shot_that_may_hide_soft_transitions():
    assert build_shots([], 24.0) == [Shot(0.0, 8.0), Shot(8.0, 16.0), Shot(16.0, 24.0)]


def test_parse_scene_times_reads_showinfo_lines():
    output = "[Parsed_showinfo] n:0 pts:200 pts_time:6.666667 x\n[..] pts_time:17.1 y"

    assert parse_scene_times(output) == [6.666667, 17.1]


def test_parse_faces_converts_model_pixels_to_shares_of_the_source_width():
    assert parse_faces(_faces((320, 640)), WIDE) == [(0.25, 0.5)]


def test_parse_faces_undoes_the_side_bars_of_a_narrower_source():
    # A 960x720 source sits in the middle 960 px of the 1280 px model canvas.
    faces = parse_faces(_faces((160, 640)), VideoSize(960, 720, 10.0))

    assert faces == [(0.0, 0.5)]


@pytest.mark.parametrize("reply", ["nope", "{}", '{"faces": [{"bbox_2d": [1]}]}'])
def test_parse_faces_raises_on_unexpected_reply(reply):
    with pytest.raises(FramingError):
        parse_faces(reply, WIDE)


def test_choose_center_is_none_without_faces():
    assert choose_center([], WIDE) is None


def test_choose_center_keeps_two_close_faces_together():
    assert choose_center([(0.10, 0.20), (0.25, 0.35)], WIDE) == pytest.approx(0.225)


def test_choose_center_picks_the_biggest_face_when_they_are_too_far_apart():
    assert choose_center([(0.05, 0.10), (0.60, 0.80)], WIDE) == pytest.approx(0.70)


def test_parse_cut_off_reads_the_verdict_and_rejects_garbage():
    assert parse_cut_off('{"person": true, "cut_off": true}') is True
    assert parse_cut_off('{"person": false, "cut_off": false}') is False
    for reply in ("not json", '{"cut_off": "false"}', "[]"):
        with pytest.raises(FramingError):
            parse_cut_off(reply)


def _plan_with(monkeypatch, tmp_path, faces_by_call, cut_off_by_call):
    """Run plan_crop on one 40s shot with scripted model answers."""
    monkeypatch.setattr(framing, "probe_video", lambda section: WIDE)
    monkeypatch.setattr(framing, "_detector_samples", lambda section: None)
    monkeypatch.setattr(framing, "detect_shots", lambda section, duration: [Shot(0.0, 40.0)])
    monkeypatch.setattr(framing, "grab_frame", lambda section, at, video_filter, dest: dest)
    faces, verdicts = iter(faces_by_call), iter(cut_off_by_call)

    def fake_ask(model, prompt, frame):
        if prompt == framing.LOCATE_PROMPT:
            return next(faces)
        return json.dumps({"cut_off": next(verdicts)})

    monkeypatch.setattr(framing.curator, "ask_vision_model", fake_ask)
    return framing.plan_crop(tmp_path / "section.mp4", "model").shots[0]


LEFT = _faces((256, 448))  # centred on 27.5% of the width
RIGHT = _faces((512, 704))  # centred on 47.5%


def test_plan_crop_holds_the_window_on_an_off_centre_speaker_who_stays_put(tmp_path, monkeypatch):
    shot = _plan_with(monkeypatch, tmp_path, [LEFT, LEFT, LEFT], [False, False])

    assert len(shot.track) == 1 and shot.center_at(33.0) == pytest.approx(0.275)
    assert not shot.fit


def test_plan_crop_follows_a_speaker_who_moves_during_the_shot(tmp_path, monkeypatch):
    shot = _plan_with(monkeypatch, tmp_path, [LEFT, LEFT, RIGHT], [False, False])

    assert [at for at, _ in shot.track] == [4.0, 20.0, 36.0]
    assert shot.center_at(0.0) == pytest.approx(0.275)
    assert shot.center_at(28.0) == pytest.approx(0.375)
    assert shot.center_at(40.0) == pytest.approx(0.475)


def test_plan_crop_adds_a_track_point_where_the_check_found_a_cut_face(tmp_path, monkeypatch):
    shot = _plan_with(monkeypatch, tmp_path, [LEFT, LEFT, LEFT, RIGHT], [True, False, False])

    assert shot.center_at(12.0) == pytest.approx(0.475) and not shot.fit


def test_plan_crop_shows_the_whole_frame_when_the_fix_still_cuts_a_face(tmp_path, monkeypatch):
    shot = _plan_with(monkeypatch, tmp_path, [LEFT, LEFT, LEFT, RIGHT], [True, True])

    assert shot.fit


def test_plan_crop_relocates_a_speaker_missed_on_the_first_look(tmp_path, monkeypatch):
    shot = _plan_with(monkeypatch, tmp_path, [_faces(), LEFT], [True, False, False])

    assert shot.track == ((12.0, pytest.approx(0.275)),) and not shot.fit


def test_plan_crop_keeps_the_centre_when_no_face_is_ever_found(tmp_path, monkeypatch):
    shot = _plan_with(monkeypatch, tmp_path, [_faces(), _faces()], [True])

    assert shot.track == () and not shot.fit


def test_plan_crop_turns_a_curator_failure_into_a_framing_error(tmp_path, monkeypatch):
    monkeypatch.setattr(framing, "probe_video", lambda section: WIDE)
    monkeypatch.setattr(framing, "_detector_samples", lambda section: None)
    monkeypatch.setattr(framing, "detect_shots", lambda section, duration: [Shot(0.0, 40.0)])
    monkeypatch.setattr(framing, "grab_frame", lambda section, at, video_filter, dest: dest)

    def broken(model, prompt, frame):
        raise framing.curator.CuratorError("Ollama request failed")

    monkeypatch.setattr(framing.curator, "ask_vision_model", broken)

    with pytest.raises(FramingError):
        framing.plan_crop(tmp_path / "section.mp4", "model")


def test_build_video_filter_moves_the_crop_shot_by_shot(tmp_path):
    plan = CropPlan(
        WIDE, (ShotFraming(Shot(0.0, 6.5)), ShotFraming(Shot(6.5, 40.0), ((20.0, 0.25),)))
    )

    video_filter = build_video_filter(tmp_path / "a.ass", plan)

    assert video_filter.startswith("crop=404:720:x='if(lt(t,6.492),438,118)':y=0,scale=1080:1920")
    assert "overlay" not in video_filter


def test_build_video_filter_glides_between_track_points_inside_a_shot(tmp_path):
    plan = CropPlan(WIDE, (ShotFraming(Shot(0.0, 40.0), ((10.0, 0.25), (30.0, 0.5))),))

    video_filter = build_video_filter(tmp_path / "a.ass", plan)

    assert "x='lerp(118,438,clip((t-10.000)/20.000,0,1))'" in video_filter


def test_build_video_filter_ignores_a_track_point_at_the_same_moment(tmp_path):
    plan = CropPlan(WIDE, (ShotFraming(Shot(0.0, 40.0), ((10.0, 0.25), (10.0, 0.5))),))

    video_filter = build_video_filter(tmp_path / "a.ass", plan)

    assert "x='118'" in video_filter


def test_build_video_filter_shows_fit_shots_whole_over_a_blur(tmp_path):
    plan = CropPlan(
        WIDE,
        (
            ShotFraming(Shot(0.0, 6.5), ((3.0, 0.25),)),
            ShotFraming(Shot(6.5, 40.0), ((20.0, 0.5),), fit=True),
        ),
    )

    video_filter = build_video_filter(tmp_path / "a.ass", plan)

    assert "boxblur" in video_filter
    assert "overlay=enable='gte(t,6.492)*lt(t,39.992)'" in video_filter


def test_plan_framing_holds_the_clip_when_the_curator_is_not_running(tmp_path, monkeypatch):
    monkeypatch.setattr(clipper_run.curator, "is_available", lambda model: False)

    assert clipper_run._plan_framing(tmp_path / "s.mp4", "model") == (None, True)
    assert clipper_run._plan_framing(tmp_path / "s.mp4", "") == (None, False)


def test_make_clips_records_an_unchecked_clip_as_needs_review(tmp_path, monkeypatch):
    history = History(tmp_path / "h.sqlite3")
    source = clipper_run.youtube_source
    monkeypatch.setattr(source, "search_cc_video_urls", lambda query, limit: ["u2"])
    monkeypatch.setattr(source, "fetch_video_info", lambda url: CC_INFO)
    monkeypatch.setattr(source, "fetch_captions", lambda url: {})
    monkeypatch.setattr(clipper_run, "parse_json3", lambda data: _words(800))

    def unchecked_cut(info, clip_words, highlight, curator_model=""):
        output = tmp_path / "final.mp4"
        output.write_bytes(b"")
        return clipper_run.CutResult(output, needs_review=True)

    monkeypatch.setattr(clipper_run, "_cut_one", unchecked_cut)
    response = json.dumps([{"start": 10, "end": 50, "title": "Hook", "caption": "c"}])

    clipper_run.make_clips(ClipRequest(count=1, query="q"), history, _writer(response))

    assert history.pending_uploads() == []


# --- content check ----------------------------------------------------------

from autopilot.clipper import content_check  # noqa: E402
from autopilot.clipper.framing import ContentRejected, person_share  # noqa: E402
from autopilot.clipper.highlights import build_standalone_prompt, parse_standalone  # noqa: E402


def test_person_share_is_the_running_time_with_a_face_on_screen():
    framings = [
        ShotFraming(Shot(0.0, 10.0)),
        ShotFraming(Shot(10.0, 40.0), ((20.0, 0.3),)),
    ]

    assert person_share(framings) == pytest.approx(0.75)
    assert person_share([]) == 0.0


def test_plan_crop_stops_when_the_content_check_rejects_the_clip(tmp_path, monkeypatch):
    monkeypatch.setattr(framing, "probe_video", lambda section: WIDE)
    monkeypatch.setattr(framing, "_detector_samples", lambda section: None)
    monkeypatch.setattr(framing, "detect_shots", lambda section, duration: [Shot(0.0, 40.0)])
    monkeypatch.setattr(framing, "grab_frame", lambda section, at, video_filter, dest: dest)
    monkeypatch.setattr(framing.curator, "ask_vision_model", lambda model, prompt, frame: _faces())

    def reject(framings, ask, work_dir):
        raise ContentRejected("pictures do not fit")

    with pytest.raises(ContentRejected):
        framing.plan_crop(tmp_path / "section.mp4", "model", reject)


def test_plan_crop_shows_the_whole_frame_when_a_title_is_cut_off(tmp_path, monkeypatch):
    monkeypatch.setattr(framing, "probe_video", lambda section: WIDE)
    monkeypatch.setattr(framing, "_detector_samples", lambda section: None)
    monkeypatch.setattr(framing, "detect_shots", lambda section, duration: [Shot(0.0, 40.0)])
    monkeypatch.setattr(framing, "grab_frame", lambda section, at, video_filter, dest: dest)

    def ask(model, prompt, frame):
        if prompt == framing.LOCATE_PROMPT:
            return _faces()
        return json.dumps({"cut_off": False, "text_cut_off": True})

    monkeypatch.setattr(framing.curator, "ask_vision_model", ask)

    assert framing.plan_crop(tmp_path / "section.mp4", "model").shots[0].fit


def _scene(score):
    return json.dumps({"score": score, "reason": "r", "better_image": "b"})


def _content_verdict(tmp_path, monkeypatch, framings, scores):
    monkeypatch.setattr(content_check, "grab_frame", lambda section, at, video_filter, dest: dest)
    replies = iter(_scene(score) for score in scores)
    words = [Word(f"w{i}", float(i), i + 0.9) for i in range(40)]
    check = content_check.matching_visuals_check(words, 0.0, "Mars", tmp_path / "s.mp4")
    check(framings, lambda prompt, frame: next(replies), tmp_path)


def test_content_check_accepts_a_speaker_plus_footage_that_fits_the_words(tmp_path, monkeypatch):
    framings = [
        ShotFraming(Shot(0.0, 10.0)),
        ShotFraming(Shot(10.0, 30.0), ((20.0, 0.3),)),
        ShotFraming(Shot(30.0, 40.0)),
    ]

    _content_verdict(tmp_path, monkeypatch, framings, [4, 3])


def test_content_check_rejects_a_voice_over_unrelated_pictures(tmp_path, monkeypatch):
    framings = [ShotFraming(Shot(0.0, 20.0)), ShotFraming(Shot(20.0, 40.0), ((30.0, 0.3),))]

    with pytest.raises(ContentRejected, match="50%"):
        _content_verdict(tmp_path, monkeypatch, framings, [1])


def test_content_check_tolerates_one_short_mismatched_shot(tmp_path, monkeypatch):
    framings = [ShotFraming(Shot(0.0, 8.0)), ShotFraming(Shot(8.0, 40.0))]

    _content_verdict(tmp_path, monkeypatch, framings, [2, 4])


def test_standalone_prompt_carries_only_the_clip_words():
    prompt = build_standalone_prompt([Word("Honey", 0, 1), Word("never", 1, 2)])

    assert "Honey never" in prompt


def test_parse_standalone_reads_the_verdict_and_rejects_garbage():
    assert parse_standalone('ok {"standalone": false, "reason": "starts mid-thought"}') == (
        False,
        "starts mid-thought",
    )
    good = {"standalone": True, "teaches": "Honey never spoils", "interest": 5, "reason": "r"}
    assert parse_standalone(json.dumps(good)) == (True, "Honey never spoils")
    dull = {**good, "interest": 3}
    assert parse_standalone(json.dumps(dull))[0] is False
    assert parse_standalone(json.dumps({**good, "teaches": ""}))[0] is False
    for reply in ("nope", '{"standalone": "yes"}'):
        with pytest.raises(HighlightError):
            parse_standalone(reply)


def _clip_setup(tmp_path, monkeypatch, urls):
    source = clipper_run.youtube_source
    monkeypatch.setattr(source, "search_cc_video_urls", lambda query, limit: urls)
    monkeypatch.setattr(source, "fetch_video_info", lambda url: CC_INFO)
    monkeypatch.setattr(source, "fetch_captions", lambda url: {})
    monkeypatch.setattr(clipper_run, "parse_json3", lambda data: _words(800))
    return History(tmp_path / "h.sqlite3")


TWO_MOMENTS = json.dumps(
    [
        {"start": 10, "end": 50, "title": "First", "caption": "c"},
        {"start": 100, "end": 140, "title": "Second", "caption": "c"},
    ]
)


def test_make_clips_skips_a_moment_that_needs_context_and_cuts_the_next(tmp_path, monkeypatch):
    history = _clip_setup(tmp_path, monkeypatch, ["u1"])
    verdicts = iter(['{"standalone": false, "reason": "mid-thought"}', STANDALONE_OK])
    cut_starts = []

    def fake_cut(info, clip_words, highlight, curator_model=""):
        cut_starts.append(highlight.start)
        output = tmp_path / "final.mp4"
        output.write_bytes(b"")
        return clipper_run.CutResult(output)

    monkeypatch.setattr(clipper_run, "_cut_one", fake_cut)

    def generate(prompt):
        return next(verdicts) if "Words spoken in the clip" in prompt else TWO_MOMENTS

    rendered = clipper_run.make_clips(ClipRequest(count=1, query="q"), history, generate)

    assert len(rendered) == 1 and cut_starts == [100.0]


def test_make_clips_moves_to_the_next_video_when_the_curator_rejects_the_footage(
    tmp_path, monkeypatch
):
    history = _clip_setup(tmp_path, monkeypatch, ["u1", "u2"])
    calls = []

    def picky_cut(info, clip_words, highlight, curator_model=""):
        calls.append(highlight.start)
        if len(calls) <= 2:
            raise ContentRejected("a person is on screen for only 10% of the clip")
        output = tmp_path / "final.mp4"
        output.write_bytes(b"")
        return clipper_run.CutResult(output)

    monkeypatch.setattr(clipper_run, "_cut_one", picky_cut)

    rendered = clipper_run.make_clips(ClipRequest(count=1, query="q"), history, _writer(TWO_MOMENTS))

    assert len(rendered) == 1 and len(calls) == 3


def test_make_clips_gives_up_after_too_many_rejected_clips(tmp_path, monkeypatch):
    history = _clip_setup(tmp_path, monkeypatch, [f"u{n}" for n in range(10)])

    def never(info, clip_words, highlight, curator_model=""):
        raise ContentRejected("no person on screen")

    monkeypatch.setattr(clipper_run, "_cut_one", never)

    with pytest.raises(clipper_run.ClipperError, match="content check rejected"):
        clipper_run.make_clips(ClipRequest(count=1, query="q"), history, _writer(TWO_MOMENTS))


# --- Apple face detector ----------------------------------------------------

from autopilot.clipper import faces  # noqa: E402
from autopilot.clipper.framing import track_from_samples  # noqa: E402


def test_keep_real_faces_drops_unsure_and_tiny_detections():
    found = [(0.2, 0.4, 0.9), (0.5, 0.7, 0.2), (0.80, 0.81, 0.9), (-0.05, 0.1, 0.9)]

    assert faces.keep_real_faces(found) == [(0.2, 0.4), (0.0, 0.1)]


def test_track_from_samples_holds_still_on_a_speaker_who_does_not_move():
    samples = [faces.Sample(at / 2, ((0.20, 0.36),)) for at in range(20)]

    track = track_from_samples(Shot(0.0, 10.0), samples, WIDE)

    assert len(track) == 1 and track[0][1] == pytest.approx(0.28)


def test_track_from_samples_follows_a_speaker_second_by_second():
    samples = [
        faces.Sample(at / 2, ((0.20 + at * 0.02, 0.36 + at * 0.02),)) for at in range(20)
    ]

    track = track_from_samples(Shot(0.0, 10.0), samples, WIDE)

    assert len(track) == 10
    assert track[0][1] < track[-1][1] and track[-1][1] == pytest.approx(0.65)


def test_track_from_samples_ignores_other_shots_and_stray_detections():
    samples = [
        faces.Sample(at / 2, ((0.2, 0.36),) if at in (3, 30) else ()) for at in range(40)
    ]

    assert track_from_samples(Shot(0.0, 10.0), samples, WIDE) == ()


def test_plan_crop_uses_the_detector_and_skips_the_vision_model_for_face_shots(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(framing, "probe_video", lambda section: WIDE)
    monkeypatch.setattr(framing, "detect_shots", lambda section, duration: [Shot(0.0, 10.0)])
    samples = [faces.Sample(at / 2, ((0.20, 0.36),)) for at in range(20)]
    monkeypatch.setattr(framing, "_detector_samples", lambda section: samples)

    def no_model(model, prompt, frame):
        raise AssertionError("the vision model should not be asked about a measured shot")

    monkeypatch.setattr(framing.curator, "ask_vision_model", no_model)

    [shot] = framing.plan_crop(tmp_path / "section.mp4", "model").shots

    assert shot.center_at(5.0) == pytest.approx(0.28) and not shot.fit


def test_keep_titles_keeps_big_words_and_drops_captions_and_noise():
    found = [(0.1, 0.9, 0.14, "Experiment"), (0.4, 0.6, 0.02, "called"), (0.3, 0.9, 0.7, "?")]

    assert faces.keep_titles(found) == [(0.1, 0.9)]


def test_plan_crop_shows_a_title_card_whole_without_asking_the_vision_model(tmp_path, monkeypatch):
    monkeypatch.setattr(framing, "probe_video", lambda section: WIDE)
    monkeypatch.setattr(
        framing, "detect_shots", lambda section, duration: [Shot(0.0, 5.0), Shot(5.0, 10.0)]
    )
    samples = [
        faces.Sample(at / 2, titles=((0.1, 0.9),) if at < 10 else ((0.40, 0.60),))
        for at in range(20)
    ]
    monkeypatch.setattr(framing, "_detector_samples", lambda section: samples)

    def no_model(model, prompt, frame):
        raise AssertionError("the vision model should not be asked")

    monkeypatch.setattr(framing.curator, "ask_vision_model", no_model)

    wide_title, narrow_title = framing.plan_crop(tmp_path / "section.mp4", "model").shots

    assert wide_title.fit and not narrow_title.fit


# --- NASA source ------------------------------------------------------------

from autopilot.clipper import nasa_source  # noqa: E402
from autopilot.clipper.transcript import parse_srt_words  # noqa: E402

NASA_INFO = VideoInfo(
    id="nasa-Mars-Doc", url="https://images.nasa.gov/details/Mars%20Doc", title="Mars Doc",
    channel="NASA", duration=1700, license=nasa_source.PUBLIC_DOMAIN_LICENSE,
)


def test_parse_srt_words_spreads_each_lines_words_over_its_time():
    srt = "1\n00:00:01,000 --> 00:00:03,000\n<i>Mars is</i>\ncold today\n\n2\n00:01:00,500 --> 00:01:01,000\nYes\n"

    words = parse_srt_words(srt)

    assert [word.text for word in words] == ["Mars", "is", "cold", "today", "Yes"]
    assert words[2].start == pytest.approx(2.0) and words[2].end == pytest.approx(2.5)
    assert words[4].start == pytest.approx(60.5)


def test_nasa_ids_are_read_from_both_address_forms_and_made_folder_safe():
    assert nasa_source.is_nasa("nasa:Mars - The Search") and not nasa_source.is_nasa("https://youtu.be/x")
    assert nasa_source.nasa_id_of("nasa:Mars - The Search") == "Mars - The Search"
    assert nasa_source.nasa_id_of("https://images.nasa.gov/details/Mars%20Doc") == "Mars Doc"
    assert nasa_source.safe_id("Mars - The Search: Begins") == "nasa-Mars-The-Search-Begins"


def test_pick_assets_prefers_the_large_rendition_and_needs_captions():
    base = "http://images-assets.nasa.gov/video/A B/A B"
    hrefs = [f"{base}~orig.mp4", f"{base}~large.mp4", f"{base}~small.mp4", f"{base}.srt"]

    video, captions = nasa_source.pick_assets(hrefs)

    assert video == "https://images-assets.nasa.gov/video/A%20B/A%20B~large.mp4"
    assert captions.endswith("A%20B.srt")
    with pytest.raises(SourceError, match="captions"):
        nasa_source.pick_assets([f"{base}~orig.mp4"])


def test_nasa_footage_passes_the_licence_check_and_gets_a_public_domain_credit():
    from autopilot.clipper.highlights import Highlight

    assert check_source(NASA_INFO, ClipRequest(count=1, url=NASA_INFO.url)) is None
    highlight = Highlight(start=1, end=40, title="t", caption="c", hashtags=("#Mars",))

    description = build_clip_metadata(highlight, NASA_INFO, own_video=False)["description"]

    assert "NASA footage, public domain" in description and "Creative Commons" not in description


# --- downloads that are not working -----------------------------------------

from autopilot.clipper import youtube_source  # noqa: E402
from autopilot.clipper.youtube_source import DownloadFailed  # noqa: E402


class _Completed:
    def __init__(self, returncode, stderr):
        self.returncode, self.stderr, self.stdout = returncode, stderr, ""


@pytest.mark.parametrize(
    "stderr",
    [
        "ERROR: [youtube] abc: Sign in to confirm you\u2019re not a bot.",
        "ERROR: Unable to download video subtitles for 'en': HTTP Error 429: Too Many Requests",
    ],
)
def test_yt_dlp_block_raises_download_failed_not_a_skippable_error(monkeypatch, stderr):
    monkeypatch.setattr(
        youtube_source.subprocess, "run", lambda *args, **kwargs: _Completed(1, stderr)
    )

    with pytest.raises(DownloadFailed, match="refusing downloads"):
        youtube_source.fetch_video_info("https://www.youtube.com/watch?v=abc")


def test_yt_dlp_ordinary_failure_is_still_a_skippable_source_error(monkeypatch):
    monkeypatch.setattr(
        youtube_source.subprocess,
        "run",
        lambda *args, **kwargs: _Completed(1, "ERROR: [youtube] abc: Video unavailable"),
    )

    with pytest.raises(SourceError):
        youtube_source.fetch_video_info("https://www.youtube.com/watch?v=abc")


def test_make_clips_stops_at_once_when_youtube_blocks_and_tries_no_other_video(
    tmp_path, monkeypatch
):
    tried = []
    source = clipper_run.youtube_source
    monkeypatch.setattr(source, "search_cc_video_urls", lambda query, limit: ["u1", "u2", "u3"])

    def blocked(url):
        tried.append(url)
        raise DownloadFailed("YouTube is refusing downloads right now")

    monkeypatch.setattr(source, "fetch_video_info", blocked)

    with pytest.raises(DownloadFailed):
        clipper_run.make_clips(
            ClipRequest(count=1, query="q"), History(tmp_path / "h.sqlite3"), _writer("[]")
        )
    assert tried == ["u1"]


def test_a_failed_clip_download_stops_the_run_instead_of_trying_other_moments(
    tmp_path, monkeypatch
):
    history = _clip_setup(tmp_path, monkeypatch, ["u1", "u2"])
    monkeypatch.setattr(clipper_run, "CLIPS_DIR", tmp_path / "clips")
    downloads = []

    def failing_download(url, start, end, destination):
        downloads.append(start)
        raise SourceError("yt-dlp failed: connection reset")

    monkeypatch.setattr(clipper_run.youtube_source, "download_section", failing_download)

    with pytest.raises(DownloadFailed, match="could not download the clip"):
        clipper_run.make_clips(ClipRequest(count=1, query="q"), history, _writer(TWO_MOMENTS))
    assert len(downloads) == 1
    assert history.recent_topics() == []
