"""Unit tests for the storyboard, curator and directed render (no Ollama or LLM)."""

import json

import pytest

from autopilot import curator, directed_render
from autopilot.curator import CuratorError, SceneCheck, build_check_prompt, parse_check
from autopilot.history import History
from autopilot.real_images import (
    RealImage,
    frame_for_vertical_video,
    is_public_domain,
    parse_aic,
    parse_commons,
)
from autopilot.render import RenderError, RenderResult, build_cli_args
from autopilot.scenes import parse_srt, scene_narrations
from autopilot.settings import Settings
from autopilot.storyboard import (
    Scene,
    StoryboardError,
    make_storyboard,
    parse_storyboard,
    sanitize_prompt,
)

SETTINGS = Settings(niche="art", video_source="codex_image", curator_enabled=True)
SRT = """1
00:00:00,100 --> 00:00:00,400
Vincent

2
00:00:01,000 --> 00:00:01,400
painted sunflowers

3
00:00:04,200 --> 00:00:04,900
in Arles
"""


FOUR_SCENE_SRT = "\n\n".join(
    f"{i + 1}\n00:00:{i * 4:02d},000 --> 00:00:{i * 4 + 3:02d},000\nscene {i} words"
    for i in range(4)
)


def _check(index, score, better="a better image"):
    return SceneCheck(index=index, narration="n", score=score, reason="r", better_prompt=better)


# --- storyboard -------------------------------------------------------------


def test_sanitize_prompt_removes_commas_because_the_cli_splits_on_them():
    assert (
        sanitize_prompt("A red barn, at dusk，  oil painting") == "A red barn at dusk oil painting"
    )


def test_parse_storyboard_keeps_order_and_trims_to_count():
    response = "Here you go:\n" + json.dumps([f"scene {i}, detail" for i in range(6)])

    board = parse_storyboard(response, 5)

    assert [scene.prompt for scene in board] == [f"scene {i} detail" for i in range(5)]
    assert all(scene.real_query == "" for scene in board)


def test_parse_storyboard_reads_real_image_query_alongside_ai_prompt():
    response = json.dumps(
        [
            {"image": "a starry sky, swirling", "real": "Van Gogh The Starry Night, 1889"},
            {"image": "a quiet village", "real": ""},
            {"image": "a letter on a desk"},
        ]
    )

    board = parse_storyboard(response, 3)

    assert board[0] == Scene("a starry sky swirling", "Van Gogh The Starry Night 1889")
    assert board[1].real_query == "" and board[2].real_query == ""


@pytest.mark.parametrize(
    "response",
    ["Error: quota", "nothing", "[1, 2, 3, 4]", '["only", "three", "x"]', '["a", "", "c", "d"]'],
)
def test_parse_storyboard_raises_unless_every_scene_has_a_prompt(response):
    with pytest.raises(StoryboardError):
        parse_storyboard(response, 4)


def test_make_storyboard_shows_the_llm_each_scene_with_its_real_narration():
    seen = {}

    def generate(prompt):
        seen["prompt"] = prompt
        return json.dumps(["a", "b", "c"])

    board = make_storyboard("topic", ["born in 1853", "he failed twice", "then painted"], generate)

    assert [scene.prompt for scene in board] == ["a", "b", "c"]
    assert '1. (4s) "he failed twice"' in seen["prompt"]
    assert "exactly 3 objects" in seen["prompt"]


def test_make_storyboard_raises_for_a_narration_too_short_to_storyboard():
    with pytest.raises(StoryboardError):
        make_storyboard("topic", ["one scene"], lambda prompt: "[]")


def test_build_cli_args_cuts_from_given_materials_in_order_with_fixed_script():
    args = build_cli_args("topic", SETTINGS, "The script.", ["/i/0.png", "/i/1.png"])

    assert args[args.index("--video-script") + 1] == "The script."
    assert args[args.index("--video-source") + 1] == "local"
    assert args[args.index("--video-materials") + 1] == "/i/0.png,/i/1.png"
    assert args[args.index("--video-concat-mode") + 1] == "sequential"


# --- curator ----------------------------------------------------------------


def test_parse_srt_and_scene_narrations_group_words_into_four_second_scenes():
    scenes = scene_narrations(parse_srt(SRT))

    assert scenes == ["Vincent painted sunflowers", "in Arles"]


def test_build_check_prompt_gives_the_model_surrounding_narration():
    prompt = build_check_prompt("Van Gogh", "he failed twice", "born in 1853", "then painted")

    assert (
        '"he failed twice"' in prompt and '"born in 1853"' in prompt and '"then painted"' in prompt
    )


def test_parse_check_clamps_score_and_sanitizes_suggestion():
    reply = json.dumps({"score": 9, "reason": "fine", "better_image": "a field, at night"})

    check = parse_check(reply, 2, "narration")

    assert check.score == 5 and not check.failed
    assert check.better_prompt == "a field at night"


@pytest.mark.parametrize("reply", ["not json", "{}", '{"score": "high"}'])
def test_parse_check_raises_on_malformed_reply(reply):
    with pytest.raises(CuratorError):
        parse_check(reply, 0, "n")


def test_scene_check_fails_at_score_two_or_below():
    assert _check(0, 2).failed and not _check(0, 3).failed


def test_is_available_is_false_when_ollama_is_unreachable(monkeypatch):
    def refuse(*args, **kwargs):
        raise curator.requests.ConnectionError("down")

    monkeypatch.setattr(curator.requests, "get", refuse)

    assert curator.is_available("any") is False


# --- directed render --------------------------------------------------------


def _run_directed(monkeypatch, tmp_path, reviews, declined=()):
    """Run render_directed with fake images, renders and scripted reviews."""
    renders, made = [], []

    def fake_render(topic, settings, script="", materials=None):
        renders.append(list(materials))
        return RenderResult(task_id="t", video_path=f"/v/{len(renders)}.mp4", script=script)

    def fake_image(prompt, save_dir):
        made.append(prompt)
        return None if prompt in declined else f"img:{prompt}"

    queue = list(reviews)
    monkeypatch.setattr(directed_render, "render_video", fake_render)
    monkeypatch.setattr(directed_render, "render_narration", lambda *a: FOUR_SCENE_SRT)
    monkeypatch.setattr(directed_render, "IMAGES_DIR", tmp_path)
    monkeypatch.setattr(directed_render.curator, "is_available", lambda model: True)
    monkeypatch.setattr(directed_render.curator, "review_video", lambda *a, **k: queue.pop(0))
    result = directed_render.render_directed(
        "topic",
        SETTINGS,
        write_script=lambda topic, prompt: " ".join(["word"] * 30),
        generate=lambda prompt: json.dumps(["p0", "p1", "p2", "p3"]),
        make_image=fake_image,
    )
    return result, renders, made


def test_render_directed_accepts_video_when_every_scene_matches(monkeypatch, tmp_path):
    result, renders, made = _run_directed(monkeypatch, tmp_path, [[_check(0, 5), _check(1, 4)]])

    assert renders == [["img:p0", "img:p1", "img:p2", "img:p3"]]
    assert made == ["p0", "p1", "p2", "p3"] and not result.needs_review


def test_render_directed_regenerates_only_the_rejected_scene(monkeypatch, tmp_path):
    result, renders, made = _run_directed(
        monkeypatch, tmp_path, [[_check(0, 5), _check(1, 1, "fixed")], [_check(1, 5)]]
    )

    assert renders[1] == ["img:p0", "img:fixed", "img:p2", "img:p3"]
    assert made == ["p0", "p1", "p2", "p3", "fixed"]
    assert result.video_path == "/v/2.mp4" and not result.needs_review


def test_render_directed_gives_one_scene_two_tries_then_holds(monkeypatch, tmp_path):
    reviews = [[_check(1, 1, f"try{n}")] for n in range(4)]

    result, renders, made = _run_directed(monkeypatch, tmp_path, reviews)

    assert len(renders) == 3 and made[-2:] == ["try0", "try1"]
    assert result.needs_review


def test_render_directed_keeps_fixing_different_scenes_for_three_rounds(monkeypatch, tmp_path):
    reviews = [[_check(n, 1, f"fix{n}")] for n in range(3)] + [[_check(3, 1, "fix3")]]

    result, renders, made = _run_directed(monkeypatch, tmp_path, reviews)

    assert len(renders) == 4 and made[-3:] == ["fix0", "fix1", "fix2"]
    assert result.needs_review


def _fake_render_setup(monkeypatch, tmp_path, renders):
    def fake_render(topic, settings, script="", materials=None):
        renders.append(materials)
        return RenderResult("t", "/v.mp4", script)

    monkeypatch.setattr(directed_render, "render_video", fake_render)
    monkeypatch.setattr(directed_render, "render_narration", lambda *a: FOUR_SCENE_SRT)
    monkeypatch.setattr(directed_render, "IMAGES_DIR", tmp_path)


def test_render_directed_rechecks_only_the_scenes_it_replaced(monkeypatch, tmp_path):
    asked = []
    queue = [[_check(0, 5), _check(1, 1, "fixed")], [_check(1, 5)]]
    _fake_render_setup(monkeypatch, tmp_path, [])
    monkeypatch.setattr(directed_render.curator, "is_available", lambda model: True)

    def fake_review(video_path, topic, model, only=None):
        asked.append(only)
        return queue.pop(0)

    monkeypatch.setattr(directed_render.curator, "review_video", fake_review)

    directed_render.render_directed(
        "topic",
        SETTINGS,
        write_script=lambda topic, prompt: " ".join(["word"] * 30),
        generate=lambda prompt: json.dumps(["p0", "p1", "p2", "p3"]),
        make_image=lambda prompt, save_dir: f"img:{prompt}",
    )

    assert asked == [None, {1}]


def test_render_directed_does_not_show_the_same_real_work_twice(monkeypatch, tmp_path):
    renders = []
    _fake_render_setup(monkeypatch, tmp_path, renders)
    monkeypatch.setattr(directed_render.curator, "is_available", lambda model: False)
    board = [{"image": f"p{i}", "real": "Sunrise" if i in (0, 2) else ""} for i in range(4)]

    directed_render.render_directed(
        "topic",
        SETTINGS,
        write_script=lambda topic, prompt: " ".join(["word"] * 30),
        generate=lambda prompt: json.dumps(board),
        make_image=lambda prompt, save_dir: f"img:{prompt}",
        find_real=lambda query, save_dir: RealImage("/real/sunrise.jpg", "Sunrise - url"),
    )

    assert renders == [["/real/sunrise.jpg", "img:p1", "img:p2", "img:p3"]]


def test_render_directed_stops_regenerating_when_image_budget_is_spent(monkeypatch, tmp_path):
    monkeypatch.setattr(directed_render, "MAX_REPLACEMENT_IMAGES", 3)
    reject_all = [[_check(i, 1, f"r{n}s{i}") for i in range(4)] for n in range(4)]

    result, renders, made = _run_directed(monkeypatch, tmp_path, reject_all)

    replacements = [prompt for prompt in made if prompt.startswith("r")]
    assert len(replacements) == 3 and len(renders) == 2
    assert result.needs_review


def test_render_directed_holds_when_no_rejected_scene_can_be_replaced(monkeypatch, tmp_path):
    result, renders, _ = _run_directed(
        monkeypatch, tmp_path, [[_check(1, 1, "nope")]], declined=("nope",)
    )

    assert len(renders) == 1 and result.needs_review


def test_render_directed_retries_then_borrows_a_neighbour_so_later_scenes_stay_aligned(
    monkeypatch, tmp_path
):
    result, renders, made = _run_directed(
        monkeypatch, tmp_path, [[_check(0, 5)]], declined=("p0", "p2")
    )

    assert renders == [["img:p1", "img:p1", "img:p1", "img:p3"]]
    assert made.count("p0") == 2 and made.count("p2") == 2 and not result.needs_review


def test_render_directed_raises_when_no_image_can_be_generated(monkeypatch, tmp_path):
    with pytest.raises(RenderError):
        _run_directed(monkeypatch, tmp_path, [], declined=("p0", "p1", "p2", "p3"))


def test_render_directed_renders_unreviewed_when_curator_is_unavailable(monkeypatch, tmp_path):
    monkeypatch.setattr(directed_render.curator, "is_available", lambda model: False)
    monkeypatch.setattr(directed_render, "render_narration", lambda *a: FOUR_SCENE_SRT)
    monkeypatch.setattr(directed_render, "IMAGES_DIR", tmp_path)
    monkeypatch.setattr(
        directed_render,
        "render_video",
        lambda topic, settings, script="", materials=None: RenderResult("t", "/v.mp4", script),
    )

    result = directed_render.render_directed(
        "topic",
        SETTINGS,
        write_script=lambda topic, prompt: " ".join(["word"] * 30),
        generate=lambda prompt: json.dumps(["p0", "p1", "p2", "p3"]),
        make_image=lambda prompt, save_dir: f"img:{prompt}",
    )

    assert not result.needs_review


def test_render_directed_raises_when_script_generation_fails():
    with pytest.raises(RenderError):
        directed_render.render_directed(
            "topic",
            SETTINGS,
            write_script=lambda t, p: "Error: quota",
            generate=lambda p: "[]",
            make_image=lambda p, d: None,
        )


def test_render_directed_uses_real_image_when_found_and_credits_it(monkeypatch, tmp_path):
    monkeypatch.setattr(
        directed_render,
        "render_video",
        lambda t, s, script="", materials=None: RenderResult("t", "/v.mp4", script),
    )
    monkeypatch.setattr(directed_render, "render_narration", lambda *a: FOUR_SCENE_SRT)
    monkeypatch.setattr(directed_render, "IMAGES_DIR", tmp_path)
    monkeypatch.setattr(directed_render.curator, "is_available", lambda model: False)
    board = [
        {"image": "p0", "real": "Starry Night"},
        {"image": "p1", "real": "not in any museum"},
        {"image": "p2"},
        {"image": "p3"},
    ]
    made = []

    def find_real(query, save_dir):
        return (
            RealImage("/real/starry.jpg", "Starry Night - url") if query == "Starry Night" else None
        )

    result = directed_render.render_directed(
        "topic",
        SETTINGS,
        write_script=lambda topic, prompt: " ".join(["word"] * 30),
        generate=lambda prompt: json.dumps(board),
        make_image=lambda prompt, save_dir: made.append(prompt) or f"img:{prompt}",
        find_real=find_real,
    )

    assert made == ["p1", "p2", "p3"]
    assert result.credits == ("Starry Night - url",)


# --- real images ------------------------------------------------------------


@pytest.mark.parametrize("name", ["Public domain", "CC0", "PD", "cc0 1.0"])
def test_is_public_domain_accepts_public_domain_markers(name):
    assert is_public_domain(name)


@pytest.mark.parametrize("name", ["CC BY-SA 4.0", "", "Copyrighted", "PDM-owner unknown"])
def test_is_public_domain_rejects_other_licences(name):
    assert not is_public_domain(name)


def test_parse_commons_keeps_only_large_public_domain_files_biggest_scan_first():
    def page(index, title, licence, side):
        info = {
            "thumburl": f"http://x/{title}",
            "width": side,
            "height": side,
            "descriptionurl": f"http://c/{title}",
            "extmetadata": {"LicenseShortName": {"value": licence}},
        }
        return {"index": index, "title": f"File:{title}.jpg", "imageinfo": [info]}

    data = {
        "query": {
            "pages": {
                "9": page(2, "MuseumScan", "Public domain", 6000),
                "3": page(1, "SmallCopy", "CC0", 2000),
                "5": page(3, "Copyrighted", "CC BY-SA 4.0", 2000),
                "7": page(4, "Tiny", "Public domain", 200),
            }
        }
    }

    assert [c.title for c in parse_commons(data)] == ["MuseumScan", "SmallCopy"]


def test_parse_aic_skips_works_that_are_not_public_domain_or_have_no_image():
    data = {
        "data": [
            {
                "id": 1,
                "title": "The Bedroom",
                "artist_title": "Vincent van Gogh",
                "is_public_domain": True,
                "image_id": "abc",
            },
            {"id": 2, "title": "Modern", "is_public_domain": False, "image_id": "def"},
            {"id": 3, "title": "No image", "is_public_domain": True, "image_id": None},
        ]
    }

    [candidate] = parse_aic(data)

    assert candidate.title == "The Bedroom (Vincent van Gogh)" and "abc" in candidate.image_url


def test_frame_for_vertical_video_fits_a_wide_painting_without_cropping_it():
    from PIL import Image

    painting = Image.new("RGB", (1600, 1000), (200, 30, 30))

    framed = frame_for_vertical_video(painting)

    assert framed.size == (1080, 1920)
    assert framed.getpixel((540, 960)) == (200, 30, 30)  # artwork, centred
    top = framed.getpixel((540, 20))
    assert top != (200, 30, 30) and top[0] < 200  # darkened blurred background


# --- history hold / approve -------------------------------------------------


def test_held_video_is_not_pending_until_approved(tmp_path):
    history = History(tmp_path / "h.sqlite3")
    record_id = history.add_rendered("topic", "/v.mp4", {}, needs_review=True)

    assert history.pending_uploads() == []
    assert history.approve(record_id) is True
    assert [r.id for r in history.pending_uploads()] == [record_id]
    assert history.approve(record_id) is False


# --- curator benchmark ------------------------------------------------------


def test_score_cases_counts_wrong_rejections_acceptances_and_errors():
    from autopilot.curator_bench import score_cases

    cases = [
        {"id": "good-passed", "fits": True},
        {"id": "good-failed", "fits": True},
        {"id": "bad-passed", "fits": False},
        {"id": "bad-failed", "fits": False},
        {"id": "broken", "fits": True},
    ]
    verdicts = {"good-passed": True, "good-failed": False, "bad-passed": True, "bad-failed": False}

    def judge(case):
        if case["id"] == "broken":
            raise CuratorError("unreadable")
        return verdicts[case["id"]]

    result = score_cases(cases, judge)

    assert result.correct == 2 and result.accuracy == pytest.approx(0.4)
    assert result.false_rejects == ("good-failed",)
    assert result.false_accepts == ("bad-passed",)
    assert result.errors == ("broken",)


def test_unload_tells_ollama_to_free_the_model_now(monkeypatch):
    sent = {}

    class Response:
        ok = True

    def fake_post(url, json, timeout):
        sent.update(url=url, json=json)
        return Response()

    monkeypatch.setattr(curator.requests, "post", fake_post)

    assert curator.unload("qwen2.5vl:32b") is True
    assert sent["url"].endswith("/api/generate")
    assert sent["json"] == {"model": "qwen2.5vl:32b", "keep_alive": 0}


def test_unload_is_quiet_when_ollama_is_not_running(monkeypatch):
    def refuse(url, json, timeout):
        raise curator.requests.ConnectionError("refused")

    monkeypatch.setattr(curator.requests, "post", refuse)

    assert curator.unload("qwen2.5vl:32b") is False
