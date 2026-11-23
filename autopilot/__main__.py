"""Command line entry point: python -m autopilot <command>."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from autopilot import (
    cleanup,
    chatgpt_login,
    curator,
    curator_bench,
    doctor,
    images,
    real_images,
    schedule,
    youtube,
)
from autopilot.clipper.run import ClipperError, ClipRequest, make_clips
from autopilot.clipper.youtube_source import DownloadFailed, SourceError
from autopilot.directed_render import render_directed
from autopilot.history import History
from autopilot.pipeline import make_videos, upload_pending
from autopilot.render import RenderResult, render_video
from autopilot.settings import (
    DEFAULT_SETTINGS_PATH,
    IMAGE_SOURCES,
    PRIVACY_STATUSES,
    STATE_DIR,
    Settings,
    SettingsError,
    load_settings,
)
from autopilot.topics import TopicError, pick_topics

logger = logging.getLogger("autopilot")

HISTORY_DB = STATE_DIR / "history.sqlite3"
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NOT_READY = 2


def _pick_topics_with_llm(niche: str, count: int, avoid: list[str]) -> list[str]:
    from app.services import llm  # deferred: importing it loads config.toml

    return pick_topics(niche, count, avoid, llm._generate_response)


def _fixed_topic(topic: str):
    return lambda _niche, _count, _avoid: [topic]


def _render(topic: str, settings: Settings) -> RenderResult:
    """Storyboard-driven render for AI-image sources, plain render otherwise."""
    if settings.video_source not in IMAGE_SOURCES:
        return render_video(topic, settings)
    from app.services import llm

    def write_script(subject: str, script_prompt: str) -> str:
        return llm.generate_script(
            video_subject=subject,
            language=settings.language,
            paragraph_number=1,
            video_script_prompt=script_prompt,
        )

    return render_directed(
        topic,
        settings,
        write_script=write_script,
        generate=llm._generate_response,
        make_image=images.make_image,
        find_real=real_images.find_real_image if settings.use_real_images else None,
    )


def _describe_with_llm(settings: Settings):
    def describe(topic: str, script: str) -> dict:
        from app.services import llm

        return llm.generate_social_metadata(
            video_subject=topic,
            video_script=script,
            language=settings.language,
            platform="youtube_shorts",
        )

    return describe


def _report_missing(checks: list[doctor.Check], stage: str) -> bool:
    blockers = doctor.missing(checks, stage)
    if blockers:
        logger.error("not ready to %s:\n%s", stage, doctor.format_checks(blockers))
    return bool(blockers)


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    checks = doctor.run_checks(settings)
    if _report_missing(checks, "render"):
        return EXIT_NOT_READY

    history = History(HISTORY_DB)
    count = args.count or settings.videos_per_run
    try:
        summary = make_videos(
            settings,
            history,
            count,
            pick_topics=_fixed_topic(args.topic) if args.topic else _pick_topics_with_llm,
            render=_render,
            describe=_describe_with_llm(settings),
        )
    except TopicError as exc:
        logger.error("could not pick topics: %s", exc)
        return EXIT_FAILED
    logger.info("rendered %d, failed %d", len(summary.rendered), len(summary.failed))

    exit_code = EXIT_FAILED if summary.failed else EXIT_OK
    if args.no_upload or not settings.upload_enabled:
        return exit_code
    if doctor.missing(checks, "upload"):
        logger.warning(
            "videos are rendered but YouTube is not set up; "
            "run `python -m autopilot doctor`, then `python -m autopilot upload`"
        )
        return exit_code
    return max(exit_code, cmd_upload(args, settings))


def cmd_clip(args: argparse.Namespace, settings: Settings) -> int:
    from app.services import llm  # deferred: importing it loads config.toml

    request = ClipRequest(
        count=args.count or settings.clips_per_video,
        query=args.query or settings.clip_query or settings.niche,
        url=args.url or "",
        own_video=args.own_video,
        trusted_channels=settings.trusted_channels,
        curator_model=settings.curator_model if settings.curator_enabled else "",
    )
    if request.own_video and not request.url:
        logger.error("--own-video needs --url")
        return EXIT_NOT_READY
    try:
        rendered = make_clips(request, History(HISTORY_DB), llm._generate_response)
    except DownloadFailed as exc:
        logger.error("stopped: %s. Nothing more was tried; wait a while and run it again.", exc)
        return EXIT_FAILED
    except (ClipperError, SourceError) as exc:
        logger.error("%s", exc)
        return EXIT_FAILED
    logger.info("rendered %d clip(s)", len(rendered))
    if args.no_upload or not settings.upload_enabled:
        return EXIT_OK
    return cmd_upload(args, settings)


# Commands that may load the curator's vision model into GPU memory.
CURATOR_COMMANDS = frozenset({"run", "clip", "clip-bench", "curator-bench"})


def cmd_upload(args: argparse.Namespace, settings: Settings) -> int:
    if _report_missing(doctor.run_checks(settings), "upload"):
        return EXIT_NOT_READY
    history = History(HISTORY_DB)
    try:
        only_id = getattr(args, "id", None)
        privacy = getattr(args, "privacy", None)
        if privacy:
            settings = replace(settings, privacy_status=privacy)
        uploaded = upload_pending(
            settings,
            history,
            upload=youtube.upload_video,
            only_id=only_id,
            after_upload=cleanup.remove_work_dir if settings.delete_after_upload else None,
        )
    except youtube.YouTubeAuthError as exc:
        logger.error("%s", exc)
        return EXIT_NOT_READY
    still_pending = len(history.pending_uploads())
    logger.info("uploaded %d, still pending %d", len(uploaded), still_pending)
    if only_id is not None:
        return EXIT_OK if uploaded else EXIT_FAILED
    return EXIT_FAILED if still_pending else EXIT_OK


def cmd_auth(_args: argparse.Namespace, _settings: Settings) -> int:
    try:
        youtube.authorize()
    except youtube.YouTubeAuthError as exc:
        logger.error("%s", exc)
        return EXIT_NOT_READY
    logger.info("YouTube login saved")
    return EXIT_OK


def cmd_chatgpt_login(_args: argparse.Namespace, _settings: Settings) -> int:
    try:
        chatgpt_login.login()
    except chatgpt_login.ChatGPTLoginError as exc:
        logger.error("%s", exc)
        return EXIT_NOT_READY
    logger.info("ChatGPT login saved")
    return EXIT_OK


def cmd_doctor(_args: argparse.Namespace, settings: Settings) -> int:
    checks = doctor.run_checks(settings)
    sys.stdout.write(doctor.format_checks(checks) + "\n")
    return EXIT_OK if all(check.ok for check in checks) else EXIT_NOT_READY


def cmd_status(_args: argparse.Namespace, _settings: Settings) -> int:
    records = History(HISTORY_DB).all_records()
    for record in records:
        link = f"https://youtube.com/shorts/{record.youtube_id}" if record.youtube_id else ""
        sys.stdout.write(f"{record.id:>4}  {record.status:<12} {record.topic}  {link}\n")
    sys.stdout.write(f"{len(records)} video(s)\n")
    return EXIT_OK


def cmd_clip_bench(args: argparse.Namespace, settings: Settings) -> int:
    from app.services import llm  # deferred: importing it loads config.toml
    from autopilot.clipper import bench

    model = settings.curator_model if settings.curator_enabled else ""
    results = bench.run_bench(llm._generate_response, model, args.count)
    sys.stdout.write(bench.format_results(results) + "\n")
    return EXIT_OK


def cmd_cleanup(_args: argparse.Namespace, _settings: Settings) -> int:
    removed = sum(
        cleanup.remove_work_dir(record.video_path) for record in History(HISTORY_DB).uploaded()
    )
    logger.info("deleted the local files of %d uploaded video(s)", removed)
    return EXIT_OK


def cmd_approve(args: argparse.Namespace, _settings: Settings) -> int:
    if History(HISTORY_DB).approve(args.id):
        logger.info("video %d approved for upload", args.id)
        return EXIT_OK
    logger.error("video %d is not held for review", args.id)
    return EXIT_FAILED


def cmd_curator_bench(args: argparse.Namespace, settings: Settings) -> int:
    model = args.model or settings.curator_model
    if not curator.is_available(model):
        logger.error("Ollama is not running or %s is not installed", model)
        return EXIT_NOT_READY
    try:
        result = curator_bench.run_bench(model)
    except (OSError, ValueError) as exc:
        logger.error("could not load the benchmark: %s", exc)
        return EXIT_FAILED
    sys.stdout.write(curator_bench.format_result(model, result) + "\n")
    return EXIT_OK


def cmd_schedule(args: argparse.Namespace, _settings: Settings) -> int:
    if args.remove:
        removed = schedule.remove()
        logger.info("schedule removed" if removed else "no schedule was installed")
        return EXIT_OK
    try:
        plist_path = schedule.install(args.hour, args.minute)
    except (ValueError, RuntimeError, OSError) as exc:
        logger.error("could not install schedule: %s", exc)
        return EXIT_FAILED
    logger.info(
        "daily run installed at %02d:%02d (%s); log: %s",
        args.hour, args.minute, plist_path, schedule.LOG_PATH,
    )
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autopilot", description=__doc__)
    parser.add_argument(
        "--settings", type=Path, default=DEFAULT_SETTINGS_PATH,
        help="channel settings file (default: autopilot.toml)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="make new videos, then upload them")
    run.add_argument("--count", type=int, help="videos to make (default: autopilot.toml)")
    run.add_argument("--topic", help="make one video about this instead of picking a topic")
    run.add_argument("--no-upload", action="store_true", help="render only")
    run.set_defaults(handler=cmd_run)

    clip = commands.add_parser("clip", help="cut Shorts out of a long video")
    clip.add_argument("--query", help="YouTube search for Creative Commons videos")
    clip.add_argument("--url", help="clip this specific video instead of searching")
    clip.add_argument("--count", type=int, help="clips to cut (default: autopilot.toml)")
    clip.add_argument(
        "--own-video", action="store_true",
        help="the --url video is yours: skip the Creative Commons check and the credit line",
    )
    clip.add_argument("--no-upload", action="store_true", help="render only")
    clip.set_defaults(handler=cmd_clip)

    upload = commands.add_parser("upload", help="upload rendered videos")
    upload.add_argument("--id", type=int, help="upload only this video (see `status`)")
    upload.add_argument(
        "--privacy", choices=PRIVACY_STATUSES, help="visibility for this upload only"
    )
    upload.set_defaults(handler=cmd_upload)
    commands.add_parser("auth", help="log in to YouTube once").set_defaults(handler=cmd_auth)
    commands.add_parser(
        "chatgpt-login", help="log in to ChatGPT for AI-generated images"
    ).set_defaults(handler=cmd_chatgpt_login)
    commands.add_parser("doctor", help="check prerequisites").set_defaults(handler=cmd_doctor)
    commands.add_parser("status", help="list videos made so far").set_defaults(handler=cmd_status)

    clip_bench = commands.add_parser(
        "clip-bench", help="try the clipper on a fixed set of NASA videos (no upload)"
    )
    clip_bench.add_argument("--count", type=int, default=1, help="clips per video")
    clip_bench.set_defaults(handler=cmd_clip_bench)

    commands.add_parser(
        "cleanup", help="delete local files of videos already on YouTube"
    ).set_defaults(handler=cmd_cleanup)

    approve = commands.add_parser("approve", help="release a video the curator held back")
    approve.add_argument("id", type=int)
    approve.set_defaults(handler=cmd_approve)

    bench = commands.add_parser("curator-bench", help="score the curator on known scenes")
    bench.add_argument("--model", help="Ollama model to test (default: autopilot.toml)")
    bench.set_defaults(handler=cmd_curator_bench)

    sched = commands.add_parser("schedule", help="run daily via launchd")
    sched.add_argument("--hour", type=int, default=9)
    sched.add_argument("--minute", type=int, default=0)
    sched.add_argument("--remove", action="store_true", help="uninstall the daily run")
    sched.set_defaults(handler=cmd_schedule)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr
    )
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(args.settings)
    except SettingsError as exc:
        logger.error("%s", exc)
        return EXIT_NOT_READY
    try:
        return args.handler(args, settings)
    finally:
        # The vision model holds tens of GB of GPU memory: free it as soon as
        # the command is over, however it ended.
        if args.command in CURATOR_COMMANDS and settings.curator_enabled:
            if curator.unload(settings.curator_model):
                logger.info("vision model unloaded from the GPU")


if __name__ == "__main__":
    raise SystemExit(main())
