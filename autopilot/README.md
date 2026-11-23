# Autopilot

Picks a topic for your niche, writes the script, renders a 9:16 Short with
voiceover and word-by-word captions, and uploads it to YouTube.

    .venv/bin/python -m autopilot doctor      # what is still missing
    .venv/bin/python -m autopilot auth        # log in to YouTube (once)
    .venv/bin/python -m autopilot run         # make videos, then upload
    .venv/bin/python -m autopilot run --no-upload --count 3
    .venv/bin/python -m autopilot upload      # upload anything still pending
    .venv/bin/python -m autopilot status      # list videos made so far
    .venv/bin/python -m autopilot schedule --hour 9    # daily run via launchd
    .venv/bin/python -m autopilot schedule --remove

Channel settings (niche, voice, videos per run, privacy) live in
`autopilot.toml`. API keys live in `config.toml`. YouTube credentials and the
video history live in `storage/autopilot/`; none of those are committed.

Each rendered video sits in `storage/tasks/<id>/final-1.mp4` with its title and
description in `youtube_metadata.json` beside it.

Tests: `.venv/bin/python -m pytest -q test/services/test_autopilot.py`
