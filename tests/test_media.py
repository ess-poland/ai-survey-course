"""The video register points to files that exist (captions, transcript, poster) and to release assets."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_register():
    """Minimal reader of media/videos.yml (flat `key: "value"` pairs under each identifier)."""
    videos, current = {}, None
    for line in (ROOT / "media" / "videos.yml").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"  (m\d-[\d-]+):\s*$", line):
            current = videos.setdefault(m.group(1), {})
        elif current is not None and (m := re.match(r'    (\w+):\s*"?(.*?)"?\s*$', line)):
            current[m.group(1)] = m.group(2)
    return videos


VIDEOS = read_register()


def test_register_files():
    problems = []
    for key, v in VIDEOS.items():
        module = key[1]
        if not (v["mp4"] == f"media-m{module}/{key}.mp4" or v["mp4"].startswith("https://")):
            problems.append(f"{key}: mp4 '{v['mp4']}'")
        for rel in (v["captions"], v["transcript"], f"media/posters/{key}.jpg"):
            if not (ROOT / rel).is_file():
                problems.append(f"{key}: missing {rel}")
    assert not problems, "\n".join(problems)


def test_every_video_is_on_a_lesson_page():
    pages = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "modules").rglob("*.qmd"))
    used = re.findall(r"\{\{< lecture (\S+) >\}\}", pages)
    assert sorted(used) == sorted(VIDEOS)
