"""measured.json, read by the tools that come after the photo reader."""
import hashlib, json


def photos(home):
    """-> {view: what was read from its photo}. Stops when a photo has been exchanged since: its places would belong to another picture."""
    page = json.loads((home / "measured.json").read_text())
    gone = [name for name, one in page.items() if not (home / one["photo"]).exists() or hashlib.sha1((home / one["photo"]).read_bytes()).hexdigest() != one["sha1"]]
    if gone:
        raise SystemExit(f"{home.name}: the {' and '.join(gone)} photo is not the one that was measured. First: .venv_mica/bin/python3 src/likeness/photos/read.py {home.name}")
    return page
