"""The lines Epic's own face tracker sees in a photo: eyelids, lips, the fold beside the mouth. Starts Unreal unseen (about half a minute) and remembers the answer for every photo.

Each photo is also shown in a mirror. Where the two answers differ, the tracker is guessing: it does so on true side views.
"""
import fcntl, hashlib, json, os, pathlib, subprocess, tempfile

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
ENGINE = pathlib.Path(os.environ.get("UNREAL", "/Users/Shared/Epic Games/UE_5.8")) / "Engine/Binaries/Mac/UnrealEditor-Cmd"
HOME = ROOT / "out/reader"                                              # a small Unreal project of its own, so it is in nobody's way
PROJECT = {"FileVersion": 3, "EngineAssociation": "5.8", "Plugins": [{"Name": name, "Enabled": True} for name in ("PythonScriptPlugin", "EditorScriptingUtilities", "MetaHumanCharacter")]}
SURE = 0.5                                                              # pixels per 500 of face height that the photo and its mirror image may differ
OTHER = {"l": "r", "r": "l"}


def even(line, many=60):
    """The line with its points at equal distances."""
    line = np.asarray(line, float)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.stack([np.interp(np.linspace(0, far[-1], many), far, line[:, i]) for i in (0, 1)], 1)


def apart(a, b):
    """How far line a runs from line b, in pixels: half of it is closer than that."""
    a, b = even(a, 200), even(b, 200)
    return float(np.median(np.linalg.norm(a[:, None] - b[None], axis=2).min(1)))


def ask(photos):
    HOME.mkdir(parents=True, exist_ok=True)
    project = HOME / "Reader.uproject"
    project.write_text(json.dumps(PROJECT, indent=1))
    with tempfile.TemporaryDirectory() as folder:
        page, out = pathlib.Path(folder) / "ask.json", pathlib.Path(folder) / "lines.json"
        page.write_text(json.dumps({"out": str(out), "photos": [str(p) for p in photos]}))
        with open(HOME / "log.txt", "w") as log:
            subprocess.run(["nice", "-n", "5", str(ENGINE), str(project), f"-ExecutePythonScript={ROOT / 'unreal/track.py'}", "-RenderOffscreen", "-unattended", "-nosplash", "-nosound"],
                           stdout=log, stderr=log, stdin=subprocess.DEVNULL, env={**os.environ, "LIKENESS_ASK": str(page), "PYTHONDONTWRITEBYTECODE": "1"}, timeout=1500)
        if not out.exists():
            raise RuntimeError(f"Epic's tracker gave no answer: see {HOME / 'log.txt'}")
        return json.loads(out.read_text())


def both(plain, mirror, width):
    """One answer out of two: line -> {at, off}. off: pixels between the photo and its mirror image."""
    out = {}
    for name, line in plain.items():
        twin = np.array(mirror[name[:-1] + OTHER[name[-1]]]) * [-1, 1] + [width - 1, 0]
        a, b = even(line), even(twin)
        out[name] = dict(at=(a + b) / 2, off=max(apart(a, b), apart(b, a)))
    return out


def learn(new):
    """Asks Unreal about new photos and their mirror images, and writes down what it says. new: page to write -> what is in the photo's file."""
    with tempfile.TemporaryDirectory() as folder:                                # copies, because somebody may be exchanging the photos right now
        plain, twin = ({page: pathlib.Path(folder) / f"{i}_{kind}.png" for i, page in enumerate(new)} for kind in ("plain", "twin"))
        for page, held in new.items():
            im = cv2.imdecode(np.frombuffer(held, np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(plain[page]), im)
            cv2.imwrite(str(twin[page]), im[:, ::-1])
        got = ask([*plain.values(), *twin.values()])
        for page in new:
            page.write_text(json.dumps([got[str(plain[page])], got[str(twin[page])]]))


def seen(held):
    """held: name -> what is in a photo's file. -> name -> line -> {at: (60, 2), off: pixels}. Empty where no face is found."""
    kept = HOME / "seen"
    kept.mkdir(parents=True, exist_ok=True)
    page = {name: kept / f"{hashlib.sha1(inside).hexdigest()}.json" for name, inside in held.items()}
    with open(HOME / "turn", "w") as turn:                                       # one Unreal at a time in this project
        fcntl.flock(turn, fcntl.LOCK_EX)
        new = {page[name]: held[name] for name in held if not page[name].exists()}
        if new:
            learn(new)
    out = {}
    for name, inside in held.items():
        plain, mirror = json.loads(page[name].read_text())
        out[name] = both(plain, mirror, cv2.imdecode(np.frombuffer(inside, np.uint8), cv2.IMREAD_COLOR).shape[1]) if plain and mirror else {}
    return out


def lines(paths):
    """The same for photos on the disk, by their paths."""
    return seen({pathlib.Path(p).resolve(): pathlib.Path(p).read_bytes() for p in paths})
