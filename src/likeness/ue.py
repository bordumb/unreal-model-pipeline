"""Runs one of the scripts in unreal/ inside Unreal, unseen: no window opens and nobody clicks anything.

  .venv_mica/bin/python3 src/likeness/ue.py body hana_7ymjw7            unreal/body.py for that character
  .venv_mica/bin/python3 src/likeness/ue.py shape hana_7ymjw7 TIMES=4   words with = are handed on; the script reads them with job.word()
  .venv_mica/bin/python3 src/likeness/ue.py stop                        ends the Unreal that is kept running

The first call makes the project in out/likeness, starts an Unreal and leaves it running, so the next ones take seconds. Runs wait for each other. Other projects' Unreal is never touched.
"""
import fcntl, json, os, pathlib, re, shutil, subprocess, sys, time

SOURCE = pathlib.Path(__file__).resolve().parents[2]


def editor_root(default):
    """Keep an isolated queue, editor assets and scratch captures under one root."""
    root = os.environ.get("LIKENESS_EDITOR_ROOT")
    if not root:
        return default
    folder = pathlib.Path(root).resolve(strict=True)
    if not folder.is_relative_to(SOURCE / "out") or not (folder / "unreal/serve.py").is_file():
        raise ValueError("Expected an isolated editor workspace under out/")
    return folder


ROOT = editor_root(SOURCE)
ENGINE = pathlib.Path(os.environ.get("UNREAL", "/Users/Shared/Epic Games/UE_5.8/Engine"))
OUT = ROOT / "out/likeness"                     # not out/unreal: that is the project of pipeline.py, with other settings
PROJECT = OUT / "Likeness.uproject"
BOX, LOG, PID = OUT / "serve", OUT / "log/unreal.txt", OUT / "serve/pid"
START, WORK = 1500, 1500                                       # seconds: the very first start compiles Unreal's own shaders


def alive():
    try:
        pid = int(PID.read_text())
        line = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
        return pid if str(PROJECT) in line else 0              # a number that another program has since been given is not ours
    except (OSError, ValueError):
        return 0


def wait(word, start, seconds):
    """The log from byte `start` up to a line that says word. Stops early when Unreal has died."""
    began = time.time()
    while time.time() - began < seconds:
        text = LOG.read_bytes()[start:].decode(errors="replace") if LOG.exists() else ""
        if word in text:
            return text
        if not alive():
            return text + f"\nLogPython: Error: FAILS Unreal ended by itself: see {LOG}\n"
        time.sleep(0.3)
    return text + f"\nLogPython: Error: FAILS no answer in {seconds} s\n"


def begin():
    for old in BOX.glob("*.json"):
        old.unlink()
    LOG.unlink(missing_ok=True)
    shutil.copytree(ROOT / "unreal/project", OUT, dirs_exist_ok=True)
    subprocess.run(["pkill", "-9", "-f", "CrashReportClient .*CrashReport-UE-Likeness-"])        # Epic's helper never ends when nobody can answer it, and takes a whole core
    line = ["nice", "-n", "5", str(ENGINE / "Binaries/Mac/UnrealEditor-Cmd"), str(PROJECT), f"-ExecutePythonScript={ROOT / 'unreal/serve.py'}", "-RenderOffscreen", "-unattended", "-nosplash", "-nosound", f"-abslog={LOG}"]
    with open(OUT / "log/unreal_all.txt", "w") as every:
        here = subprocess.Popen(line, stdout=every, stderr=every, stdin=subprocess.DEVNULL, cwd=OUT, start_new_session=True, env={**os.environ, "UE_PYTHONPATH": str(ROOT / "unreal"), "PYTHONDONTWRITEBYTECODE": "1"})
    PID.write_text(str(here.pid))
    began = time.time()
    if "FAILS" in wait("READY", 0, START):
        raise SystemExit(f"Unreal did not start: see {LOG}")
    print(f"Unreal started in {time.time() - began:.0f} s")


def stop():
    if alive():
        (BOX / "stop").touch()
        while alive():
            time.sleep(0.5)


def main(what, who="", *words):
    """-> True when the script ended well"""
    script = ROOT / f"unreal/{what}.py"
    if what != "stop" and not script.exists():
        raise SystemExit(f"No {script}. There are: {', '.join(sorted(p.stem for p in script.parent.glob('*.py')))}")
    if what != "stop" and not (ROOT / f"characters/{who}/recipe.json").exists():
        raise SystemExit(f"No character {who!r} with a recipe.json in characters/")
    for folder in (BOX, LOG.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if what != "stop" and ROOT != SOURCE:
        if not (ROOT / "characters" / who).samefile(SOURCE / "characters" / who):
            raise ValueError("Isolated queue must use the same fitted character")
    sys.path.insert(0, str(SOURCE / "src"))
    from likeness import native
    with open(OUT / ".turn", "w") as turn:
        with native.span("editor.queue", command=what):
            fcntl.flock(turn, fcntl.LOCK_EX)
        if what == "stop":
            stop()
            print("No Unreal of ours is running")
            return True
        if not alive():
            with native.span("editor.start"):
                begin()
        began, start = time.time(), LOG.stat().st_size
        ticket = f"{what}_{time.time_ns()}"
        page = BOX / f"{ticket}.part"
        page.write_text(json.dumps({"script": str(script), "words": {"WHO": who, **dict(word.split("=", 1) for word in words)}, "ticket": ticket}))
        page.rename(BOX / f"{ticket}.json")
        with native.span("editor.wait", command=what, ticket=ticket):
            text = wait(f"SERVED {ticket}", start, WORK)
    said = [line for line in re.findall(r"LogPython:(?: Warning:| Error:| Display:)? (.*)", text) if not line.startswith("SERVED")]
    print("\n".join(line[:1500] for line in said))
    broken = [line for line in re.findall(r"(?:Error|Fatal error): .*", text) if "FAILS" not in line]
    print(f"{what}: {time.time() - began:.0f} s, {len(broken)} errors in {LOG}")
    for line in list(dict.fromkeys(broken))[:12]:
        print("  " + line[:400])
    return bool(said) and said[-1].startswith("DONE")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(0 if main(*sys.argv[1:]) else 1)
