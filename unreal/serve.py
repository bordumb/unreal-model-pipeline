"""Keeps one Unreal open and runs the scripts that src/likeness/ue.py hands it, one after another, each with fresh copies of our own files."""
import json, os, pathlib, runpy, sys, types

import unreal

HERE = pathlib.Path(__file__).resolve().parent
BOX = HERE.parent / "out/likeness/serve"
REST = 5
sys.path.insert(0, str(HERE))
now = {"ticket": "", "steps": [], "tick": 0, "inside": False}
sys.modules["kept"] = types.ModuleType("kept")                 # what a script leaves here is still there for the next one: unreal/studio.py keeps its scenes


def fresh():
    for name in [n for n, m in sys.modules.items() if str(getattr(m, "__file__", "") or "").startswith(str(HERE)) and n != "__main__"]:
        del sys.modules[name]
    import job
    return job


def pace(most):
    """How many frames a second Unreal draws; 0: as many as it can. With nothing to do it needs no core of its own."""
    unreal.SystemLibrary.execute_console_command(None, f"t.MaxFPS {most}")


def begin(page):
    pace(0)
    told = json.loads(page.read_text())
    page.unlink()
    for key in [k for k in os.environ if k.startswith("LIKENESS_")]:
        del os.environ[key]
    os.environ.update({f"LIKENESS_{k}": v for k, v in told["words"].items()})
    if pathlib.Path(told["script"]).stem != "studio":            # it may change what the kept scenes show
        vars(sys.modules["kept"]).pop("now", None)
    job = fresh()
    now.update(ticket=told["ticket"], steps=job.STEPS, tick=0)
    with job.told():
        runpy.run_path(told["script"], run_name="__main__")


def on_tick(_seconds):
    if now["inside"]:                                          # an import lets Unreal draw frames while it works: those are not ours to use
        return
    now["inside"] = True
    try:
        one_frame()
    finally:
        now["inside"] = False


def one_frame():
    if now["ticket"]:
        if now["steps"]:                                       # a script that wants real frames gets one a tick
            job, step = sys.modules["job"], now["steps"][0]
            finished = True
            with job.told():
                finished = step(now["tick"])
            now["tick"] += 1
            if finished:
                now["steps"][:1] = []                      # a script that failed has emptied the list itself
                now["tick"] = 0
        if not now["steps"]:
            unreal.log(f"SERVED {now['ticket']}")
            now["ticket"] = ""
            pace(REST)
        return
    if (BOX / "stop").exists():
        (BOX / "stop").unlink()
        unreal.unregister_slate_post_tick_callback(handle)
        unreal.EditorPythonScripting.set_keep_python_script_alive(False)
        return
    waiting = sorted(BOX.glob("*.json"))
    if waiting:
        begin(waiting[0])


unreal.EditorPythonScripting.set_keep_python_script_alive(True)
handle = unreal.register_slate_post_tick_callback(on_tick)
pace(REST)
unreal.log("READY")
