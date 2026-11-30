"""Resumable step orchestrator for the PA4 pipeline (called by run_overnight.sh; usable on its own).

    python -m scripts.pipeline plan   [--group night1 | --phases task1,task2a]   # steps, status, time estimate
    python -m scripts.pipeline run    [--group night1 | --phases ...] [--only ID_GLOB] [--dry-run]
    python -m scripts.pipeline run    --stop-at 07:30                             # pause by itself at that time
    python -m scripts.pipeline pause  [--now]          # from another terminal: pause after the current step / now
    python -m scripts.pipeline status                                             # print STATUS.txt
    python -m scripts.pipeline reset  STEP_ID_GLOB                                # forget a done marker (asks first)

Queue-everything use: `run` with no group runs the group "all": every step that can run (implemented, dependencies
DONE) is run, the rest are passed over, and passes repeat until nothing new can start. Pausing: `pause` stops after
the running step finishes; `pause --now`, Ctrl+C or reaching --stop-at kills the running step, which becomes
INTERRUPTED (not failed, no retry used up) and starts again on the next `run`, resuming from its own recovery
checkpoint or skipping its finished sub-units. DONE steps stay done. Resume = run the same command again.

Steps, dependencies, time estimates and declared outputs live in configs/pipeline.yaml.

Completion contract. A step is DONE only when (a) its process exited 0 *and* (b) every declared output exists; the
runner then writes <state>/done/<id>.json (timestamp, duration, attempt, command, output sizes). On the next
invocation DONE steps are skipped, and a done marker whose outputs have disappeared is treated as stale and rerun.
A step that exits non-zero is retried (default once, after a pause); a step that exceeds its time limit is killed
and counts as a failed attempt. Exit code 3 from a step means "paused with a recovery checkpoint" and is not retried.
Steps whose dependencies are not DONE are BLOCKED; steps whose implementation file does not exist yet are
NOT_IMPLEMENTED. Neither stops independent steps from running. Steps should themselves skip finished sub-units and
resume from recovery checkpoints, so a retry continues instead of restarting.

Runner exit codes: 0 every selected step DONE, 2 something FAILED/BLOCKED/NOT_IMPLEMENTED/PAUSED, 4 another runner
holds the lock, 5 paused by the user (pause command, Ctrl+C or --stop-at).
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import itertools
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "pipeline.yaml"

DONE, FAILED, BLOCKED, NOT_IMPL, PENDING, RUNNING, PAUSED, INTERRUPTED = (
    "DONE", "FAILED", "BLOCKED", "NOT_IMPLEMENTED", "PENDING", "RUNNING", "PAUSED", "INTERRUPTED")
EXIT_USER_PAUSE = 5


class PauseNow(Exception):
    """Raised inside run_step when the user asked to stop immediately (pause --now, Ctrl+C, --stop-at)."""


@dataclass
class Step:
    id: str
    phase: str
    run: list[str]
    est_min: float
    impl: str | None = None
    after: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    retries: int = 1
    timeout_min: float | None = None
    always_rerun: bool = False
    note: str = ""
    status: str = PENDING
    detail: str = ""


# ----------------------------------------------------------------------------------------------------------- config
def _expand(raw: dict, phase: str, defaults: dict) -> list[Step]:
    matrix = raw.get("matrix") or {}
    keys = list(matrix)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(matrix[k] for k in keys))] or [{}]
    steps = []
    for combo in combos:
        def fmt(s: str) -> str:
            return s.format(**combo) if combo else s
        steps.append(Step(
            id=fmt(raw["id"]), phase=phase, run=[fmt(a) for a in shlex.split(raw["run"])],
            est_min=float(raw.get("est_min", 1)), impl=raw.get("impl"),
            after=[fmt(a) for a in raw.get("after", [])], outputs=[fmt(o) for o in raw.get("outputs", [])],
            retries=int(raw.get("retries", defaults.get("retries", 1))),
            timeout_min=raw.get("timeout_min"), always_rerun=bool(raw.get("always_rerun", False)),
            note=raw.get("note", "")))
    return steps


def load_pipeline(phases: list[str] | None, group: str | None) -> tuple[dict, list[Step], list[Step]]:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings = cfg["settings"]
    all_steps: list[Step] = []
    for phase, raws in cfg["phases"].items():
        for raw in raws:
            all_steps.extend(_expand(raw, phase, settings))
    ids = [s.id for s in all_steps]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        sys.exit(f"duplicate step ids in pipeline.yaml: {sorted(dup)}")
    if group:
        phases = cfg["groups"][group]
    selected = [s for s in all_steps if phases is None or s.phase in phases]
    return settings, all_steps, selected


# ------------------------------------------------------------------------------------------------------------ state
class State:
    def __init__(self, settings: dict):
        self.dir = ROOT / settings["state_dir"]
        self.done = self.dir / "done"
        self.logs = self.dir / "logs"
        for d in (self.dir, self.done, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        self.status_file = self.dir / "STATUS.txt"
        self.events = self.dir / "events.log"
        self.lock = self.dir / "LOCK"
        self.pause_file = self.dir / "PAUSE_REQUESTED"
        self.stop_ts: float | None = None  # --stop-at as a unix time

    def pause_mode(self) -> str | None:
        """None, 'after_step' or 'now' (an explicit request, or the --stop-at time has passed)."""
        if self.stop_ts is not None and time.time() >= self.stop_ts:
            return "now"
        if self.pause_file.exists():
            return self.pause_file.read_text(encoding="utf-8").strip() or "after_step"
        return None

    def event(self, msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.events, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def marker(self, step: Step) -> Path:
        return self.done / f"{step.id}.json"


def missing_outputs(step: Step) -> list[str]:
    return [o for o in step.outputs if not _matches(o)]


def _matches(pattern: str) -> list[str]:
    """Files matching a repo-relative (or absolute) path/glob."""
    return sorted(glob.glob(str(ROOT / pattern), recursive=True))


def deps_of(step: Step, steps_by_id: dict[str, Step]) -> list[Step]:
    out = []
    for pattern in step.after:
        matched = [s for i, s in steps_by_id.items() if fnmatch.fnmatchcase(i, pattern)]
        if not matched:
            raise SystemExit(f"step {step.id}: dependency pattern {pattern!r} matches no step")
        out.extend(matched)
    return out


def classify(step: Step, state: State) -> None:
    """Initial status from disk: DONE (valid marker), NOT_IMPLEMENTED, or PENDING."""
    marker = state.marker(step)
    if marker.exists() and not step.always_rerun:
        miss = missing_outputs(step)
        if not miss:
            step.status = DONE
            step.detail = json.loads(marker.read_text(encoding="utf-8")).get("finished_at", "")
            return
        state.event(f"STALE {step.id}: done marker present but outputs missing {miss}; will rerun")
        marker.unlink()
    if step.impl and not (ROOT / step.impl).exists():
        step.status, step.detail = NOT_IMPL, f"{step.impl} not written yet"
        return
    step.status = PENDING


# ----------------------------------------------------------------------------------------------------- environment
def keep_awake(on: bool) -> None:
    """Stop Windows from sleeping while the runner is active (the display may still turn off)."""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_AWAYMODE_REQUIRED = 0x80000000, 0x00000001, 0x00000040
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":  # os.kill(pid, 0) would *terminate* the process on Windows
        import ctypes
        PROCESS_QUERY_LIMITED_INFORMATION, STILL_ACTIVE = 0x1000, 259
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_lock(state: State) -> bool:
    if state.lock.exists():
        try:
            pid = int(state.lock.read_text().split()[0])
        except (ValueError, IndexError):
            pid = -1
        if pid > 0 and pid != os.getpid() and pid_alive(pid):
            print(f"another pipeline runner (pid {pid}) is active; see {state.status_file}", flush=True)
            return False
        state.event(f"removing stale lock from pid {pid}")
    state.lock.write_text(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return True


def kill_tree(proc: subprocess.Popen) -> None:
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()


def child_env(settings: dict, done_ids: set[str]) -> dict:
    env = dict(os.environ)
    env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_TELEMETRY="1",
               TOKENIZERS_PARALLELISM="false", PYTHONPATH=str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""))
    # After the prefetch step has pinned and downloaded every model/dataset, run offline so nothing re-resolves.
    if settings.get("offline_after") in done_ids:
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    return env


# --------------------------------------------------------------------------------------------------------- running
def run_step(step: Step, state: State, settings: dict, done_ids: set[str]) -> str:
    cmd = [sys.executable] + step.run  # every step is a Python entry point run with the venv interpreter
    limit_min = step.timeout_min or max(settings["min_timeout_min"], settings["timeout_factor"] * step.est_min)
    log_path = state.logs / f"{step.id}.log"
    for attempt in range(1, step.retries + 2):
        state.event(f"START {step.id} attempt {attempt} (est {step.est_min:g} min, limit {limit_min:g} min)")
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {attempt}: {' '.join(cmd)}\n")
            logf.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT,
                                    env=child_env(settings, done_ids))
            rc = None
            try:
                while rc is None:
                    try:
                        rc = proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        if time.time() - t0 > limit_min * 60:
                            kill_tree(proc)
                            proc.wait()
                            rc = "timeout"
                        elif state.pause_mode() == "now":
                            raise PauseNow
            except (PauseNow, KeyboardInterrupt):
                kill_tree(proc)
                proc.wait()
                logf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} interrupted by user pause\n")
                step.detail = f"interrupted {time.strftime('%m-%d %H:%M')}; restarts on next run"
                raise PauseNow
        minutes = (time.time() - t0) / 60
        if rc == 0:
            miss = missing_outputs(step)
            if not miss:
                record = dict(id=step.id, finished_at=time.strftime("%Y-%m-%d %H:%M:%S"), duration_min=minutes,
                              attempt=attempt, command=cmd, est_min=step.est_min,
                              outputs={o: _matches(o) for o in step.outputs})
                state.marker(step).write_text(json.dumps(record, indent=2), encoding="utf-8")
                state.event(f"OK    {step.id} ({minutes:.1f} min, est {step.est_min:g})")
                step.detail = record["finished_at"]
                return DONE
            rc = f"exit 0 but missing outputs {miss}"
        if rc == 3:
            state.event(f"PAUSE {step.id} (recovery checkpoint saved; resumes next invocation)")
            step.detail = "paused"
            return PAUSED
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
        state.event(f"FAIL  {step.id} attempt {attempt} ({rc}, {minutes:.1f} min). Log tail:\n    "
                    + "\n    ".join(tail))
        step.detail = f"{rc}; see {log_path}"
        if attempt <= step.retries:
            for _ in range(int(settings["retry_wait_s"])):
                if state.pause_mode() == "now":
                    raise PauseNow
                time.sleep(1)
    return FAILED


def write_status(state: State, steps: list[Step], header: str) -> None:
    counts = {k: sum(s.status == k for s in steps) for k in (DONE, RUNNING, PENDING, INTERRUPTED, FAILED, BLOCKED,
                                                             NOT_IMPL, PAUSED)}
    remaining = sum(s.est_min for s in steps if s.status != DONE)
    lines = [header, f"updated {time.strftime('%Y-%m-%d %H:%M:%S')}",
             "  ".join(f"{k}={v}" for k, v in counts.items() if v),
             f"estimated GPU time still to run: {remaining / 60:.1f} h", ""]
    lines.append(f"{'step':52s} {'phase':10s} {'est_min':>7s}  status            detail")
    for s in steps:
        lines.append(f"{s.id:52s} {s.phase:10s} {s.est_min:7.0f}  {s.status:17s} {s.detail}")
    state.status_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_run(args) -> int:
    if args.group is None and args.phases is None:
        args.group = "all"  # default: queue everything
    settings, all_steps, steps = load_pipeline(args.phases, args.group)
    if args.only:
        steps = [s for s in steps if fnmatch.fnmatchcase(s.id, args.only)]
    state = State(settings)
    by_id = {s.id: s for s in all_steps}
    for s in all_steps:
        classify(s, state)
    header = f"PA4 pipeline: group={args.group} phases={args.phases} only={args.only}"
    if args.dry_run:
        return cmd_plan(args)
    if not acquire_lock(state):
        return 4
    state.pause_file.unlink(missing_ok=True)  # a pause request from an earlier session must not stop this one
    if args.stop_at:
        if "T" in args.stop_at:  # absolute, e.g. 2026-11-26T07:30 (run_overnight.sh fixes it once per night)
            stop = datetime.fromisoformat(args.stop_at)
        else:  # HH:MM = the next occurrence of that time
            hh, mm = map(int, args.stop_at.split(":"))
            stop = datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0)
            if stop <= datetime.now():
                stop += timedelta(days=1)
        state.stop_ts = stop.timestamp()
        header += f" stop_at={stop:%Y-%m-%d %H:%M}"
    keep_awake(True)
    state.event(f"===== runner start pid={os.getpid()} {header} =====")
    paused = False
    try:
        progress = True
        while progress and not paused:  # repeat passes so a step unblocked later in a pass still gets its turn
            progress = False
            for s in steps:
                if s.status not in (PENDING, BLOCKED):
                    continue
                if state.pause_mode():
                    paused = True
                    break
                blockers = [d for d in deps_of(s, by_id) if d.status != DONE]
                if blockers:
                    if s.status != BLOCKED:
                        s.status = BLOCKED
                        s.detail = "waiting for " + ", ".join(sorted({d.id for d in blockers})[:3])
                        state.event(f"BLOCK {s.id}: {s.detail}")
                        write_status(state, steps, header)
                    continue
                s.status = RUNNING
                write_status(state, steps, header)
                done_ids = {x.id for x in all_steps if x.status == DONE}
                try:
                    s.status = run_step(s, state, settings, done_ids)
                except PauseNow:
                    s.status, paused = INTERRUPTED, True
                    state.event(f"INTERRUPTED {s.id} (user pause; it restarts on the next run)")
                    break
                except Exception as e:  # a bookkeeping error must not end the night; record it and move on
                    s.status, s.detail = FAILED, f"runner error: {type(e).__name__}: {e}"
                    state.event(f"FAIL  {s.id}: {s.detail}")
                write_status(state, steps, header)
                progress = progress or s.status == DONE
    except KeyboardInterrupt:  # Ctrl+C between steps
        paused = True
    finally:
        keep_awake(False)
        state.lock.unlink(missing_ok=True)
        state.pause_file.unlink(missing_ok=True)
    unfinished = [s for s in steps if s.status != DONE]
    if paused:
        header += "   ** PAUSED BY USER: rerun the same command to continue **"
        write_status(state, steps, header)
        state.event(f"===== PAUSED by user; {len(unfinished)} steps not done. Rerun the same command to resume =====")
        return EXIT_USER_PAUSE
    write_status(state, steps, header)
    if not unfinished:
        state.event(f"===== ALL DONE: {len(steps)} steps complete ({header}) =====")
        return 0
    summary = ", ".join(f"{s.id}={s.status}" for s in unfinished[:12])
    state.event(f"===== UNFINISHED {len(unfinished)}/{len(steps)}: {summary}{' ...' if len(unfinished) > 12 else ''}")
    return 2


def cmd_plan(args) -> int:
    settings, all_steps, steps = load_pipeline(args.phases, args.group)
    if getattr(args, "only", None):
        steps = [s for s in steps if fnmatch.fnmatchcase(s.id, args.only)]
    state = State(settings)
    for s in all_steps:
        classify(s, state)
    by_phase: dict[str, list[Step]] = {}
    for s in steps:
        by_phase.setdefault(s.phase, []).append(s)
    total = 0.0
    for phase, ss in by_phase.items():
        est = sum(s.est_min for s in ss)
        total += est
        print(f"\n## {phase}: {len(ss)} steps, ~{est / 60:.1f} h")
        for s in ss:
            print(f"  {s.id:52s} {s.est_min:6.0f} min  {s.status:16s} {s.note}")
    todo = sum(s.est_min for s in steps if s.status != DONE)
    print(f"\nTOTAL selected: ~{total / 60:.1f} h estimated; ~{todo / 60:.1f} h not yet done")
    return 0


def cmd_pause(args) -> int:
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["settings"]
    state = State(settings)
    if not state.lock.exists():
        print("no runner is active; nothing to pause")
        return 0
    state.pause_file.write_text("now" if args.now else "after_step", encoding="utf-8")
    print("pause requested:", "the running step is killed now and restarts on the next run" if args.now
          else "the runner stops after the running step finishes", f"(watch {state.events})")
    return 0


def cmd_reset(args) -> int:
    settings, all_steps, _ = load_pipeline(None, None)
    state = State(settings)
    hits = [s for s in all_steps if fnmatch.fnmatchcase(s.id, args.step) and state.marker(s).exists()]
    if not hits:
        print("no done markers match", args.step)
        return 0
    print("will forget done markers (outputs are NOT deleted):", ", ".join(s.id for s in hits))
    if input("type yes to continue: ").strip() != "yes":
        return 1
    for s in hits:
        state.marker(s).unlink()
        state.event(f"RESET {s.id} (done marker removed by user)")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "plan"):
        q = sub.add_parser(name)
        g = q.add_mutually_exclusive_group()
        g.add_argument("--group", help="named group of phases from pipeline.yaml (e.g. night1)")
        g.add_argument("--phases", type=lambda s: s.split(","), help="comma-separated phase names")
        q.add_argument("--only", help="glob over step ids, e.g. 't2b_train_dense_*'")
        if name == "run":
            q.add_argument("--dry-run", action="store_true")
            q.add_argument("--stop-at", help="HH:MM (next occurrence) or YYYY-MM-DDTHH:MM at which to pause by itself")
    sub.add_parser("status")
    pz = sub.add_parser("pause")
    pz.add_argument("--now", action="store_true", help="kill the running step instead of letting it finish")
    r = sub.add_parser("reset")
    r.add_argument("step")
    args = p.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "reset":
        return cmd_reset(args)
    if args.cmd == "pause":
        return cmd_pause(args)
    settings = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["settings"]
    f = ROOT / settings["state_dir"] / "STATUS.txt"
    print(f.read_text(encoding="utf-8") if f.exists() else "no STATUS.txt yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
