#!/usr/bin/env python3
"""Batch-compress original videos on RFS into reeftrack's shared compressed copies, on Oxford ARC.

Same result as `reeftrack compress` on a laptop (reeftrack.library.Library.compress, Linux
settings): every 4th frame (120 -> 30 fps), 1080p, H.264 x264 'veryfast' CRF 23 capped at 10 Mbit/s,
keyframe every 15 frames, frame count checked against the original, then
    compressed_videos/<same folders>/<name>.mp4  +  <name>.reeftrack.json   (written last = "done")
and a <name>.mp4.lock while it works, so a laptop and ARC never compress the same video at once.

RFS is not mounted on ARC: files are fetched/pushed with smbclient using the credentials file that
ARC's `rfs` tool uses (username / password / domain, chmod 600). Python 3.9 standard library only.

    python3 rt_compress.py check              # can we reach RFS? (lists the project folders)
    python3 rt_compress.py make-list          # todo.txt: Left videos with no compressed copy yet
    python3 rt_compress.py one N              # compress line N of todo.txt (what each array task runs)
    python3 rt_compress.py progress           # progress bar of the whole batch
"""
import argparse
import datetime as dt
import getpass
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
SHARE = os.environ.get("RT_SHARE", "//connect.ox.ac.uk/RFS")
ROOT = os.environ.get("RT_ROOT", "Triggerfish Navigation")            # project folder on RFS
ORIGINALS = f"{ROOT}/originaldata"
COMPRESSED = f"{ROOT}/fish_in_the_wild/compressed_videos"
CRED = Path(os.environ.get("RT_CRED", Path.home() / ".rfs_credentials"))
TODO = HERE / "todo.txt"
STATUS = HERE / "status"            # one small file per task: running <pct> / done / skipped / failed
# reeftrack's library settings (reeftrack.library.LibrarySettings) and Linux "fast" encoder args
HEIGHT, PROXY_FPS, BITRATE, GOP = 1080, 30.0, "10M", 15
ENCODER = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-maxrate", BITRATE, "-bufsize", "20M"]
LOCK_STALE_H = 6.0


# ---- RFS via smbclient -----------------------------------------------------------------------------
def smb(cmds: str, check: bool = True, timeout_min: float = None) -> str:
    """Run smbclient commands (';'-separated) on the RFS share; returns its output."""
    if not CRED.exists():
        sys.exit(f"credentials file {CRED} not found (see the instructions: username / password / domain, chmod 600)")
    if CRED.stat().st_mode & 0o077:
        sys.exit(f"{CRED} must be readable only by you: chmod 600 {CRED}")
    try:
        r = subprocess.run(["smbclient", SHARE, "-A", str(CRED), "-c", cmds], capture_output=True, text=True,
                           timeout=timeout_min * 60 if timeout_min else None)
    except subprocess.TimeoutExpired:  # a transfer that hangs (RFS overloaded): give up and let smb_retry retry
        raise RuntimeError(f"smbclient failed ({cmds[:120]}): IO_TIMEOUT (no finish after {timeout_min:g} min)") from None
    out = r.stdout + r.stderr
    if check and (r.returncode != 0 or "NT_STATUS_LOGON_FAILURE" in out):
        raise RuntimeError(f"smbclient failed ({cmds[:120]}): {out.strip()[-400:]}")
    return out


def smb_retry(cmds: str, tries: int = 3) -> str:
    """smb() for big transfers: RFS times out when it is busy, so wait and try again."""
    for k in range(1, tries + 1):
        try:
            return smb(cmds, timeout_min=15)  # a normal 1-11 GB transfer takes 1-3 min
        except RuntimeError as e:
            if k == tries or not any(s in str(e) for s in ("IO_TIMEOUT", "CONNECTION", "NETWORK")):
                raise
            log(f"RFS busy ({str(e)[-80:]}); retry {k}/{tries - 1} in {2 * k} min")
            time.sleep(120 * k)
    raise AssertionError


def q(p: str) -> str:
    return '"' + p.replace('"', '\\"') + '"'


def remote_ls(path_glob: str) -> dict:
    """{name: size} of remote files matching a path/glob (empty if none)."""
    out = smb(f"ls {q(path_glob)}", check=False)
    files = {}
    for line in out.splitlines():
        m = re.match(r"^\s{2}(.+?)\s+([A-Z]*)\s+(\d+)\s+\w{3} \w{3}\s+\d+ [\d:]+ \d{4}$", line)
        if m and m.group(1) not in (".", ".."):
            files[m.group(1)] = int(m.group(3))
    return files


def remote_mkdirs(path: str) -> None:
    parts = PurePosixPath(path).parts
    for i in range(1, len(parts) + 1):
        smb(f"mkdir {q('/'.join(parts[:i]))}", check=False)  # "already exists" is fine


# ---- video helpers (as in reeftrack.io.video) -------------------------------------------------------
def probe(path: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_frames,codec_name,duration", "-of", "json", str(path)],
                       capture_output=True, text=True)
    s = json.loads(r.stdout or "{}").get("streams")
    if r.returncode or not s:
        raise ValueError(f"ffprobe could not read {path}: {r.stderr.strip()[-300:]}")
    s = s[0]
    fps = Fraction(s["r_frame_rate"])
    n = int(s.get("nb_frames") or round(float(s["duration"]) * fps))
    return {"fps": fps, "n_frames": n}


def ffmpeg_cmd(src: Path, dst: Path, fps: Fraction, n_frames: int):
    """reeftrack.io.video.build_proxy_command for the whole video (start 0, no rotation), Linux."""
    stride = max(1, round(float(fps) / PROXY_FPS))
    n_proxy = (n_frames - 1) // stride + 1
    end_excl = (n_proxy - 1) * stride + 1
    rate = Fraction(float(fps)).limit_denominator(100000) / stride
    filters = [f"trim=start_frame=0:end_frame={end_excl}", "setpts=PTS-STARTPTS",
               f"select='not(mod(n\\,{stride}))'", f"scale=-2:{HEIGHT}:flags=area",
               f"setpts=N/({rate.numerator}/{rate.denominator}*TB)"]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1", "-y",
           "-i", str(src), "-an", "-sn", "-dn", "-vf", ",".join(filters), "-fps_mode", "cfr",
           *ENCODER, "-g", str(GOP), "-pix_fmt", "yuv420p", "-r", f"{rate.numerator}/{rate.denominator}", str(dst)]
    return cmd, stride, n_proxy


# ---- status files (for the progress bar) -------------------------------------------------------------
def set_status(n: int, text: str) -> None:
    STATUS.mkdir(exist_ok=True)
    tmp = STATUS / f"{n}.tmp"
    tmp.write_text(f"{text}\t{int(time.time())}\n")
    tmp.replace(STATUS / f"{n}.txt")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---- commands ------------------------------------------------------------------------------------
def cmd_check(_):
    log(f"listing {SHARE}/{ROOT} ...")
    print(smb(f"ls {q(ROOT + '/*')}"))
    for sub in ("originaldata/folderB.txt", "fish_in_the_wild/compressed_videos"):
        found = remote_ls(f"{ROOT}/{sub}")
        print(("OK   " if found else "MISSING ") + f"{ROOT}/{sub}")


def cmd_make_list(a):
    """todo.txt = Left-camera originals in folderB.txt without a finished compressed copy on RFS."""
    local = HERE / "folderB.txt"
    smb(f"get {q(ORIGINALS + '/folderB.txt')} {q(str(local))}")
    rels = []
    for line in local.read_text().splitlines():
        rel = line.strip().lstrip("./")
        if (rel and "/left/" in f"/{rel.lower()}" and rel.lower().endswith((".mp4", ".mov"))
                and ".sb-" not in rel and " copy" not in rel):  # skip macOS safe-save temp copies
            rels.append(rel)
    skip_file = HERE / "skip.txt"  # originals known to be damaged on RFS: one path per line, '#' comments
    skip = {s.split("#")[0].strip() for s in skip_file.read_text().splitlines()} if skip_file.exists() else set()
    skipped = [r for r in rels if r in skip]
    rels = [r for r in rels if r not in skip]
    done, by_dir = [], {}
    for rel in rels:
        by_dir.setdefault(str(PurePosixPath(rel).parent), []).append(rel)
    todo = []
    for i, (d, items) in enumerate(sorted(by_dir.items()), 1):
        have = remote_ls(f"{COMPRESSED}/{d}/*.reeftrack.json")
        for rel in items:
            (done if f"{PurePosixPath(rel).stem}.reeftrack.json" in have else todo).append(rel)
        print(f"\rchecking compressed copies: folder {i}/{len(by_dir)}", end="", flush=True)
    print()
    TODO.write_text("\n".join(todo) + "\n")
    shutil.rmtree(STATUS, ignore_errors=True)
    print(f"{len(rels)} Left videos listed: {len(done)} already compressed, {len(todo)} to do -> {TODO}"
          + (f"  ({len(skipped)} damaged originals in skip.txt left out)" if skipped else ""))
    print(f"submit with:  sbatch --array=1-{len(todo)}%8 compress.sbatch   (at most 8 at once: RFS times out with more)")


def cmd_one(a):
    n = a.n
    rels = [r for r in TODO.read_text().splitlines() if r.strip()]
    rel = PurePosixPath(rels[n - 1])
    rdir = f"{COMPRESSED}/{rel.parent}"
    stem = rel.stem
    base = Path(os.environ.get("TMPDIR", "/tmp"))
    work = base / f"rtc_{n}"
    # Slurm stops a task with SIGTERM (time limit, scancel): turn it into an exception so `finally`
    # below still deletes the work folder and the lock, instead of leaving GBs on the node's disk.
    def on_term(*_):
        raise SystemExit("stopped by Slurm (time limit or scancel)")
    signal.signal(signal.SIGTERM, on_term)
    clean_orphans(base)
    t0 = time.time()
    own_lock = False  # only ever delete a lock this task made (another one may be Rosie's laptop)
    try:
        work.mkdir(parents=True, exist_ok=True)
        log(f"task {n}/{len(rels)}: {rel}  (work dir {work}, {shutil.disk_usage(work).free / 2**30:.0f} GB free)")
        if f"{stem}.reeftrack.json" in remote_ls(f"{rdir}/{stem}.reeftrack.json"):
            log("already compressed on RFS: nothing to do")
            set_status(n, "skipped already-done")
            return
        lock = remote_ls(f"{rdir}/{stem}.mp4.lock")
        if lock:
            got = work / "lock"
            smb(f"get {q(rdir + '/' + stem + '.mp4.lock')} {q(str(got))}", check=False)
            who = got.read_text().strip() if got.exists() else "someone"
            age_h = lock_age_h(who, smb(f"allinfo {q(rdir + '/' + stem + '.mp4.lock')}", check=False))
            if age_h is None:
                log(f"could not tell how old the lock is ({who}): treating it as in use")
                age_h = 0.0
            if age_h < LOCK_STALE_H:
                log(f"being compressed elsewhere ({who}, {age_h:.1f} h ago): skipping")
                set_status(n, "skipped busy")
                return
        remote_mkdirs(rdir)
        lockfile = work / f"{stem}.mp4.lock"
        lockfile.write_text(f"{getpass.getuser()} on ARC {platform.node()} at {dt.datetime.now():%Y-%m-%d %H:%M}")
        smb(f"put {q(str(lockfile))} {q(rdir + '/' + lockfile.name)}")
        own_lock = True

        set_status(n, "running fetching")
        src = work / rel.name
        remote_size = remote_ls(f"{ORIGINALS}/{rel}").get(rel.name)
        if not remote_size:
            raise RuntimeError("original not found on RFS")
        wait_for_space(work, remote_size * 1.4)  # original + compressed copy
        log(f"fetching original from RFS ({remote_size / 2**30:.1f} GB) ...")
        smb_retry(f"get {q(ORIGINALS + '/' + str(rel))} {q(str(src))}")
        if src.stat().st_size != remote_size:
            raise RuntimeError(f"fetch incomplete: got {src.stat().st_size} of {remote_size} bytes")
        gb = src.stat().st_size / 2**30
        log(f"fetched {gb:.1f} GB in {(time.time() - t0) / 60:.1f} min")

        try:
            info = probe(src)
        except ValueError as e:  # the full file arrived (size checked), so the original itself is damaged
            raise RuntimeError(f"original on RFS is unreadable (corrupt?): {e}") from None
        out = work / f"{stem}.mp4"
        cmd, stride, n_proxy = ffmpeg_cmd(src, out.with_suffix(".partial.mp4"), info["fps"], info["n_frames"])
        log(f"{info['n_frames']} frames @ {float(info['fps']):.2f} fps -> {n_proxy} frames @ "
            f"{float(info['fps']) / stride:.2f} fps, {HEIGHT}p")
        t1 = time.time()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        last = -5
        for line in proc.stdout:
            if line.startswith("frame="):
                pct = int(100 * int(line.split("=", 1)[1] or 0) / n_proxy)
                if pct >= last + 5:
                    last = pct
                    el = time.time() - t1
                    eta = el / max(pct, 1) * (100 - pct) / 60
                    log(f"encoding {pct:3d}%  ({el / 60:.1f} min so far, ~{eta:.0f} min left)")
                    set_status(n, f"running {pct}")
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {proc.stderr.read()[-500:]}")
        out.with_suffix(".partial.mp4").replace(out)
        got = probe(out)["n_frames"]
        if got != n_proxy:
            raise RuntimeError(f"compressed copy has {got} frames, expected {n_proxy}")
        log(f"encoded and verified {got} frames in {(time.time() - t1) / 60:.1f} min ({out.stat().st_size / 2**30:.2f} GB)")
        src.unlink()

        set_status(n, "running uploading")
        part = f"{rdir}/{stem}.mp4.uploading"
        smb_retry(f"put {q(str(out))} {q(part)}")
        smb(f"del {q(rdir + '/' + stem + '.mp4')}", check=False)  # a stale copy without info file
        smb(f"rename {q(part)} {q(rdir + '/' + stem + '.mp4')}")
        size = remote_ls(f"{rdir}/{stem}.mp4").get(f"{stem}.mp4")
        if size != out.stat().st_size:
            raise RuntimeError(f"upload size mismatch: RFS has {size}, local {out.stat().st_size}")
        sidecar = work / f"{stem}.reeftrack.json"  # as reeftrack.library.Library._write_sidecar
        sidecar.write_text(json.dumps({
            "source_rel": str(rel), "source_path": f"RFS:{ORIGINALS}/{rel}", "source_frames": info["n_frames"],
            "source_fps": float(info["fps"]), "stride": stride, "n_frames": got, "fps": float(info["fps"]) / stride,
            "height": HEIGHT, "bitrate": BITRATE, "bytes": size,
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "created_by": f"{getpass.getuser()}@{platform.node()} (ARC batch)",
        }, indent=1))
        smb(f"put {q(str(sidecar))} {q(rdir + '/' + sidecar.name)}")
        log(f"DONE {rel} in {(time.time() - t0) / 60:.1f} min")
        set_status(n, f"done {int(time.time() - t0)}")
    except (Exception, SystemExit) as e:  # noqa: BLE001
        log(f"FAILED: {e}")
        set_status(n, f"failed {str(e)[:200]}")
        raise SystemExit(1)
    finally:
        shutil.rmtree(work, ignore_errors=True)  # first: Slurm kills for good soon after SIGTERM
        if own_lock:
            smb(f"del {q(rdir + '/' + stem + '.mp4.uploading')}", check=False, timeout_min=2)
            smb(f"del {q(rdir + '/' + stem + '.mp4.lock')}", check=False, timeout_min=2)


def lock_age_h(text: str, allinfo: str):
    """Hours since a lock was made: from its text ('<user> on <machine> at YYYY-MM-DD HH:MM', as both
    reeftrack and this script write it), else from smbclient's allinfo write_time. None if unknown."""
    m = re.search(r" at (\d{4}-\d{2}-\d{2} \d{2}:\d{2})", text)
    if m:
        return (dt.datetime.now() - dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M")).total_seconds() / 3600
    m = re.search(r"write_time:\s+\w{3} (\w{3} +\d+ \d\d:\d\d:\d\d \d{4})", allinfo)
    if m:
        try:
            when = dt.datetime.strptime(re.sub(" +", " ", m.group(1)), "%b %d %H:%M:%S %Y")
            return (dt.datetime.now() - when).total_seconds() / 3600
        except ValueError:
            pass
    return None


def clean_orphans(base: Path, older_h: float = 3.0) -> None:
    """Delete rtc_* work folders of ours that nothing has touched for hours (tasks killed before the fix)."""
    me = os.getuid()
    for d in base.glob("rtc_*"):
        try:
            if d.stat().st_uid != me:
                continue
            newest = max([d.stat().st_mtime] + [f.stat().st_mtime for f in d.iterdir()])
            if time.time() - newest > older_h * 3600:
                log(f"removing leftover work folder {d}")
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def wait_for_space(work: Path, need_bytes: float, max_wait_min: int = 30) -> None:
    """Other tasks on this node share its disk: wait a while for them to finish if it is too full."""
    for k in range(max_wait_min + 1):
        free = shutil.disk_usage(work).free
        if free >= need_bytes:
            return
        if k == 0:
            log(f"only {free / 2**30:.1f} GB free on this node, need {need_bytes / 2**30:.1f} GB: waiting")
        time.sleep(60)
    raise RuntimeError(f"not enough local disk: {free / 2**30:.1f} GB free, need {need_bytes / 2**30:.1f} GB")


def cmd_progress(_):
    rels = [r for r in TODO.read_text().splitlines() if r.strip()] if TODO.exists() else []
    if not rels:
        sys.exit("no todo.txt yet: run  python3 rt_compress.py make-list")
    st = {}
    for f in STATUS.glob("*.txt") if STATUS.exists() else []:
        txt, ts = f.read_text().strip().rsplit("\t", 1)
        st[int(f.stem)] = (txt, int(ts))
    done = [k for k, v in st.items() if v[0].startswith(("done", "skipped already"))]
    # a task "running" but silent for > 90 min was killed without reporting (tasks are limited to 2 h,
    # and a running one updates at least every few minutes while encoding)
    lost = {k: (f"failed lost: stuck at '{v[0]}' and killed", v[1]) for k, v in st.items()
            if v[0].startswith("running") and time.time() - v[1] > 90 * 60}
    st.update(lost)
    running = {k: v for k, v in st.items() if v[0].startswith("running")}
    failed = {k: v for k, v in st.items() if v[0].startswith("failed")}
    busy = [k for k, v in st.items() if v[0].startswith("skipped busy")]
    n = len(rels)
    width = 40
    fill = int(width * len(done) / n)
    print(f"[{'#' * fill}{'.' * (width - fill)}] {len(done)}/{n} done ({100 * len(done) / n:.0f}%)"
          f"   running {len(running)}   failed {len(failed)}   busy elsewhere {len(busy)}"
          f"   waiting {n - len(st)}")
    times = [int(v[0].split()[1]) for k, v in st.items() if v[0].startswith("done ")]
    if times and running:
        left = n - len(done) - len(failed) - len(busy)
        per = sum(times) / len(times)
        print(f"average {per / 60:.0f} min per video; about {left * per / max(len(running), 1) / 3600:.1f} h left "
              f"at {len(running)} at a time")
    for k in sorted(running):
        txt, ts = running[k]
        what = txt.split(" ", 1)[1]
        print(f"   {k:4d}  {rels[k - 1]:60s} {what + '%' if what.isdigit() else what}"
              f"   (updated {int((time.time() - ts) / 60)} min ago)")
    for k in sorted(failed):
        print(f"   FAILED {k:4d}  {rels[k - 1]}: {failed[k][0][7:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    sub.add_parser("make-list").set_defaults(fn=cmd_make_list)
    p = sub.add_parser("one")
    p.add_argument("n", type=int)
    p.set_defaults(fn=cmd_one)
    sub.add_parser("progress").set_defaults(fn=cmd_progress)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
