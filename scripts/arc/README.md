# Batch compression on ARC

Makes reeftrack's shared compressed copies (`compressed_videos/…/<name>.mp4` + `<name>.reeftrack.json`)
for the Left-camera originals on RFS, on Oxford ARC, one Slurm array task per video. Same settings
and checks as `reeftrack compress` on a Linux machine.

On ARC, in `/data/inet-synthetic/tyankov/reeftrack/compress/` (this folder's files):

| file | what |
|---|---|
| `rt_compress.py` | `check` / `make-list` / `one N` / `progress` (Python 3.9 standard library only) |
| `compress.sbatch` | the Slurm job: loads FFmpeg, runs `rt_compress.py one $SLURM_ARRAY_TASK_ID` |
| `todo.txt` | made by `make-list`: the videos still to compress, one per line |
| `status/`, `logs/` | per-task progress and logs |

RFS access: `~/.rfs_credentials` (username / password / domain, `chmod 600`), the file ARC's `rfs`
tool uses. Delete it when the batch is finished.

```
python3 rt_compress.py check
python3 rt_compress.py make-list
sbatch --array=1-1 compress.sbatch          # timing test
sbatch --array=1-<N>%8 compress.sbatch      # the rest, 8 at a time (RFS times out with more)
python3 rt_compress.py progress
squeue --clusters=arc -u $USER
```

Leftovers: each task deletes its work folder when it ends (also when Slurm stops it). To clear any
left on the nodes (e.g. from tasks killed before that fix):  `bash clean_nodes.sh`, then `cat logs/clean_*.out`.
