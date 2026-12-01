#!/bin/bash
# Delete your leftover compression work folders (/tmp/rtc_*) on every node the batch ran on.
# Each node gets a tiny Slurm job (1 core, 5 min) that lists what it removes and the free space after.
# Run from the compress folder:   bash clean_nodes.sh      Results:  cat logs/clean_*.out
set -eo pipefail
cd "$(dirname "$0")"
nodes=$(grep -ho '^node [^,]*' logs/*_*.out 2>/dev/null | awk '{print $2}' | sort -u)
[ -n "$nodes" ] || { echo "no node names found in logs/"; exit 1; }
echo "nodes used by the batch: $(echo $nodes | wc -w)"
for n in $nodes; do
  sbatch --clusters=arc --partition=short --time=00:05:00 --cpus-per-task=1 --mem=1G \
    --nodelist="$n" --job-name=rt-clean --output="logs/clean_$n.out" \
    --wrap 'echo "node $(hostname)"; du -sh /tmp/rtc_* 2>/dev/null || echo "nothing left over"; find /tmp -maxdepth 1 -name "rtc_*" -user "$USER" -exec rm -rf {} +; df -h /tmp | tail -1'
done
echo "submitted. When  squeue --clusters=arc -u \$USER  shows none left:  cat logs/clean_*.out"
