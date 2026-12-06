#!/usr/bin/env bash
# Run the pipeline benchmark on the cluster several times and report the median.
#   ./bench.sh [version] [runs]      e.g. ./bench.sh 2 7
# Pushes local files and rebuilds block_forward first. Two extra warm-up runs
# are discarded, because the first runs after idle are slower (GPU clocks ramping up).
set -euo pipefail

VERSION="${1:-2}"
RUNS="${2:-5}"
DIR="$(cd "$(dirname "$0")" && pwd)"

"$DIR/sync.sh" push 2>&1 >/dev/null | grep -v '^\*\*' >&2 || true

ssh bulbasaur-1 "cd /home/cp02/cp2 && make build_pipeline >/dev/null 2>&1 && \
  ./bin/block_forward $VERSION gpu >/dev/null; ./bin/block_forward $VERSION gpu >/dev/null; \
  for i in \$(seq $RUNS); do ./bin/block_forward $VERSION gpu; done" 2>/dev/null |
awk '
  /ms\/forward pass/ { for (i = 1; i <= NF; i++) if ($i ~ /ms\/forward/) t[n++] = $(i - 1); print }
  /FAIL/             { print; failed = 1 }
  END {
    if (n == 0) { print "no timings found"; exit 1 }
    asort(t)
    med = (n % 2) ? t[(n + 1) / 2] : (t[n / 2] + t[n / 2 + 1]) / 2
    printf "median of %d runs: %.4f ms (min %.4f, max %.4f)\n", n, med, t[1], t[n]
    if (failed) print "WARNING: at least one run FAILED the correctness check"
  }'
