#!/usr/bin/env bash
# Sync the project between this machine and the cluster.
#   ./sync.sh push   local -> remote
#   ./sync.sh pull   remote -> local (previews the changes and asks before overwriting)
set -euo pipefail

REMOTE="bulbasaur-1:/home/cp02/cp2/"
LOCAL="$(cd "$(dirname "$0")" && pwd)/"
OPTS=(-az --itemize-changes
      --exclude .git --exclude build --exclude bin --exclude logs
      --exclude third_party --exclude '*.pdf' --exclude .cache)

case "${1:-}" in
  push)
    rsync "${OPTS[@]}" "$LOCAL" "$REMOTE"
    ;;
  pull)
    changes="$(rsync "${OPTS[@]}" --dry-run "$REMOTE" "$LOCAL")"
    if [ -z "$changes" ]; then echo "Already in sync."; exit 0; fi
    echo "$changes"
    read -rp "Overwrite these local files with the remote versions? [y/N] " ok
    [ "$ok" = y ] && rsync "${OPTS[@]}" "$REMOTE" "$LOCAL"
    ;;
  *)
    echo "Usage: $0 push|pull" >&2; exit 1
    ;;
esac
