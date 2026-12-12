#!/usr/bin/env bash
set -euo pipefail

COMMIT_MSG="${1:-chore(data): update exported market JSON}"
REPO_ROOT="$(pwd)"
DATA_SRC="$REPO_ROOT/data"

if [ ! -d "$DATA_SRC" ] || [ -z "$(find "$DATA_SRC" -type f -name '*.json' -print -quit)" ]; then
  echo "No JSON files found under data/; skipping data branch publish."
  exit 0
fi

WORKTREE_DIR="$(mktemp -d)"
cleanup() {
  git -C "$REPO_ROOT" worktree remove --force "$WORKTREE_DIR" >/dev/null 2>&1 || rm -rf "$WORKTREE_DIR"
}
trap cleanup EXIT

git config user.name "${GIT_AUTHOR_NAME:-github-actions[bot]}"
git config user.email "${GIT_AUTHOR_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"

BRANCH_EXISTS=0
if git ls-remote --exit-code --heads origin data >/dev/null 2>&1; then
  BRANCH_EXISTS=1
  git fetch --depth=1 origin data:refs/heads/data
  git worktree add "$WORKTREE_DIR" data
else
  EMPTY_TREE="$(git hash-object -t tree /dev/null)"
  ORPHAN_COMMIT="$(git commit-tree "$EMPTY_TREE" -m "chore(data): initialize orphan data branch")"
  git update-ref refs/heads/data "$ORPHAN_COMMIT"
  git worktree add "$WORKTREE_DIR" data
fi

# Merge new exported files onto existing data branch without clobbering sibling artifacts
mkdir -p "$WORKTREE_DIR/data"
cp -r "$DATA_SRC"/. "$WORKTREE_DIR/data/"

# Defensive privacy guard: never publish personal ledger or local secrets
find "$WORKTREE_DIR" -type f \( -name "*paper_trades*" -o -name "*.local.json" -o -name ".env*" \) -delete

# Rebuild index inside worktree so index.json reflects all accumulated tickers on `data` branch
PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" python - "$WORKTREE_DIR/data" "$REPO_ROOT/watchlist.json" <<'PY'
import sys
from pathlib import Path
from export_state import rebuild_index

rebuild_index(data_dir=Path(sys.argv[1]), watchlist_path=Path(sys.argv[2]))
PY

git -C "$WORKTREE_DIR" add data
if git -C "$WORKTREE_DIR" diff --cached --quiet; then
  echo "No changes to publish on data branch."
  exit 0
fi

git -C "$WORKTREE_DIR" commit -m "$COMMIT_MSG"

# Push with retry/rebase if another workflow updated `data` concurrently
if [ "$BRANCH_EXISTS" -eq 1 ]; then
  for attempt in 1 2 3; do
    if git -C "$WORKTREE_DIR" push origin data; then
      echo "Published exported JSON to origin/data (attempt $attempt)."
      exit 0
    fi
    echo "Push conflict on attempt $attempt; rebasing on origin/data..."
    git -C "$WORKTREE_DIR" fetch --depth=1 origin data
    git -C "$WORKTREE_DIR" rebase -X ours origin/data
  done
  echo "Failed to push to origin/data after 3 attempts."
  exit 1
else
  git -C "$WORKTREE_DIR" push -u origin data
  echo "Initialized and published origin/data."
fi
