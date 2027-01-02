#!/usr/bin/env bash
# One sync from the Claude news hub to the site: add missing stories, commit, push.
# Usage: scripts/sync_hub.sh HUB_JSON
# The collector writes their bullets, type tags and card art.
set -euo pipefail
hub="$1"
cd "$(dirname "$0")/.."
git pull -q --rebase origin main
python3 scripts/import_hub.py "$hub" | tee /tmp/hub_sync.log
added=$(tail -1 /tmp/hub_sync.log | cut -d' ' -f1)
python3 scripts/build_share.py  # share pages, so new stories can be shared before the collector runs
git add -A docs/news.json data/hub_sync.json data/share_images.json docs/s docs/b docs/share
if git diff --cached --quiet; then
  echo "nothing to commit"
else
  git commit -q -m "news: sync $added stories from the Claude news hub"
  git push -q origin main
  echo "pushed $(git rev-parse --short HEAD)"
fi
# GitHub's own schedule has skipped many runs, so this also starts the collector when added
# stories need Burmese and art, or when no collector run has started for 2.5 hours. A run that is
# still going may have read news.json before this push, so wait for it first (up to 8 minutes).
# A run that already finished never saw the added stories, so it doesn't count.
for i in $(seq 1 24); do
  last=$(gh api "repos/1chimaruGin/Lumina-AI-News/actions/workflows/collect.yml/runs?per_page=1" \
    --jq '.workflow_runs[0] | "\(.status) \(.created_at)"')
  status=${last%% *}; created=${last#* }
  [ "$status" = "completed" ] && break
  sleep 20
done
age=$(( ( $(date -u +%s) - $(date -u -d "$created" +%s) ) / 60 ))
if [ "$status" != "completed" ]; then
  echo "collector still running after 8 minutes ($age min old); the next sync will catch up"
elif [ "$added" -gt 0 ] || [ "$age" -ge 150 ]; then
  gh api -X POST repos/1chimaruGin/Lumina-AI-News/actions/workflows/collect.yml/dispatches -f ref=main
  echo "collector started (last run $age min ago, $added added)"
else
  echo "collector ran $age min ago"
fi
