#!/usr/bin/env bash
# One sync from the Claude news hub to the site: add missing stories, commit, push.
# Usage: scripts/sync_hub.sh HUB_JSON
# The collector writes their bullets, type tags and card art. It runs every 3 hours at :41 UTC;
# when the next run is more than 45 minutes away, this starts one now.
set -euo pipefail
hub="$1"
cd "$(dirname "$0")/.."
git pull -q --rebase origin main
python3 scripts/import_hub.py "$hub" | tee /tmp/hub_sync.log
added=$(tail -1 /tmp/hub_sync.log | cut -d' ' -f1)
git add docs/news.json data/hub_sync.json
if git diff --cached --quiet; then echo "nothing to commit"; exit 0; fi
git commit -q -m "news: sync $added stories from the Claude news hub"
git push -q origin main
echo "pushed $(git rev-parse --short HEAD)"
if [ "$added" -gt 0 ]; then
  h=$(date -u +%H); m=$(date -u +%M)
  mins=$(( ( (3 - 10#$h % 3) % 3 ) * 60 + 41 - 10#$m ))
  [ "$mins" -lt 0 ] && mins=$(( mins + 180 ))
  if [ "$mins" -gt 45 ]; then
    gh api -X POST repos/1chimaruGin/Lumina-AI-News/actions/workflows/collect.yml/dispatches -f ref=main
    echo "collector started now (next scheduled run was $mins min away)"
  else
    echo "collector runs in about $mins min"
  fi
fi
