"""Give stories without a picture a reused Grok illustration, on the saved news.json.

The collector does this on every run; this script applies it once to the current site.
Usage: python scripts/reuse_art.py [docs/news.json]
"""

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from radar import reuse, store  # noqa: E402
from radar.models import Item  # noqa: E402

path = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/news.json")
doc = store.load(path)
items = [Item.from_json(d) for d in doc["items"]]
kept = reuse.keep_grok_art(path.parent, items)
filled = reuse.fill(path.parent, items, datetime.now(ZoneInfo("Asia/Tokyo")).date().isoformat())
doc["items"] = [i.to_json() for i in items]
store.save(path, doc)
print(f"library +{kept}, filled {filled}")
