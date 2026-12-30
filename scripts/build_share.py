"""Write the share pages for every story and briefing in docs/news.json (the collector does this too)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radar import share, store  # noqa: E402

docs = Path(__file__).resolve().parent.parent / "docs"
doc = json.loads((docs / "news.json").read_text(encoding="utf-8"))
print(share.build(docs, doc), "files written")
# each story's share folder goes into news.json for the site's share buttons
store.save(docs / "news.json", doc)
