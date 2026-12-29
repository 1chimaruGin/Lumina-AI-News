"""Write the share pages for every story and briefing in docs/news.json (the collector does this too)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from radar import share  # noqa: E402

docs = Path(__file__).resolve().parent.parent / "docs"
print(share.build(docs, json.loads((docs / "news.json").read_text(encoding="utf-8"))), "files written")
