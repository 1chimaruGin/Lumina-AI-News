# Test fixtures

- `hub/<org>__<name>/config.json` (or `params.json`): real configs copied from the Hugging Face Hub
  in December 2026, trimmed to the fields the estimator reads.
- `hub/<org>__<name>/README.md`: the opening part of each model card.
- `api/models_trending.json`: shaped like the Hub's `/api/models` listing. Ids, likes, downloads and
  parameter totals come from the Hub on Dec 23, 2026; `createdAt` values are approximate.
- `api/daily_papers.json`: three entries from that day's daily papers, shaped like `/api/daily_papers`.
- `feeds/`: small hand-written RSS and Atom files for parser tests. Not real news.
