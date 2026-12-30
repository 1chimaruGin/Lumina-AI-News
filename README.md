# Lumina AI News

**A self-updating AI news site that answers the question every local-model user asks first: "Will it run on my machine?"**

Every three hours a GitHub Action collects new models, papers and AI news. Claude writes a short story for each one, and a GPU-fit estimator reads each open model's architecture to work out whether it fits on your GPU or Mac.

**Live site: https://1chimarugin.github.io/Lumina-AI-News/**

[![Lumina AI News front page](docs/assets/front-page.png)](https://1chimarugin.github.io/Lumina-AI-News/)

<table>
  <tr>
    <td width="50%"><img src="docs/assets/runs-locally.png" alt="Runs locally: every open model with a fit verdict and type filters"><br><sub><b>Runs locally.</b> Every open model, filtered by type, with a fit verdict.</sub></td>
    <td width="50%"><img src="docs/assets/story-fit-dark.png" alt="Will it run: memory needed at 4, 8 and 16-bit and a verdict for each GPU class, in dark mode"><br><sub><b>Will it run?</b> Memory at each precision and a verdict for every GPU class and Mac (dark mode).</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/assets/briefing.png" alt="A daily briefing: short story blocks with small bar charts"><br><sub><b>Briefings.</b> One main point, short story blocks and small charts built only from figures in the stories.</sub></td>
    <td width="50%"><img src="docs/assets/hot-news.png" alt="Hot news: the biggest story in each area this week"><br><sub><b>Hot news.</b> The biggest story in each area this week, then the rest by day.</sub></td>
  </tr>
</table>

<p align="center"><img src="docs/assets/phone.png" width="300" alt="The front page on a phone"></p>

## What's on the site

- **Front page:** a lead story, a hot-news ticker, a week-at-a-glance map of stories by area and day, filterable story cards and the latest briefing.
- **Hot news:** the biggest story in each area over the past week, ranked by how often the briefings cite it, then every other hot story by day.
- **Briefings:** a daily and a weekly summary of everything. Each opens with one main point, then three to six short story blocks (five to eight for the weekly) with a link to each story, a short trend line and a part for the site's focus area. A block can carry a small chart (compare, stat, steps or timeline), kept only when every number in it appears in the story text. Each briefing ends with its sources and a Read more link to every story.
- **Sections:** Runs locally, Models, Vision & robotics, Research, Agents, Media and Industry, plus a full page for every story with key facts, a "why it matters" line, the fit check and a link to the source.
- **Pick your machine:** choose your GPU or Mac, RAM and context length under **My machine**, and every verdict on the site follows it.
- **Light and dark mode**, and an **English / Burmese** switch.
- **Sharing:** every story and briefing has a share button for Facebook, Messenger, X, LinkedIn, Telegram, WhatsApp, Viber and TikTok, and its own share page with a link preview (see [Sharing](#sharing)).
- **Built by:** every story and briefing ends with a card that links to the author's GitHub.

## What makes it different

- **GPU fit from the real architecture, not a rule of thumb.** It reads layer counts, KV heads,
  head size, MoE experts, multi-head latent attention (DeepSeek), sliding-window layers
  (gpt-oss, Gemma-style) and linear-attention / Mamba layers (Qwen3-Next, Nemotron-H), because
  each of these changes the KV cache by an order of magnitude.
- **Real images only where reuse is allowed.** A paper gets its first figure only when arXiv lists
  it under CC BY, CC BY-SA or CC0; a model gets a picture only from its own repo, and only when the
  repo licence is permissive (Apache 2.0, MIT, BSD, CC BY, CC0). Each image is credited with its
  licence. Everything else, including all news and blog images, gets generated colour art instead.
- **Generated card art where no real image is allowed.** Stories without a licensed image get an
  abstract cover from Grok Imagine Image 2.0 (with `GROK_API_KEY`, capped at `grok_usd_per_run` a
  run), or from FLUX.1 schnell (Apache 2.0) on Cloudflare Workers AI's free tier when there is no
  Grok key, the cap is reached or the Grok credit runs out. Claude looks
  at every image before it goes live (fits the story, no garbled text or logos, not broken); a failed
  image is made again once, then the story keeps its colour art. Each run stays under the free
  daily allowance and every image is labelled as AI-made. Set `CLOUDFLARE_API_TOKEN` and
  `CLOUDFLARE_ACCOUNT_ID` as repo secrets to turn it on. When no image maker is available, a story
  borrows the best-fitting earlier Grok illustration from `docs/art/library/` (same area and model
  types first), and gets its own picture on a later run if a maker is free again.
- **Every model is tagged by type.** LLM, VLM, VLA, Omni, World model, 3D, Image gen, Video gen,
  Speech, Audio & music and Embedding, and a model can have several. Hugging Face models are tagged
  from their own pipeline tag, repo tags and config; other model stories are tagged by Claude from
  the source text. The tags show on every card and work as filters on the Models and Runs locally
  pages.
- **Fit checks for every open model, not only LLMs.** Image, video, 3D, speech and robot models get
  a memory estimate too, from their weight files when there is no config, plus working memory for
  the picture, frames or views they make. Those cards say the estimate is rough.
- **Covers the GPUs people actually own.** 26 consumer cards (RTX 30, 40 and 50 series, Radeon,
  Intel Arc) grouped into 8, 10, 12, 16, 24 and 32 GB classes, plus Macs with 16 to 128 GB of
  unified memory, plus a few data-center cards for reference. Macs get the share of memory macOS
  gives the GPU, and no RAM offload.
- **Pick your own GPU, context and RAM in the browser.** The page re-runs the same estimate in
  JavaScript. A test runs that JavaScript in Node and checks it agrees with the Python version on
  every GPU in the catalog.
- **Reads like a news site.** Front page, Hot news, Briefings, sections and a story page for
  every item. Links are plain URLs (`#/s/<id>`, `#/b/<type>-<date>`, `#/hot`), so the back button
  and sharing work.
- **Briefings that check their own charts.** Claude writes each briefing as structured output;
  `radar/briefshape.py` drops any chart whose numbers don't appear in the story text, and caps
  the number of blocks and charts.
- **No required dependencies.** The pipeline runs on the Python standard library. The Anthropic
  SDK is optional; without an API key the feed still updates, with rule-based summaries.
- **Runs offline.** `--fixtures` replays saved Hub responses, so the whole pipeline can be tried and
  tested without network access or keys.

## How it works

```mermaid
flowchart LR
  subgraph Action["GitHub Action (every 3 h)"]
    A[Hugging Face<br/>trending models] --> C
    B[HF daily papers<br/>arXiv · lab RSS] --> C
    C[Collect + dedupe] --> D[GPU-fit estimate<br/>config.json → VRAM]
    D --> E[Claude: area, story,<br/>Burmese, briefings]
    E --> F[Merge, prune,<br/>daily / weekly digest]
  end
  F --> G[(docs/news.json)]
  G --> H[GitHub Pages<br/>docs/index.html]
  H --> I{Visitor picks GPU,<br/>RAM, context}
```

| Path | What it does |
| --- | --- |
| `radar/sources/` | Collectors for the Hub API, daily papers, arXiv and RSS/Atom feeds. A failing source is logged and skipped. |
| `radar/gpufit/` | Architecture parser, parameter counter, memory estimator and GPU catalog. |
| `radar/llm/` | Claude summarizer (structured JSON output) and the rule-based fallback. |
| `radar/pipeline.py` | One run: collect → fit → summarize new items only → merge → digests → write. |
| `docs/` | The news site (one static HTML file) and the JSON it reads. |
| `radar/briefshape.py` | Checks each briefing: story blocks, small charts, and that every number in a chart appears in its story. |
| `radar/share.py` | Share pages and link previews for every story and briefing. |
| `tests/` | 110 tests; fixtures are real configs copied from the Hub. |

### Burmese

Readers can switch the site between English and Burmese with the button in the top bar. New stories get a Burmese headline and "In short" bullets, and briefings get a full Burmese version, from Claude Sonnet 5.6 as the collector runs (`[burmese]` in `config.toml`). All Burmese is written in one formal register (`style = "formal"`). Headlines use Noto Serif Myanmar and body text Noto Sans Myanmar, with their own line height and a dark mode tuned for the script. A story with no Burmese yet, or one whose translation failed twice, shows in English.

### Stories from the Claude news hub

The author also keeps a Claude-run news page that watches sources the collector can't reach (lab posts without feeds, newsletters, news roundups). `scripts/sync_hub.sh HUB_JSON` brings its stories here: every story from the last 7 days that the site doesn't have yet is added as a curated story, duplicates of stories the collector already found are skipped (same title, a cited post title, or mostly the same key words within two days), and each decision is kept in `data/hub_sync.json`. The next collector run writes their bullets, type tags and card art.

## The GPU-fit estimate

```
total = weights(precision) + KV cache(context) + overhead
```

- **Parameters** come from the Hub's safetensors metadata when available, then GGUF metadata,
  then an estimate from `config.json`, then the model name (`30B-A3B`). The config estimate is
  within 4% of the published size for Qwen3-8B, Qwen3-30B-A3B, Mixtral-8x7B, DeepSeek-V3,
  Qwen3-Next-80B and Qwen2.5-VL-7B (see `tests/test_arch_params.py`).
- **Weights** = parameters × bits per weight ÷ 8, with 16, 8.5 and 4.5 bits per weight. The half
  bit covers the scales that quantized formats store.
- **KV cache** per token = (layers with a growing cache) × 2 × KV heads × head size × 2 bytes.
  MLA models store one latent vector per layer instead. Sliding-window layers stop growing at the
  window. Linear-attention and Mamba layers keep a fixed state and add nothing per token.
- **Overhead** = 1 GB for the CUDA context and buffers, and 0.5 GB of VRAM is kept free.
- **Macs**: the GPU can use about two thirds of unified memory up to 36 GB and three quarters
  above that, so a 32 GB Mac counts as about 21 GB of GPU memory. There is no separate RAM to
  offload into.
- **Verdict**: *Runs* if the total fits in GPU memory at 4-bit or better (the page says the best
  precision). *Tight* if it only fits with layers offloaded to up to 75% of system RAM; the page
  says whether it stays usable (MoE models with few active parameters do). *No* otherwise.

Try it from the command line:

```console
$ python -m radar fit Qwen/Qwen3-30B-A3B --all-gpus
Qwen/Qwen3-30B-A3B
  parameters  30.53B (3.35B active)  [from safetensors]
  weights     16-bit    56.87 GB
  weights      8-bit    30.21 GB
  weights      4-bit    15.99 GB
  KV cache    32K ctx     3.00 GB  (96.0 KiB/token)
  TIGHT RTX 3060 12 GB             About 20.0 GB at 4-bit, 8.5 GB over your VRAM. Runs with layers in RAM; still usable since 3.4B of 30.5B are active.
  OK    RTX 4090 24 GB             Fits at 4-bit: about 20.0 GB with 32K context.  max ctx at 4-bit: 40K
  TIGHT RTX 5070 Ti 16 GB          About 20.0 GB at 4-bit, 4.5 GB over your VRAM. Runs with layers in RAM; still usable since 3.4B of 30.5B are active.
  OK    RTX 5090 32 GB             Fits at 4-bit: about 20.0 GB with 32K context.  max ctx at 4-bit: 40K
  OK    H100 80 GB                 Fits at 16-bit: about 60.9 GB with 32K context.  max ctx at 4-bit: 40K
  ...
```

### Limits

- It is an estimate, not a benchmark. Real use varies by runtime (llama.cpp, vLLM, Ollama),
  quant format, batch size and vision inputs.
- Models that compress or share their KV cache in new ways (for example DeepSeek-V4.1's
  compressed layers) are flagged, and their KV figure is an upper bound.
- Models with n-gram embedding tables report very large parameter counts; some runtimes keep those
  tables in CPU memory, so the real GPU need can be lower. The card notes this.
- Diffusion, audio and 3D models get a weights-only figure.
- Gated models need an `HF_TOKEN` to read their config.

## Run it locally

```bash
git clone https://github.com/1chimaruGin/Lumina-AI-News && cd Lumina-AI-News
python -m venv .venv && . .venv/bin/activate
pip install -e ".[llm,dev]"

# offline demo with saved Hub data, no keys needed
python -m radar run --fixtures tests/fixtures --now 2026-12-23T03:30:00+00:00 --no-llm --output /tmp/news.json

# real run (Claude summaries if a key is available, rules otherwise)
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python -m radar -v run

# look at the site
python -m http.server -d docs 8000   # then open http://localhost:8000

pytest -q
```

## Settings

Everything lives in `config.toml`: the default GPU for the stored verdict (`python -m radar gpus`
lists them; visitors can pick any GPU on the page), RAM, context length, sources and feed list, how many days to keep, the weekday for the weekly summary, and the
Claude model. The default model is `claude-opus-5-6` at low effort with server-side refusal
fallbacks on; it needs an organization with 30-day data retention. Any other Claude model id works.
Set `provider = "none"` to never call an API.

Only items not seen before are summarized, in batches of 25, so each run costs one or two
requests.

To fill a gap, for example on a new install, run with `--backfill 7` (or start the **Collect news**
workflow by hand with `backfill_days` set). It looks back that many days, dates each find by its
release day, rewrites rule-written summaries with Claude where the source still has the text, and
writes a briefing for each of those days.

## Deploy your own

1. Fork or copy the repository.
2. Settings → Pages → *Deploy from a branch* → `main` / `docs`.
3. Optional: Settings → Secrets → Actions → add `ANTHROPIC_API_KEY` (and `HF_TOKEN` for gated
   models). Without it the Action uses rule-based summaries.
4. The **Collect news** workflow runs every 3 hours (GitHub sometimes starts a scheduled run late or skips one), or start it by hand from the Actions tab.

## Sharing

Every story has its own share page at `s/<month>/<day>/<slug>/` (and `.../my/` in Burmese), and every
briefing at `b/<type>-<date>/`, written by `radar/share.py` after each collector run and each sync. Link previews
on Facebook, Messenger, Viber, Telegram, X and LinkedIn read that page's title, summary and 1200x630
picture. The page holds the story itself, so a shared link keeps working after the story leaves the
site; while the story is still on the site, the page forwards readers to it. Stories that had a page before Dec 30, 2026 keep
their first address, `s/<slug>/`. Day folders keep each folder well under GitHub's limit of 3,000 entries;
`s/where.json` lists them, and `s/?k=<slug>` opens a story's page from its id alone. TikTok takes no links
from websites, so its button draws a 1080x1920 picture of the story in the browser, to share from the
phone's share menu or save for a photo post.

## License

MIT
