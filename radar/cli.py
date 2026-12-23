"""Command line: ``python -m radar run`` | ``fit MODEL`` | ``gpus``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import config as config_mod
from .gpufit import CATALOG, Settings, analyze, get_gpu, judge
from .gpufit.estimate import PRECISION_LABEL
from .http import HttpError, UrlFetcher
from .llm import make_summarizer
from .sources.hf_models import HF, fetch_config


def cmd_run(args: argparse.Namespace) -> int:
    cfg = config_mod.load(args.config)
    if args.output:
        cfg.output = args.output
    provider = "none" if args.no_llm else cfg.llm_provider
    summarizer = make_summarizer(provider, cfg.llm_model, cfg.llm_effort, cfg.focus_areas)
    from .pipeline import run

    if args.fixtures:
        from datetime import datetime

        from .fixtures import FixtureFetcher

        fetcher, now = FixtureFetcher(args.fixtures), datetime.fromisoformat(args.now) if args.now else None
    else:
        fetcher, now = UrlFetcher(), None
    result = run(
        cfg,
        fetcher,
        summarizer,
        now=now,
        dry_run=args.dry_run,
        backfill_days=args.backfill,
        art_limit=args.art,
        art_redo=args.art_redo,
        grok_usd=args.grok_usd,
    )
    print(
        f"Collected {result['collected']}, added {result['added']}, kept {result['total']} "
        f"(summaries by {summarizer.name}){' [dry run]' if args.dry_run else ''}"
    )
    return 0


def _load_model_meta(args: argparse.Namespace) -> tuple[dict | None, dict | None, dict | None]:
    if args.config_file:
        return json.loads(Path(args.config_file).read_text()), None, None
    fetcher = UrlFetcher()
    try:
        info = fetcher.json(f"{HF}/api/models/{args.model}?expand%5B%5D=safetensors&expand%5B%5D=gguf")
    except HttpError as e:
        print(f"Could not read {args.model} from the Hub: {e}", file=sys.stderr)
        info = {}
    return fetch_config(fetcher, args.model), info.get("safetensors"), info.get("gguf")


def cmd_fit(args: argparse.Namespace) -> int:
    settings = Settings(context=args.ctx, ram_gb=args.ram, kv_bytes=1.0 if args.kv8 else 2.0)
    config, safetensors, gguf = _load_model_meta(args)
    if args.params:
        safetensors = {"total": float(args.params) * 1e9}
    fp = analyze(args.model, config, safetensors, gguf, settings=settings)
    if fp is None:
        print("Could not work out the size of this model.", file=sys.stderr)
        return 1
    moe = f" ({fp.active_b:.2f}B active)" if fp.active_b < fp.params_b * 0.9 else ""
    print(f"{args.model}\n  parameters  {fp.params_b:.2f}B{moe}  [from {fp.param_source}]")
    for prec, gb in fp.weights_gb.items():
        print(f"  weights     {PRECISION_LABEL[prec]:>6}  {gb:7.2f} GB")
    print(
        f"  KV cache    {args.ctx // 1024}K ctx  {fp.kv_gb(args.ctx):7.2f} GB"
        f"  ({fp.kv_per_token_bytes / 1024:.1f} KiB/token{'' if fp.exact else ', upper bound'})"
    )
    for n in fp.notes:
        print(f"  note        {n}")
    gpus = CATALOG if args.all_gpus else [get_gpu(args.gpu)]
    print()
    for g in gpus:
        fit = judge(fp, g, settings)
        mark = {"yes": "OK   ", "tight": "TIGHT", "no": "NO   "}.get(fit.verdict, fit.verdict)
        ctx = f"  max ctx at 4-bit: {fit.max_context_q4 // 1024}K" if fit.max_context_q4 else ""
        print(f"  {mark} {g.name:<26} {fit.note}{ctx}")
    return 0


def cmd_gpus(_: argparse.Namespace) -> int:
    for g in CATALOG:
        print(f"{g.id:<20} {g.vram_gb:>5.0f} GB  {g.name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="radar", description="Lumina AI News: AI news collector with a GPU-fit check.")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="collect, summarize and write news.json")
    r.add_argument("--config", default="config.toml")
    r.add_argument("--output", help="override the output path")
    r.add_argument("--no-llm", action="store_true", help="use rule-based summaries (no API cost)")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--art-redo", action="store_true", help="also remake FLUX art with Grok")
    r.add_argument("--grok-usd", type=float, default=None, metavar="USD", help="Grok spending cap for this run")
    r.add_argument("--art", type=int, default=None, metavar="N", help="make generated card art for up to N stories")
    r.add_argument("--backfill", type=int, default=0, metavar="DAYS", help="look back DAYS days and fill the gap")
    r.add_argument("--fixtures", help="read saved files from this folder instead of the network (demo/tests)")
    r.add_argument("--now", help="pretend it is this ISO time (with --fixtures)")
    r.set_defaults(func=cmd_run)

    f = sub.add_parser("fit", help="will MODEL run on a GPU?")
    f.add_argument("model", help="Hugging Face model id, e.g. Qwen/Qwen3-8B")
    f.add_argument("--gpu", default="rtx-5070-ti")
    f.add_argument("--ctx", type=int, default=32_768)
    f.add_argument("--ram", type=float, default=32)
    f.add_argument("--kv8", action="store_true", help="assume an 8-bit KV cache")
    f.add_argument("--all-gpus", action="store_true")
    f.add_argument("--config-file", help="use a local config.json instead of the Hub")
    f.add_argument("--params", help="total parameters in billions, if known")
    f.set_defaults(func=cmd_fit)

    g = sub.add_parser("gpus", help="list known GPUs")
    g.set_defaults(func=cmd_gpus)

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    return args.func(args)
