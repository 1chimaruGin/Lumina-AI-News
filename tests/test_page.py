"""The page re-implements judge() in JavaScript so visitors can pick their own GPU.
This test runs that JavaScript with Node and checks it agrees with the Python version."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import hub_config

from radar.gpufit import CATALOG, Settings, analyze, judge

PAGE = Path(__file__).parents[1] / "docs" / "index.html"


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
@pytest.mark.parametrize(
    "model,total",
    [
        ("Qwen/Qwen3-8B", None),
        ("Qwen/Qwen3-30B-A3B", 30.53e9),
        ("openai/gpt-oss-20b", None),
        ("deepseek-ai/DeepSeek-V3", 671e9),
        ("meta-models/Muse-Glimmer-1.5-30B", 29.78e9),
    ],
)
def test_js_judge_matches_python(model, total):
    js_fn = re.search(r"function judge\(fit,gpu\)\{.*?\n\}", PAGE.read_text(), re.S).group(0)
    fp = analyze(model, hub_config(model), {"total": total} if total else None)
    for ctx, ram in [(8192, 16), (32768, 32), (131072, 64)]:
        s = Settings(context=ctx, ram_gb=ram)
        expected = {g.id: judge(fp, g, s).verdict for g in CATALOG}
        script = f"""
const GIB=1024**3,PREC={{fp16:"16-bit",q8:"8-bit",q4:"4-bit"}};
const D={{gpus:{json.dumps([{"id": g.id, "vram_gb": g.vram_gb, "kind": g.kind, "gpu_share": g.gpu_share} for g in CATALOG])}}};
const FS={{overhead_gb:{s.overhead_gb},reserve_gb:{s.reserve_gb},ram_fraction:{s.ram_fraction}}};
const HW={{ram_gb:{ram},context:{ctx}}};
{js_fn}
const fit={json.dumps(fp.to_json())};const out={{}};
for(const g of D.gpus){{out[g.id]=judge(fit,g).v}}
console.log(JSON.stringify(out));
"""
        got = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
        assert got == expected, (model, ctx, ram)


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
@pytest.mark.parametrize("total,work", [(5e9, 4.0), (12e9, 1.5), (2e9, 2.0)])
def test_js_judge_matches_python_with_working_memory(total, work):
    js_fn = re.search(r"function judge\(fit,gpu\)\{.*?\n\}", PAGE.read_text(), re.S).group(0)
    fp = analyze("acme/gen-model", None, {"total": total})
    fp.work_gb = work
    s = Settings()
    expected = {g.id: judge(fp, g, s).verdict for g in CATALOG}
    script = f"""
const GIB=1024**3;
const D={{gpus:{json.dumps([{"id": g.id, "vram_gb": g.vram_gb, "kind": g.kind, "gpu_share": g.gpu_share} for g in CATALOG])}}};
const FS={{overhead_gb:{s.overhead_gb},reserve_gb:{s.reserve_gb},ram_fraction:{s.ram_fraction}}};
const HW={{ram_gb:{s.ram_gb},context:{s.context}}};
{js_fn}
const fit={json.dumps(fp.to_json())};const out={{}};
for(const g of D.gpus){{out[g.id]=judge(fit,g).v}}
console.log(JSON.stringify(out));
"""
    got = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert got == expected
