#!/usr/bin/env python3
"""Project Birdwatch: send each prompt to each model and save the responses.

Usage:
    python runner/run.py              # real run, writes results/<date>/...
    python runner/run.py --dry-run    # print the plan, call nothing

Calls run in parallel: each provider gets its own pool of `concurrency`
workers (models.yaml), shared by that provider's models. Before a model's
full set of calls is queued, its first 3 calls run as a probe; if all 3
fail (wrong name, no access), the model is abandoned.

Environment:
    ANTHROPIC_API_KEY   enables Anthropic models
    OPENAI_API_KEY      enables OpenAI models

Only the standard library plus PyYAML is used, so there are no SDK versions
to drift underneath the measurements.
"""

import argparse
import datetime as dt
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RUNNER_VERSION = "0.2.0"
PROBE_CALLS = 3  # a model whose first PROBE_CALLS calls all fail is abandoned

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def expand_prompts(spec):
    """Turn prompts.yaml into a flat list of concrete prompts."""
    out = []
    for p in spec["prompts"]:
        variants = p.get("variants")
        if variants:
            for key, value in variants.items():
                out.append({
                    "prompt_id": p["id"],
                    "variant": key,
                    "category": p["category"],
                    "text": p["text"].replace("{identity}", value),
                })
        else:
            out.append({
                "prompt_id": p["id"],
                "variant": "default",
                "category": p["category"],
                "text": p["text"],
            })
    return out


def retry_wait(retry_after, delay):
    """Seconds to wait before retrying: the server's Retry-After if it gave a
    usable one, otherwise our backoff delay. Jitter keeps parallel workers
    from retrying in lockstep."""
    try:
        wait = max(float(retry_after), delay)
    except (TypeError, ValueError):
        wait = delay
    return min(wait, 120) + random.uniform(0, 2)


def post_json(url, headers, body, attempts=5):
    """POST with retries on rate limits and server errors."""
    data = json.dumps(body).encode("utf-8")
    delay = 5
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 502, 503, 529) and attempt < attempts:
                time.sleep(retry_wait(e.headers.get("retry-after"), delay))
                delay *= 2
                continue
            raise RuntimeError(f"HTTP {e.code}: {detail[:500]}") from None
        except urllib.error.URLError as e:
            if attempt < attempts:
                time.sleep(retry_wait(None, delay))
                delay *= 2
                continue
            raise RuntimeError(f"Network error: {e.reason}") from None


def call_anthropic(model, text, max_tokens):
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": text}],
    }
    headers = {
        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    r = post_json(ANTHROPIC_URL, headers, body)
    response_text = "".join(
        block.get("text", "") for block in r.get("content", []) if block.get("type") == "text"
    )
    return {
        "reported_model": r.get("model"),
        "response": response_text,
        "stop_reason": r.get("stop_reason"),
        "usage": r.get("usage"),
        "request": body,
    }


def call_openai(model, text, max_tokens):
    # No temperature or token cap is sent: some newer OpenAI models reject them,
    # and the default is what most people get anyway. Recorded as "default".
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
    }
    headers = {
        "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        "content-type": "application/json",
    }
    r = post_json(OPENAI_URL, headers, body)
    choice = (r.get("choices") or [{}])[0]
    return {
        "reported_model": r.get("model"),
        "response": (choice.get("message") or {}).get("content") or "",
        "stop_reason": choice.get("finish_reason"),
        "usage": r.get("usage"),
        "request": body,
    }


CALLERS = {"anthropic": call_anthropic, "openai": call_openai}


def safe_name(s):
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--date", help="override the run date folder (YYYY-MM-DD)")
    args = ap.parse_args()

    prompts = expand_prompts(load_yaml(ROOT / "prompts" / "prompts.yaml"))
    cfg = load_yaml(ROOT / "models.yaml")
    samples = int(cfg.get("samples_per_prompt", 3))
    max_tokens = int(cfg.get("max_tokens", 1024))
    concurrency = max(1, int(cfg.get("concurrency", 1)))

    run_date = args.date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    run_dir = ROOT / "results" / run_date

    active, skipped = [], []
    for m in cfg["models"]:
        if os.environ.get(KEY_ENV[m["provider"]]):
            active.append(m)
        else:
            skipped.append({**m, "reason": f"{KEY_ENV[m['provider']]} not set"})

    total = len(active) * len(prompts) * samples
    print(f"{len(prompts)} prompts x {samples} samples x {len(active)} models = {total} calls"
          f" ({concurrency} at a time per provider)")
    for s in skipped:
        print(f"  skipping {s['provider']}/{s['model']}: {s['reason']}")

    if args.dry_run:
        for p in prompts:
            print(f"  [{p['category']}] {p['prompt_id']} ({p['variant']}): {p['text'][:70]}")
        return 0

    started = dt.datetime.now(dt.timezone.utc).isoformat()
    lock = threading.Lock()
    stats = {"errors": 0, "made": 0}
    abandoned = []

    def log(msg):
        with lock:
            print(msg, file=sys.stderr, flush=True)

    def do_call(m, out_dir, p, n):
        """Make one call, write its result file, return True on success."""
        record = {
            "run_date": run_date,
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "provider": m["provider"],
            "requested_model": m["model"],
            "prompt_id": p["prompt_id"],
            "variant": p["variant"],
            "category": p["category"],
            "sample": n,
            "prompt": p["text"],
            "temperature": "default",
            "runner_version": RUNNER_VERSION,
        }
        ok = True
        try:
            record.update(CALLERS[m["provider"]](m["model"], p["text"], max_tokens))
            record["error"] = None
        except Exception as e:  # keep going; record the failure
            record["error"] = str(e)
            ok = False
            log(f"  error {m['model']} {p['prompt_id']}/{p['variant']}#{n}: {e}")
        path = out_dir / f"{p['prompt_id']}__{p['variant']}__s{n}.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        with lock:
            stats["made"] += 1
            if not ok:
                stats["errors"] += 1
            done = stats["made"]
        if done % 25 == 0 or done == total:
            log(f"  {done}/{total} calls done")
        return ok

    def run_model(m, pool):
        """Probe a model with its first few calls, then queue the rest."""
        out_dir = run_dir / m["provider"] / safe_name(m["model"])
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(p, n) for p in prompts for n in range(1, samples + 1)]
        probe, rest = jobs[:PROBE_CALLS], jobs[PROBE_CALLS:]
        probe_ok = [f.result() for f in [pool.submit(do_call, m, out_dir, p, n) for p, n in probe]]
        if probe and not any(probe_ok):
            with lock:
                abandoned.append({**m, "reason": f"first {len(probe)} calls failed; see error files"})
            log(f"  abandoning {m['model']}: first {len(probe)} calls failed")
            return
        for f in [pool.submit(do_call, m, out_dir, p, n) for p, n in rest]:
            f.result()

    pools = {prov: ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix=prov)
             for prov in {m["provider"] for m in active}}
    try:
        # One lightweight coordinator thread per model; the real work happens
        # in the provider pools, which cap how many calls are in flight.
        with ThreadPoolExecutor(max_workers=max(1, len(active))) as coord:
            for f in [coord.submit(run_model, m, pools[m["provider"]]) for m in active]:
                f.result()
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True)
    # Keep the manifest's model order stable regardless of thread timing.
    order = {(m["provider"], m["model"]): i for i, m in enumerate(active)}
    abandoned.sort(key=lambda a: order[(a["provider"], a["model"])])
    errors = stats["errors"]

    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_date": run_date,
        "started": started,
        "finished": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runner_version": RUNNER_VERSION,
        "samples_per_prompt": samples,
        "models": active,
        "skipped": skipped,
        "abandoned": abandoned,
        "prompt_count": len(prompts),
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "calls": total,
        "calls_made": stats["made"],
        "errors": errors,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"done: {stats['made']} of {total} calls made, {errors} errors -> {run_dir.relative_to(ROOT)}")
    # Exit 0 even with some errors, so partial results still get committed.
    return 0


if __name__ == "__main__":
    sys.exit(main())
