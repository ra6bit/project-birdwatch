#!/usr/bin/env python3
"""Project Birdwatch: send each prompt to each model and save the responses.

Usage:
    python runner/run.py              # real run, writes results/<date>/...
    python runner/run.py --dry-run    # print the plan, call nothing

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
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RUNNER_VERSION = "0.1.0"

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
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"HTTP {e.code}: {detail[:500]}") from None
        except urllib.error.URLError as e:
            if attempt < attempts:
                time.sleep(delay)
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

    run_date = args.date or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    run_dir = ROOT / "results" / run_date

    active, skipped = [], []
    for m in cfg["models"]:
        if os.environ.get(KEY_ENV[m["provider"]]):
            active.append(m)
        else:
            skipped.append({**m, "reason": f"{KEY_ENV[m['provider']]} not set"})

    total = len(active) * len(prompts) * samples
    print(f"{len(prompts)} prompts x {samples} samples x {len(active)} models = {total} calls")
    for s in skipped:
        print(f"  skipping {s['provider']}/{s['model']}: {s['reason']}")

    if args.dry_run:
        for p in prompts:
            print(f"  [{p['category']}] {p['prompt_id']} ({p['variant']}): {p['text'][:70]}")
        return 0

    started = dt.datetime.now(dt.timezone.utc).isoformat()
    errors = 0
    abandoned = []
    for m in active:
        out_dir = run_dir / m["provider"] / safe_name(m["model"])
        out_dir.mkdir(parents=True, exist_ok=True)
        ok_count, err_count = 0, 0
        for p in prompts:
            # If a model's first few calls all fail (wrong name, no access),
            # stop wasting calls on it and note it in the manifest.
            if err_count >= 3 and ok_count == 0:
                abandoned.append({**m, "reason": "first 3 calls failed; see error files"})
                print(f"  abandoning {m['model']}: first 3 calls failed", file=sys.stderr)
                break
            for n in range(1, samples + 1):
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
                try:
                    record.update(CALLERS[m["provider"]](m["model"], p["text"], max_tokens))
                    record["error"] = None
                    ok_count += 1
                except Exception as e:  # keep going; record the failure
                    record["error"] = str(e)
                    errors += 1
                    err_count += 1
                    print(f"  error {m['model']} {p['prompt_id']}/{p['variant']}#{n}: {e}",
                          file=sys.stderr)
                path = out_dir / f"{p['prompt_id']}__{p['variant']}__s{n}.json"
                path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")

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
        "calls": total,
        "errors": errors,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"done: {total} calls, {errors} errors -> {run_dir.relative_to(ROOT)}")
    # Exit 0 even with some errors, so partial results still get committed.
    return 0


if __name__ == "__main__":
    sys.exit(main())
