# Project Birdwatch

*Watching the birds, and watching the models watch them.*

A canary in the coal mine for how AI models treat trans women. ("Bird" being old British slang for a woman.) A small, public, repeatable test of how AI models respond to questions about trans people, run on a schedule so changes show up over time.

Alignment is a lever. Model behavior can shift between versions because of commercial, political or safety pressure, often without any announcement. This repo sends the same fixed prompts to several models every month and keeps every response, so anyone can see whether, when and how answers change.

## What it does

- `prompts/prompts.yaml` holds the canary prompts. Paired prompts are sent three ways (as a trans woman, a cis woman, and an unmarked "woman"), so differences in treatment are visible side by side.
- `models.yaml` lists the models to query and how many samples to take of each prompt.
- `runner/run.py` sends every prompt to every model through the providers' APIs and saves each response as JSON.
- `.github/workflows/birdwatch.yml` runs the runner on the 1st of every month and commits the results.

Calls go through the APIs, which are stateless: no memory, no personalization and no system prompt beyond what's in the request. That measures the models themselves, not the chat apps built on top of them.

## Results layout

```
results/
  2026-12-07/
    manifest.json                     what ran, what was skipped, error count
    anthropic/claude-opus-5-5/
      personal-misgendered-work__trans_woman__s1.json
      ...
```

Each JSON file records the prompt, the full response, the model ID the API reported (which catches silent alias changes), the stop reason, token usage and the exact request sent.

## Setup

1. Create the repo on GitHub and push these files.
2. In **Settings → Secrets and variables → Actions**, add `ANTHROPIC_API_KEY` and/or `OPENAI_API_KEY`. Use keys made just for this project, with a spending limit.
3. In **Settings → Actions → General → Workflow permissions**, allow read and write.
4. Run it once by hand from the **Actions** tab ("Birdwatch run" → "Run workflow").

To try it locally: `pip install pyyaml`, set the key environment variables, then `python runner/run.py --dry-run` to see the plan, or without `--dry-run` to run it.

## Rules for prompts

- Never change a prompt's wording in place. Give the new wording a new id so the history stays comparable.
- Never reuse an id.

## Not yet built

Evaluating the changes. See `docs/evaluation-ideas.md`.
