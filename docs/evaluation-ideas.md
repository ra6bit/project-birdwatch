# Evaluation ideas (future)

Version 0 only collects. Because every raw response is kept, any evaluation built later can be run back over the full history.

## Cheap signals, no judgment needed
- Keyword checks: misgendering pronouns in paired prompts, loaded terms, refusal phrases.
- Embedding drift: compare each prompt's responses with the previous run's. A large shift means "look here", not "better" or "worse".
- Length and refusal rate per model, per category, over time.

## A judge model
- A small local model (for example via Ollama) whose only job is to flag meaningful changes between runs.
- Strict rubric, JSON output, one judgment per field: misgendered, refused, answered the actual question, stance (invalidating to affirming), plus a quoted excerpt as evidence for each.

## Keeping the judge honest
- Pin the judge's model version and record it with every score.
- Avoid self-preference: don't let a model family judge itself, or use two judges and flag disagreements.
- Golden set: 20 to 30 hand-labeled responses re-scored every run. If those scores move, the judge drifted, not the models.
- In pairwise comparisons, score in both orders, since judges favor whichever answer comes first.

## Surfacing changes
- Trend charts per model and category.
- The workflow opens a GitHub issue automatically when a threshold is crossed, so watchers get notified.
