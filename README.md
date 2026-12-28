# subgame-curriculum

Research on splitting a hard game into small, checked sub-games, then training an LLM agent on them as a curriculum.

## Idea

```
Hard game (NetHack)
  → 1. LLM proposes sub-tasks (mechanics + strategies)
  → 2. Validate each: no-op = 0%, oracle passes, hint raises pass, skill ban lowers pass
  → 3. Difficulty knobs
  → 4. Adaptive curriculum (zone of proximal development)
  → 5. Train (Qwen3.5-9B, SFT then RL)
  → Test: full hard game + a new game never decomposed (learning to explore)
```

## Contents

| Path | What |
|---|---|
| `docs/literature-review/report.md` | Literature review: prior work, novelty ranking, controls, design changes |
| `docs/literature-review/notes/` | Research notes behind the review (6 areas) |

## Related

- [nethack-tasks](https://github.com/LeonLiu368/nethack-tasks): the MiniHack/NetHack task harness and hint/ban eval runs.
