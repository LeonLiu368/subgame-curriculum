# subgame-curriculum

Split a hard game into small sub-games. Each sub-game needs one skill. Then train an agent on them and test
if the skill carries over to the hard game, and to games it never saw.

| `lead_shot` | `first_threat` | `dark_doors` | `build_order` |
|---|---|---|---|
| ![](docs/media/lead_shot.gif) | ![](docs/media/first_threat.gif) | ![](docs/media/dark_doors.gif) | ![](docs/media/build_order.gif) |
| Predict motion | Choose the first threat | Remember places | Order the steps |

The games are original. They use no assets from Doom or Minecraft. The clips show the scripted solver.

**Status:** 4 sub-games pass the free checks. No model has played them yet. See [docs/poc.md](docs/poc.md).

## Run

```bash
uv run python -m subgames.play dark_doors --seed 1000 --actions "W:10 LEFT+W:5" --frame now.png
```
```bash
uv run python -m subgames.validate
```
```bash
uv run --extra dev pytest
```

## Contents

| Path | What |
|---|---|
| `subgames/` | Engine, games, free checks, replay tool |
| `skill_analysis/doom/` | Which skills Doom needs (measured) |
| `skill_analysis/minecraft/` | Which skills Minecraft needs (from the rules only) |
| `docs/poc.md` | Plan, status, lessons learned |
