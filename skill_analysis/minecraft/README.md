# Minecraft skill analysis

**Question:** how much does Minecraft need step ordering?
**Method:** build the "what needs what" graph from recipe data (minecraft-data 1.11) and MineDojo task specs.
**The game was not run.** This measures the rules, not play. Output: `deps.json`.

| MineDojo tasks | Count | Median items needed first | Max | Need 3+ ordered levels |
|---|---|---|---|---|
| Harvest | 526 | 6 | 18 | 64% |
| Tech tree | 54 | 13 | 15 | 100% |

Cost of knowing *what* you need but not the *order* (simulated):

| Goal | Tries, right order | Tries, no order (mean) |
|---|---|---|
| Wooden pickaxe | 5 | 13 |
| Stone pickaxe | 7 | 26 |
| Iron pickaxe | 12 | 64 |
| Diamond pickaxe | 14 | 87 |

## Skill cards

| Skill | Evidence | Sub-game |
|---|---|---|
| Order steps by what depends on what | Strong, from the rules only | `build_order` |
| Find the way back | Guess, not tested | `dark_doors` |
| Explore for a resource | Guess, not tested | None yet |
| Plan for night and danger | Guess, not tested | None yet |

## Limits

- 48 of 628 tasks did not match an item and are left out (Nether and End items, dirt, grass and others).
- The smelting, mob and natural-block lists are written by hand.
- "No order" is a simple model: it tries needed items at random. A real agent is smarter than that.
