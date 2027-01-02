# Doom skill analysis

**Question:** which skills does Doom really need?
**Method:** a scripted agent plays a real ViZDoom scenario. We switch off one skill and measure the drop.
60 paired seeds (1000-1059), 95% bootstrap interval. No language model. Raw scores: `results.json`.

| Scenario | Skill switched off | All skills | Skill off | Drop [95% CI] | Verdict |
|---|---|---|---|---|---|
| predict_position (hit rate) | Predict motion | 0.65 | 0.07 | 0.58 [0.42, 0.73] | **Needed** |
| defend_the_center (kills, max 26) | Choose a target (random instead) | 25.1 | 9.3 | 15.8 [14.2, 17.3] | **Needed** |
| defend_the_center | Compare arrival times (nearest instead) | 25.1 | 25.1 | 0.0 [-0.6, 0.7] | **Not needed here** |
| defend_the_center | Hold fire until aimed | 25.1 | 11.3 | 13.8 [13.3, 14.2] | **Needed** |
| my_way_home (goal found) | Remember the map | 1.00 | 0.68 | 0.32 [0.20, 0.43] | **Needed** |
| deathmatch (kills) | Four skills, one at a time | 7.6 | 6.1 to 8.1 | all intervals include 0 | **Void: see below** |

## Skill cards

| Skill | Doom evidence | Sub-game |
|---|---|---|
| Predict where a moving thing will be | Strong | `lead_shot` |
| Choose which threat to handle first | Strong against random, none against nearest-first | `first_threat` (asks for more than Doom showed) |
| Remember where things are | Medium | `dark_doors` |
| Hold fire until it counts | Strong | None yet |

## Limits

- **Deathmatch is void.** The bot scored 0 on 16 of 60 seeds. We traced 6 of them: in 5, it
  stayed in a small area for the whole game and never fired. Its search for guns is the likely cause: with that
  search off, only 1 seed scored 0.
- A random target also makes the agent turn more. Part of the 15.8 drop can be lost turning time.
- The agent reads positions from the game, not pixels. This shows what the *game* needs, not what a model lacks.
- These are small ViZDoom scenarios, not full Doom levels.

```bash
python skill_analysis/doom/probe.py --episodes 60 --out results.json
```
