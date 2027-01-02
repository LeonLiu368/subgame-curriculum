# Proof of concept: plan, status, lessons

```
 skill analysis  ->  sub-games  ->  free checks  ->  model check  ->  training  ->  transfer test
     DONE             DONE (4)        DONE           NEXT (paid)       later           later
```

## Status

| Sub-game | Skill | From | Levels | Free checks |
|---|---|---|---|---|
| `lead_shot` | Predict where a moving thing will be | Doom | 3 | Pass |
| `first_threat` | Choose which threat to handle first | Doom | 3 | Pass |
| `dark_doors` | Remember where things are | Doom, Minecraft | 3 | Pass |
| `build_order` | Order steps by what depends on what | Minecraft | 3 | Pass |

Fresh seeds 1100-1129, all levels. These seeds were not used while building the games.

| Player | Wins out of 30 (range over 12 levels) |
|---|---|
| Does nothing | 0 |
| Random keys | 0 |
| Solver with the skill | 28 to 30 |
| Solver without the skill | 0 to 3 |
| Solver, skill cue removed | 0 to 4 |
| Solver, harmless change | 28 to 30 |

## What the free checks do not show

- **No model has played yet.** We do not know if a model can win from images.
- **The control check is weak with a scripted solver.** The solver ignores colour, so a colour change cannot
  hurt it. The check only becomes a real test with a model.
- **Transfer is not tested.** Nothing here shows that these games help in Doom or Minecraft.

## Lessons learned

| # | What happened | Rule |
|---|---|---|
| 1 | In `first_threat`, "shoot the nearest" won 18/30. The game did not need its skill. | Write the lazy strategies down. Reject every layout where one wins. |
| 2 | In Doom, nearest-first was as good as comparing arrival times. | Test the exact skill, not its neighbour. |
| 3 | The deathmatch bot scored 0 on 16 of 60 seeds. In most that we traced, it got stuck and never fired. All its results are void. | Check that the full agent is good before you switch skills off. |
| 4 | Deathmatch gave 12.8 kills on 12 seeds and 7.6 on 60. | Do not trust a small run. Report intervals. |
| 5 | Touching a door or shape chose it. A steering slip counted as a wrong choice. | Keep choosing (FIRE) apart from moving. |
| 6 | The rules did not say how far one tick moves or turns. | Tell the player the units and the limits. |
| 7 | Missing recipe data made hard items look free. | Check known chains by hand (iron, diamond). |

Lessons 5 and 6 came from playing the games by hand from the images.

## Next steps

1. Small model check: does a vision model win some, but not all, of the time? (needs approval: costs money)
2. Decide on `first_threat`: keep the speed comparison, or make it match Doom (nearest-first).
3. Add a "hold fire until it counts" sub-game. Doom showed a strong need for it.
4. Fix the deathmatch bot and run it again.
5. Run Minecraft itself to test the skills that are still guesses.
