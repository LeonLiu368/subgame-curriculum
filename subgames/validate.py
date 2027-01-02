"""Free checks for every sub-game: no language model is used.

    python -m subgames.validate --out results/validation.json

A sub-game is kept only if, on 30 seeds:
  no-op = 0, random keys <= 1, solver >= 27, solver without the skill <= 3,
  skill-removed variant at least 15 points below the control variant (Fisher p < 0.05).
"""
import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from math import comb

from .engine import KEYS
from .games import GAMES

CHECKS = ("no-op", "random keys", "solver", "solver, no skill", "removed", "control")


def episode(job):
    game, level, check, seed = job
    env = GAMES[game](seed, check if check in ("removed", "control") else "normal", level)
    if check == "no-op":
        env.advance((), 60)
        while not env.done:
            env.advance((), 60)
    elif check == "random keys":
        rng = random.Random(seed)
        while not env.done:
            env.advance(rng.sample(KEYS, rng.choice((1, 1, 2))), rng.randint(1, 15))
    else:
        for keys, n in env.solver(check != "solver, no skill"):
            if env.done:
                break
            env.advance(keys, n)
    return env.success, env.tick


def fisher(a, b, n):
    """One-sided: chance of a <= this many wins if both variants were equally hard."""
    k, tot = a + b, comb(2 * n, a + b)
    return sum(comb(n, i) * comb(n, k - i) for i in range(0, a + 1) if 0 <= k - i <= n) / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--out")
    a = ap.parse_args()
    n = a.seeds
    jobs = [(g, lv, c, a.first_seed + i) for g in GAMES for lv in GAMES[g].knobs for c in CHECKS for i in range(n)]
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(episode, jobs, chunksize=30))
    table, lo = {}, 27 / 30 * n
    print(f"{'sub-game':13s} lv " + " ".join(f"{c:>16s}" for c in CHECKS) + "   p(removed)  keep")
    for g in GAMES:
        for lv in GAMES[g].knobs:
            r = {c: [res[i] for i, j in enumerate(jobs) if j[:3] == (g, lv, c)] for c in CHECKS}
            w = {c: sum(x[0] for x in v) for c, v in r.items()}
            p = fisher(w["removed"], w["control"], n)
            keep = (w["no-op"] == 0 and w["random keys"] <= n / 30 and w["solver"] >= lo
                    and w["solver, no skill"] <= n / 10 and w["control"] - w["removed"] >= .15 * n and p < .05)
            ticks = sum(x[1] for x in r["solver"]) / n
            table[f"{g}/{lv}"] = dict(wins=w, n=n, p_removed=p, keep=keep, solver_ticks=round(ticks))
            print(f"{g:13s} {lv}  " + " ".join(f"{w[c]:>13d}/{n}" for c in CHECKS) + f"   {p:9.1e}  {'yes' if keep else 'NO'}")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(table, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
