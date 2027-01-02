"""Play by replay: give the full list of actions so far, get the screen after the last one.

    python -m subgames.play dark_doors --seed 1000 --actions "W:10 LEFT+W:5" --frame now.png

The world is deterministic, so a person or a model can play one call at a time.
"""
import argparse

from .engine import KEYS, MAX_HOLD
from .games import GAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("game", choices=GAMES)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--variant", default="normal", choices=("normal", "removed", "control"))
    ap.add_argument("--actions", default="", help='space-separated KEY[+KEY]:TICKS; WAIT:5 waits')
    ap.add_argument("--frame", default="frame.png")
    a = ap.parse_args()
    env = GAMES[a.game](a.seed, a.variant, a.level)
    if not a.actions:
        print(env.instructions)
    for act in a.actions.split():
        keys, _, n = act.partition(":")
        keys, n = keys.upper().split("+"), int(n or 1)
        if not set(keys) <= {*KEYS, "WAIT"} or not 1 <= n <= MAX_HOLD:
            ap.error(f"bad action {act!r}: keys are {', '.join(KEYS)} or WAIT, ticks 1 to {MAX_HOLD}")
        env.advance(keys, n)
    env.render().save(a.frame)
    print(f"tick {env.tick}/{env.max_ticks}", f"DONE success={env.success} ({env.reason})" if env.done else "playing")


if __name__ == "__main__":
    main()
