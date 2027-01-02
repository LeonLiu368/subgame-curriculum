"""Record solver clips: python -m subgames.record --out docs/media [--no-skill]"""
import argparse
import os

from .games import GAMES


def clip(game, seed=1000, level=1, skill=True, every=3):
    env = GAMES[game](seed, "normal", level)
    frames, last = [env.render()], 0
    for keys, n in env.solver(skill):
        if env.done:
            break
        for _ in range(n):
            env.advance(keys, 1)
            if env.tick - last >= every:
                frames.append(env.render())
                last = env.tick
    return frames + [env.render()] * 8, env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/media")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--no-skill", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for g in GAMES:
        fr, env = clip(g, a.seed, skill=not a.no_skill)
        fr = [f.quantize(48) for f in fr]
        path = f"{a.out}/{g}{'_no_skill' if a.no_skill else ''}.gif"
        fr[0].save(path, save_all=True, append_images=fr[1:], duration=70, loop=0, optimize=True)
        print(path, os.path.getsize(path) // 1024, "KB", len(fr), "frames", "win" if env.success else f"loss: {env.reason}")


if __name__ == "__main__":
    main()
