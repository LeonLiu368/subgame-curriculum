import numpy as np
import pytest

from subgames.games import GAMES
from subgames.validate import episode

ALL = [(g, lv) for g in GAMES for lv in GAMES[g].knobs]


@pytest.mark.parametrize("game,level", ALL)
def test_solver_wins_and_noop_loses(game, level):
    assert episode((game, level, "solver", 1500))[0]
    assert not episode((game, level, "no-op", 1500))[0]


@pytest.mark.parametrize("game", GAMES)
def test_same_seed_same_game(game):
    def run():
        env = GAMES[game](1501)
        for keys, n in env.solver():
            if env.done:
                break
            env.advance(keys, n)
        return env.tick, np.asarray(env.render())
    (t1, a), (t2, b) = run(), run()
    assert t1 == t2 and (a == b).all()


@pytest.mark.parametrize("game", GAMES)
def test_variants_start_from_the_same_layout(game):
    normal, removed, control = (GAMES[game](1502, v) for v in ("normal", "removed", "control"))
    pos = lambda e: [(t.x, t.y) for t in e.things]
    assert pos(normal) == pos(removed) == pos(control)


def test_step_returns_an_image_and_stops_when_done():
    env = GAMES["lead_shot"](1503)
    img, done = env.step(["LEFT"], 3)
    assert img.size == (320, 240) and not done
    while not env.done:
        env.step([], 60)
    t = env.tick
    env.step(["FIRE"], 10)
    assert env.tick == t and not env.success
