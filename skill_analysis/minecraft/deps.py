"""How much dependency ordering do MineDojo's Minecraft tasks need?

Builds the prerequisite graph from public game data (recipes, which tool a block needs),
then measures each MineDojo task's chain. The game itself is NOT run.

    python deps.py --out deps.json      # downloads the 4 data files on first use
"""
import argparse
import collections
import json
import pathlib
import random
import statistics as st
import tempfile
import urllib.request

import yaml

MC = "https://raw.githubusercontent.com/PrismarineJS/minecraft-data/master/data/pc/1.11/"
MD = "https://raw.githubusercontent.com/MineDojo/MineDojo/main/minedojo/tasks/description_files/"
CACHE = pathlib.Path(tempfile.gettempdir()) / "mc_deps_cache"
# Smelting is not in the recipe file, so it is written by hand.
SMELT = {"iron_ingot": "iron_ore", "gold_ingot": "gold_ore", "glass": "sand", "stone": "cobblestone",
         "brick": "clay_ball", "netherbrick": "netherrack", "hardened_clay": "clay",
         "cooked_beef": "beef", "cooked_porkchop": "porkchop", "cooked_chicken": "chicken",
         "cooked_mutton": "mutton", "baked_potato": "potato", "cooked_fish": "fish"}
MOB = {"leather", "string", "feather", "gunpowder", "bone", "wool", "beef", "porkchop", "chicken",
       "mutton", "egg", "spider_eye", "rotten_flesh", "slime_ball", "ender_pearl"}
NATURAL = {"apple", "wheat_seeds", "wheat", "potato", "carrot", "reeds", "cactus", "pumpkin", "melon",
           "sapling", "red_flower", "yellow_flower", "brown_mushroom", "red_mushroom", "fish",
           "milk_bucket", "water_bucket", "beetroot", "flint", "tallgrass", "web", "vine", "snowball"}


def get(base, name):
    CACHE.mkdir(exist_ok=True)
    f = CACHE / name
    if not f.exists():
        urllib.request.urlretrieve(base + name, f)
    return f.read_text()


def build():
    items = json.loads(get(MC, "items.json"))
    blocks = json.loads(get(MC, "blocks.json"))
    name = {x["id"]: x["name"] for x in blocks} | {x["id"]: x["name"] for x in items}
    ways = collections.defaultdict(list)  # item -> [set of direct prerequisites]
    iid = lambda v: v["id"] if isinstance(v, dict) else v[0] if isinstance(v, list) else v
    for rs in json.loads(get(MC, "recipes.json")).values():
        for r in rs:
            out = name.get(r["result"]["id"])
            shape = r.get("inShape")
            flat = [c for row in shape for c in row] if shape else r["ingredients"]
            ids = {iid(c) for c in flat if c is not None and iid(c) is not None}
            if not ids <= set(name):  # unknown ingredient: a silent gap here would fake a free item
                continue
            need = {name[i] for i in ids}
            big = (len(shape) > 2 or max(map(len, shape)) > 2) if shape else len(flat) > 4
            ways[out].append(need | ({"crafting_table"} if big and out != "crafting_table" else set()))
    has_recipe = set(ways)
    found_in_nature = {"clay", "sandstone", "red_sandstone", "snow", "glowstone", "mossy_cobblestone"}
    for b in blocks:
        for d in b.get("drops", []):
            d = d["drop"]
            out = name.get(d["id"] if isinstance(d, dict) else d)
            tools = b.get("harvestTools")
            # A crafted block (iron block, furnace, door) can be dug up, but only after someone made it.
            if out in has_recipe and not b["name"].endswith("_ore") and b["name"] not in found_in_nature:
                continue
            if b.get("diggable") and out:
                for t in (tools or [None]):
                    if t is None or int(t) in name:
                        ways[out].append({name[int(t)]} if t else set())
    for out, src in SMELT.items():
        ways[out].append({src, "furnace", "coal"})
    for x in MOB | NATURAL:
        ways[x] = [{"bucket"}] if x in {"milk_bucket", "water_bucket"} else ways[x] + [set()]
    return {x: w for x, w in ways.items() if x}


def closures(ways):
    """Smallest set of items you must obtain first (incl. the item), from bare hands."""
    need, changed = {}, True
    while changed:
        changed = False
        for x, ws in ways.items():
            for w in ws:
                if all(p in need for p in w) and not any(x in need[p] for p in w):
                    s = frozenset({x}).union(*(need[p] for p in w))
                    if x not in need or len(s) < len(need[x]):
                        need[x], changed = s, True
    return need


def depth(x, need, ways, memo):
    if x not in memo:
        memo[x] = 0
        best = [w for w in ways[x] if all(p in need for p in w) and frozenset({x}).union(*(need[p] for p in w)) == need[x]]
        memo[x] = 1 + max((depth(p, need, ways, memo) for p in best[0]), default=0) if best else 1
    return memo[x]


def unordered_tries(x, need, ways, rng):
    """Attempts used by an agent that knows WHAT it needs but not in WHICH order."""
    todo, have, n = set(need[x]), set(), 0
    while todo:
        t = rng.choice(sorted(todo))
        n += 1
        if any(w <= have for w in ways[t]):
            have.add(t)
            todo.discard(t)
    return n


def target(task, names):
    """Item a MineDojo task asks for. Only tasks that start with no helpful items."""
    if "_with_" in task:
        return None
    if task.startswith("harvest_"):
        rest = task[8:].split("_", 1)[1] if task[8].isdigit() else task[8:]
    elif task.startswith("techtree_from_barehand_to_"):
        rest = task.split("_to_", 1)[1]
        rest = {"wood": "wooden", "gold": "golden"}.get(rest.split("_")[0], rest.split("_")[0]) + "_" + "_".join(rest.split("_")[1:])
    else:
        return None
    rest = {"milk": "milk_bucket"}.get(rest.split("_")[0], rest)
    hits = [n for n in names if rest == n or rest.startswith(n + "_")]
    return max(hits, key=len) if hits else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    ways = build()
    need = closures(ways)
    tasks = yaml.safe_load(get(MD, "programmatic_tasks.yaml"))
    rng, memo, rows, missed = random.Random(0), {}, {}, []
    for t, v in tasks.items():
        if v["category"] not in ("harvest", "techtree") or "_with_" in t \
                or (v["category"] == "techtree" and not t.startswith("techtree_from_barehand")):
            continue
        x = target(t, need)
        if x:
            rows[t] = (v["category"], x, len(need[x]), depth(x, need, ways, memo))
        else:
            missed.append(t)
    items = sorted({r[1] for r in rows.values()})
    tries = {x: st.mean(unordered_tries(x, need, ways, rng) for _ in range(300)) for x in items}
    print(f"tasks in scope {len(rows) + len(missed)}, matched {len(rows)}, distinct items {len(items)}")
    print("not matched, e.g.", missed[:8])
    for cat in ("harvest", "techtree"):
        r = [v for v in rows.values() if v[0] == cat]
        print(f"{cat}: n={len(r)} median items first={st.median(v[2] for v in r)} max={max(v[2] for v in r)}"
              f" share needing 3+ ordered levels={sum(v[3] >= 3 for v in r) / len(r):.0%}")
    for x in ("wooden_pickaxe", "stone_pickaxe", "furnace", "iron_ingot", "iron_pickaxe", "diamond", "diamond_pickaxe", "bed", "cake"):
        if x in need:
            tr = st.mean(unordered_tries(x, need, ways, rng) for _ in range(500))
            print(f"  {x:16s} items {len(need[x]):2d} depth {depth(x, need, ways, memo)} tries without order {tr:5.1f}  {sorted(need[x])}")
    if a.out:
        json.dump({"tasks": rows, "tries_without_order": tries, "unmatched": missed}, open(a.out, "w"), indent=1)
