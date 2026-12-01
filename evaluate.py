"""
Colony benchmark - the project's finish-line test.

Runs ONE brain as a whole colony of clones (no evolution) on a fixed set of
random worlds, twice per world: once normally and once with every ant's
pheromone senses switched off. Food never spawns closer than the full
minimum distance (25 tiles; ants see food from 10), and there are no helper
drops near the nest, so every delivery needs real searching. By default the
ants also get NO built-in sense of where the nest is (--home-sense restores
it): the only way home is the nest scent laid by ants walking out.

  python evaluate.py dataSave/best/7c7f8925_20260921-190419.json
  python evaluate.py handwired                 # reference trail-follower brain
  python evaluate.py random                    # a random brain (floor)
  python evaluate.py <file> --rank 2 --worlds 6 --steps 4000 --ants 200

What the numbers mean:
  deliv/1k   food delivered to the nest per 1,000 steps (whole colony)
  far%       share of deliveries picked up 50+ tiles from the nest
  avg dist   mean pickup distance of delivered food, in tiles
  no food sc. / no nest sc.   ants cannot smell that one scent. A drop
             without food scent means ants recruit each other to food;
             a drop without nest scent means they follow trails home.
  lift       deliveries with pheromones / deliveries without. Above 1 means
             the colony forages better because its ants can smell each
             other's trails - that is the "collaborative hive" measure.

Worlds are seeded, so the same brain on the same code gives the same score.
"""
import argparse
import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

# Input indices (see Ant.InputSources in main.py)
IN_FOOD_DIR, IN_RANDOM, IN_HIVE_DIR, IN_BIAS, IN_TRAIL_DIR = 3, 6, 16, 25, 26
OUT_MOVE, OUT_TURN = 0, 1


def _syn(src_input, dst_output, force):
    return [True, src_input, dst_output, force, True, float(force)]


def handwired_brain(trail=True):
    """A minimal forager written by hand: walk forward, wander a little,
    steer at visible food, steer home when carrying, and (trail=True) steer
    up the goal scent. Not a product of evolution - it exists to check that
    the world's rules make trail-following worth doing at all."""
    b = [_syn(IN_BIAS, OUT_MOVE, 1.0)] * 3
    b += [_syn(IN_RANDOM, OUT_TURN, 0.35)]
    b += [_syn(IN_FOOD_DIR, OUT_TURN, 1.0)] * 3
    b += [_syn(IN_HIVE_DIR, OUT_TURN, 1.0)] * 3
    if trail:
        b += [_syn(IN_TRAIL_DIR, OUT_TURN, 1.0)] * 2
    return [list(s) for s in b]


def load_brain(spec, rank):
    if spec == 'handwired':
        return handwired_brain(True)
    if spec == 'handwired-notrail':
        return handwired_brain(False)
    if spec == 'random':
        return None
    with open(spec, 'r') as f:
        data = json.load(f)
    ants = data.get('BestAnts', data) if isinstance(data, dict) else data
    ants = [a for a in ants if isinstance(a, dict) and a.get('brain')]
    ants.sort(key=lambda a: a.get('fitness', 0), reverse=True)
    syns = ants[max(0, min(rank, len(ants) - 1))]['brain']
    return [[s[0], s[1], s[2], s[3], s[4], max(-4.0, min(4.0, float(s[3])))] for s in syns]


def run_colony(job):
    """One colony, one world. Runs in a worker process."""
    brain, seed, blind, steps, n_ants, size = job[:6]
    home_sense = job[6] if len(job) > 6 else False
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
    sys.path.insert(0, ROOT)
    with contextlib.redirect_stdout(io.StringIO()):
        import main
        main.DEATH_LOG_ENABLED = False
        main.REPORT_INTERVAL = 0
        random.seed(seed)
        colony = main.AntColony([size, size], n_ants, 8)
        colony.curriculumEnabled = False
        colony.pheromoneBlind = blind is True
        colony.blindFoodScent = blind == 'food'
        colony.blindNestScent = blind == 'nest'
        colony.homeSenseEnabled = home_sense
        colony.farDeliveryDist = 50
        # No world resets mid-benchmark: every colony gets the same exam.
        colony.initialDirt = 0
        colony.initialWallCount = 0
        # The world built its first food field under the curriculum's close
        # distance - clear it and refill at full distance.
        for (x, y) in list(colony.foodGrid.active_cells):
            colony.foodGrid.RemoveVal(x, y)
        colony.foodSpatialIndex.clear()
        if brain is None:
            ref = main.Ant(colony)
            ref.create_brain()
            brain = [list(s) for s in ref.brain]
        colony.monoBrain = brain
        colony.ants = []
        for _ in range(n_ants):
            colony.add_ant(brain=[list(s) for s in brain], startP=colony.hivePos)
        for _ in range(steps):
            colony.update()
    d = colony.statDeliveries
    return {
        'seed': seed, 'blind': blind,
        'deliv_per_1k': d * 1000.0 / steps,
        'pickups_per_1k': colony.statPickups * 1000.0 / steps,
        'far_pct': 100.0 * colony.statFarDeliveries / d if d else 0.0,
        'avg_dist': colony.statDeliverDistSum / d if d else 0.0,
        'max_dist': colony.statDeliverDistMax,
    }


def evaluate(brain, worlds=4, steps=4000, ants=200, size=1000, jobs=None, first_seed=1000, home_sense=False):
    """Returns (rows, summary). Importable by a trainer."""
    seeds = [first_seed + i for i in range(worlds)]
    work = [(brain, s, blind, steps, ants, size, home_sense) for s in seeds for blind in (False, True, 'food', 'nest')]
    with mp.Pool(jobs or max(1, min(len(work), (os.cpu_count() or 2) - 1))) as pool:
        rows = pool.map(run_colony, work)
    normal = [r for r in rows if r['blind'] is False]
    blinded = [r for r in rows if r['blind'] is True]
    no_food = [r for r in rows if r['blind'] == 'food']
    no_nest = [r for r in rows if r['blind'] == 'nest']

    def mean(rs, k):
        return sum(r[k] for r in rs) / len(rs)

    n, b = mean(normal, 'deliv_per_1k'), mean(blinded, 'deliv_per_1k')
    summary = {
        'deliv_per_1k': n, 'deliv_per_1k_blind': b,
        'deliv_per_1k_no_food_scent': mean(no_food, 'deliv_per_1k'),
        'deliv_per_1k_no_nest_scent': mean(no_nest, 'deliv_per_1k'),
        'lift': (n / b) if b > 0 else (float('inf') if n > 0 else 1.0),
        'far_pct': mean(normal, 'far_pct'), 'avg_dist': mean(normal, 'avg_dist'),
        'max_dist': max(r['max_dist'] for r in normal),
        'worst_world': min(r['deliv_per_1k'] for r in normal),
    }
    return rows, summary


def main_cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('brain', help="best-ants JSON file, or 'handwired', 'handwired-notrail', 'random'")
    ap.add_argument('--rank', type=int, default=0, help='which brain in the file (0 = top fitness)')
    ap.add_argument('--worlds', type=int, default=4)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--ants', type=int, default=200)
    ap.add_argument('--size', type=int, default=1000, help='world size in pixels (8 px per tile)')
    ap.add_argument('--jobs', type=int, default=None)
    ap.add_argument('--home-sense', action='store_true',
                    help='give ants the built-in direction/distance to the nest (off by default)')
    ap.add_argument('--json', action='store_true', help='print the summary as JSON')
    a = ap.parse_args()

    if a.brain == 'random':
        random.seed(12345)
    brain = load_brain(a.brain, a.rank)
    rows, s = evaluate(brain, a.worlds, a.steps, a.ants, a.size, a.jobs, home_sense=a.home_sense)
    if a.json:
        print(json.dumps({'summary': s, 'rows': rows}))
        return
    print(f'\nBrain: {a.brain}  ({a.ants} clones, {a.steps} steps, {a.worlds} worlds, '
          f'{a.size // 8}x{a.size // 8} tiles, home sense {"on" if a.home_sense else "OFF"})\n')
    print(f'{"world":>6} {"pheromones":>11} {"deliv/1k":>9} {"pick/1k":>8} {"far%":>6} {"avg dist":>9} {"max":>5}')
    label = {False: 'on', True: 'off', 'food': 'no food sc.', 'nest': 'no nest sc.'}
    for r in sorted(rows, key=lambda r: (r['seed'], str(r['blind']))):
        print(f'{r["seed"]:>6} {label[r["blind"]]:>11} {r["deliv_per_1k"]:>9.1f} '
              f'{r["pickups_per_1k"]:>8.1f} {r["far_pct"]:>6.0f} {r["avg_dist"]:>9.1f} {r["max_dist"]:>5.0f}')
    lift = 'inf' if s['lift'] == float('inf') else f'{s["lift"]:.2f}'
    print(f'\nDeliveries per 1k steps: {s["deliv_per_1k"]:.1f} with pheromones, '
          f'{s["deliv_per_1k_blind"]:.1f} without  ->  lift x{lift}')
    print(f'Recruitment check: {s["deliv_per_1k_no_food_scent"]:.1f} when ants cannot smell FOOD scent, '
          f'{s["deliv_per_1k_no_nest_scent"]:.1f} when they cannot smell NEST scent.')
    print(f'Worst world: {s["worst_world"]:.1f}/1k.  Far deliveries (50+ tiles): {s["far_pct"]:.0f}%.  '
          f'Average distance {s["avg_dist"]:.1f} tiles, farthest {s["max_dist"]:.0f}.')


if __name__ == '__main__':
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW('Antz colony benchmark')
        except Exception:
            pass
    main_cli()
