"""
Colony trainer - breeds brains by how well a whole COLONY of clones forages.

The live sim (main.py) selects individual ants, and one ant's food count is
mostly luck. Here every candidate brain is run as a colony of identical
clones on several random worlds (evaluate.run_colony), and the colony's
deliveries are the brain's fitness. Brains that make good colonies breed.

  python train.py                       # new run, random brains + old champions
  python train.py --resume <run_id>     # continue a run
  python train.py --gens 200 --pop 48 --worlds 3

Each generation:
  1. every brain (survivors included) runs on the same fresh set of worlds,
  2. scores are normalised per world, so one easy world cannot dominate,
  3. the brains live on separate islands (so several different strategies
     can develop side by side); on each island the top brains survive
     unchanged and the rest are replaced by their
     children: mostly small weight changes, sometimes a synapse added,
     removed, rewired, or a cross of two parents.
Every few generations the current best brain takes the fixed benchmark
(the same worlds evaluate.py uses, with and without pheromones).

Output, all small, in dataSave/colony/:
  <run_id>.state.json      population + settings (for --resume)
  <run_id>.log.csv         one line per generation
  <run_id>.champion.json   best brains so far, in the best-ants format:
                             python evaluate.py dataSave/colony/<run_id>.champion.json
                             python main.py --single-brain dataSave/colony/<run_id>.champion.json
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import random
import time
import uuid

import antz_paths
import evaluate

OUT_DIR = os.path.join(antz_paths.DATA, 'colony')
N_INPUTS, N_NEURONS, N_OUTPUTS = 28, 6, 2
PICKUP_CREDIT = 0.1      # a pickup counts as a tenth of a delivery: gives
                         # evolution a slope to climb before the first delivery
SIZE_PENALTY = 0.002     # fitness lost per synapse, so brains stay small


# ---------------------------------------------------------------- brains ---
def _fix(s):
    w = max(-4.0, min(4.0, float(s[3])))
    return [bool(s[0]), int(s[1]), int(s[2]), w, bool(s[4]), w]


def random_synapse(rng):
    src_in = rng.random() < 0.7
    dst_out = rng.random() < 0.6
    return _fix([src_in, rng.randrange(N_INPUTS if src_in else N_NEURONS),
                 rng.randrange(N_OUTPUTS if dst_out else N_NEURONS),
                 rng.uniform(-1.5, 1.5), dst_out])


def random_brain(rng, lo=6, hi=20):
    return [random_synapse(rng) for _ in range(rng.randint(lo, hi))]


def mutate(brain, rng, max_size):
    """Returns (child, what_changed). Mostly small weight changes."""
    b = [list(s) for s in brain]
    r = rng.random()
    if r < 0.55 or not b:
        kind = 'weight'
        for _ in range(rng.choice((1, 1, 2, 3))):
            if b:
                s = b[rng.randrange(len(b))]
                s[3] = max(-4.0, min(4.0, s[3] + rng.gauss(0, 0.35)))
    elif r < 0.72:
        kind = 'add'
        if len(b) < max_size:
            b.insert(rng.randint(0, len(b)), random_synapse(rng))
    elif r < 0.84:
        kind = 'remove'
        if len(b) > 2:
            del b[rng.randrange(len(b))]
    elif r < 0.94:
        kind = 'rewire'
        s = b[rng.randrange(len(b))]
        if rng.random() < 0.5:
            s[0] = rng.random() < 0.7
            s[1] = rng.randrange(N_INPUTS if s[0] else N_NEURONS)
        else:
            s[4] = rng.random() < 0.6
            s[2] = rng.randrange(N_OUTPUTS if s[4] else N_NEURONS)
    else:
        kind = 'copy'
        if len(b) < max_size:
            b.append(list(b[rng.randrange(len(b))]))
    return [_fix(s) for s in b], kind


def crossover(a, b, rng, max_size):
    """Each synapse of either parent is kept with probability 1/2."""
    child = [list(s) for s in a if rng.random() < 0.5] + [list(s) for s in b if rng.random() < 0.5]
    if len(child) < 2:
        child = [list(s) for s in a]
    rng.shuffle(child) if len(child) > max_size else None
    return [_fix(s) for s in child[:max_size]]


def trim_brain(brain, max_size, rng):
    """Old champions have ~125 synapses. Keep the strongest max_size."""
    b = [_fix(s) for s in brain]
    for s in b:                      # old files may index past today's ranges
        s[1] %= N_INPUTS if s[0] else N_NEURONS
        s[2] %= N_OUTPUTS if s[4] else N_NEURONS
    if len(b) > max_size:
        keep = sorted(range(len(b)), key=lambda i: -abs(b[i][3]))[:max_size]
        b = [b[i] for i in sorted(keep)]
    return b


def seed_brains(n, max_size, rng):
    """Up to n brains taken from the top of the files in dataSave/best."""
    found = []
    try:
        files = sorted(f for f in os.listdir(antz_paths.BEST)
                       if f.endswith('.json') and not f.endswith('_history.json'))
    except OSError:
        files = []
    rng.shuffle(files)
    for f in files:
        if len(found) >= n:
            break
        try:
            with open(os.path.join(antz_paths.BEST, f)) as fh:
                ants = json.load(fh).get('BestAnts', [])
            ants = [a for a in ants if a.get('brain')]
            ants.sort(key=lambda a: a.get('fitness', 0), reverse=True)
            if ants:
                found.append(trim_brain(ants[0]['brain'], max_size, rng))
        except Exception:
            continue
    return found


# ------------------------------------------------------------- evaluation ---
def score_population(pool, pop, seeds, cfg):
    """Runs every brain on every seed. Returns per-brain dict of results."""
    work, index = [], []
    for i, brain in enumerate(pop):
        for s in seeds:
            work.append((brain, s, False, cfg['steps'], cfg['ants'], cfg['size'], cfg.get('home_sense', True)))
            index.append(i)
    rows = pool.map(evaluate.run_colony, work, chunksize=1)
    per = [[] for _ in pop]
    for i, r in zip(index, rows):
        per[i].append(r)

    def raw(r):
        return r['deliv_per_1k'] + PICKUP_CREDIT * r['pickups_per_1k']

    best_in_world = [max(raw(per[i][w]) for i in range(len(pop))) for w in range(len(seeds))]
    out = []
    for i, brain in enumerate(pop):
        norm = sum(raw(per[i][w]) / best_in_world[w] if best_in_world[w] > 0 else 0.0
                   for w in range(len(seeds))) / len(seeds)
        out.append({
            'fitness': norm * max(0.0, 1.0 - SIZE_PENALTY * len(brain)),
            'deliv': sum(r['deliv_per_1k'] for r in per[i]) / len(seeds),
            'pick': sum(r['pickups_per_1k'] for r in per[i]) / len(seeds),
            'worst': min(r['deliv_per_1k'] for r in per[i]),
            'dist': sum(r['avg_dist'] for r in per[i]) / len(seeds),
        })
    return out


def benchmark(pool, brain, cfg):
    """The fixed finish-line test: same worlds every time, pheromones on/off."""
    seeds = [1000 + i for i in range(cfg['bench_worlds'])]
    work = [(brain, s, blind, cfg['bench_steps'], cfg['bench_ants'], cfg['size'], cfg.get('home_sense', True))
            for s in seeds for blind in (False, True)]
    rows = pool.map(evaluate.run_colony, work, chunksize=1)
    on = [r['deliv_per_1k'] for r in rows if not r['blind']]
    off = [r['deliv_per_1k'] for r in rows if r['blind']]
    n, b = sum(on) / len(on), sum(off) / len(off)
    return {'deliv': n, 'blind': b, 'lift': (n / b) if b > 0 else None,
            'dist': sum(r['avg_dist'] for r in rows if not r['blind']) / len(on)}


# -------------------------------------------------------------------- io ---
def _write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def save_all(run_id, cfg, gen, pop, hall, rng, stag=None):
    _write_json(os.path.join(OUT_DIR, f'{run_id}.state.json'),
                {'run_id': run_id, 'cfg': cfg, 'gen': gen, 'pop': pop, 'hall': hall, 'stag': stag,
                 'rng': [rng.getstate()[0], list(rng.getstate()[1]), rng.getstate()[2]]})
    # Best-ants format so evaluate.py and main.py --single-brain can read it.
    # "fitness" is benchmark deliveries per 1k steps (NOT the live sim's scale).
    _write_json(os.path.join(OUT_DIR, f'{run_id}.champion.json'),
                {'runID': run_id, 'trainer': 'colony',
                 'BestAnts': [{'brain': h['brain'], 'fitness': round(h['deliv'], 2), 'food': 0,
                               'benchLift': h['lift'], 'benchBlind': round(h['blind'], 2), 'gen': h['gen']}
                              for h in sorted(hall, key=lambda h: -h['deliv'])]})


def main_cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--resume', metavar='RUN_ID', help='continue a previous run')
    ap.add_argument('--gens', type=int, default=150, help='generations to run in this session')
    ap.add_argument('--pop', type=int, default=56, help='brains in total, split evenly over the islands')
    ap.add_argument('--islands', type=int, default=4,
                    help='separate populations that only swap their best brain now and then')
    ap.add_argument('--elite', type=int, default=3, help='brains per island that survive unchanged')
    ap.add_argument('--worlds', type=int, default=4, help='worlds per brain per generation')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--ants', type=int, default=150)
    ap.add_argument('--size', type=int, default=1000, help='world size in pixels (8 px per tile)')
    ap.add_argument('--max-synapses', type=int, default=40)
    ap.add_argument('--seeds-from-best', type=int, default=6,
                    help='old champions (trimmed) mixed into a new run; 0 = start from random only')
    ap.add_argument('--home-sense', action='store_true',
                    help='give ants the built-in direction/distance to the nest (off by default)')
    ap.add_argument('--stagnate-after', type=int, default=20,
                    help='generations without a better benchmark score before the islands are shaken up (0 = never)')
    ap.add_argument('--bench-every', type=int, default=5)
    ap.add_argument('--jobs', type=int, default=None)
    a = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random()
    if a.resume:
        with open(os.path.join(OUT_DIR, f'{a.resume}.state.json')) as f:
            st = json.load(f)
        run_id, cfg, gen0, pop, hall = st['run_id'], st['cfg'], st['gen'], st['pop'], st['hall']
        rng.setstate((st['rng'][0], tuple(st['rng'][1]), st['rng'][2]))
        stag = st.get('stag') or {'best': max([h['deliv'] for h in hall] or [0.0]), 'since': 0, 'shake': 0}
        print(f'Resuming {run_id} at generation {gen0}')
    else:
        run_id = 'c' + uuid.uuid4().hex[:7]
        a.pop -= a.pop % a.islands
        cfg = {'stagnate_after': a.stagnate_after, 'shake_gens': 3, 'islands': a.islands, 'seed_step': max(1, a.worlds // 2), 'migrate_every': 10,
               'pop': a.pop, 'elite': a.elite, 'worlds': a.worlds, 'steps': a.steps, 'ants': a.ants,
               'size': a.size, 'max_synapses': a.max_synapses, 'home_sense': a.home_sense,
               'bench_worlds': 4, 'bench_steps': 3000, 'bench_ants': 200}
        gen0, hall = 0, []
        stag = {'best': 0.0, 'since': 0, 'shake': 0}
        pop = seed_brains(a.seeds_from_best, cfg['max_synapses'], rng)
        n_seeded = len(pop)
        while len(pop) < cfg['pop']:
            pop.append(random_brain(rng, 6, min(20, cfg['max_synapses'])))
        print(f'New run {run_id}: {cfg["pop"]} brains ({n_seeded} from old champions, rest random)')

    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(f'Antz colony trainer {run_id}')
        except Exception:
            pass

    jobs = a.jobs or max(1, (os.cpu_count() or 2) - 2)
    log_path = os.path.join(OUT_DIR, f'{run_id}.log.csv')
    if not os.path.exists(log_path):
        with open(log_path, 'w') as f:
            f.write('gen,seconds,best_deliv,best_pick,best_worst,best_dist,best_size,median_deliv,'
                    'bench_deliv,bench_blind,bench_lift,bench_dist,kinds\n')
    print('Home sense: ' + ('on' if cfg.get('home_sense', True) else 'OFF (nest scent is the only way home)'))
    n_isl = cfg.get('islands', 1)
    isl_size = cfg['pop'] // n_isl
    print(f'{n_isl} islands of {isl_size} brains.')
    print(f'{jobs} worker processes. {cfg["ants"]} ants x {cfg["steps"]} steps x {cfg["worlds"]} worlds per brain.')
    print(f'Files: {os.path.join(OUT_DIR, run_id)}.*\n')

    kinds = ['seed'] * len(pop)
    with mp.Pool(jobs) as pool:
        for gen in range(gen0, gen0 + a.gens):
            t0 = time.time()
            # Fresh worlds every generation, the same ones for every brain.
            # With seed_step < worlds, part of last generation's worlds come back,
            # so a brain that only got lucky once is caught the next time.
            seeds = [50000 + gen * cfg.get('seed_step', 10) + w for w in range(cfg['worlds'])]
            res = score_population(pool, pop, seeds, cfg)
            order = sorted(range(len(pop)), key=lambda i: -res[i]['fitness'])
            best = order[0]
            median = sorted(r['deliv'] for r in res)[len(res) // 2]
            # Which kind of change produced this generation's survivors?
            won = {}
            isl_order = []   # per island: its brains' indices, best first
            for k in range(n_isl):
                idx = sorted(range(k * isl_size, (k + 1) * isl_size), key=lambda i: -res[i]['fitness'])
                isl_order.append(idx)
                for i in idx[:cfg['elite']]:
                    won[kinds[i]] = won.get(kinds[i], 0) + 1

            bench = None
            if (gen + 1) % a.bench_every == 0 or gen == gen0 + a.gens - 1:
                bench = benchmark(pool, pop[best], cfg)
                hall.append({'gen': gen, 'brain': pop[best], **bench})
                hall.sort(key=lambda h: -h['deliv'])
                del hall[10:]
                if bench['deliv'] > stag['best'] * 1.03:
                    stag['best'], stag['since'] = bench['deliv'], -1
            # Stagnation helper: when the benchmark has not improved for a
            # while, every island except the leader's breeds with heavy
            # mutation and extra random brains for a few generations.
            stag['since'] += 1
            limit = cfg.get('stagnate_after', 20)
            if limit and stag['since'] >= limit and stag['shake'] == 0 and n_isl > 1:
                stag['shake'], stag['since'] = cfg.get('shake_gens', 3), 0
                print(f'          STAGNATION: no benchmark gain in {limit} generations - shaking up '
                      f'{n_isl - 1} islands (leader island {best // isl_size} left alone)', flush=True)

            secs = time.time() - t0
            rb = res[best]
            line = (f'gen {gen:>4}  best {rb["deliv"]:>7.1f}/1k (worst world {rb["worst"]:>6.1f}, '
                    f'pickups {rb["pick"]:>7.1f}, {len(pop[best]):>2} syn)  median {median:>6.1f}  {secs:>4.0f}s')
            if bench:
                lift = 'n/a' if bench['lift'] is None else f'x{bench["lift"]:.2f}'
                line += f'\n          BENCHMARK {bench["deliv"]:.1f}/1k, {bench["blind"]:.1f} blind, lift {lift}, avg dist {bench["dist"]:.0f}'
            print(line, flush=True)
            with open(log_path, 'a') as f:
                bl = '' if not bench or bench['lift'] is None else f'{bench["lift"]:.3f}'
                f.write(f'{gen},{secs:.0f},{rb["deliv"]:.2f},{rb["pick"]:.2f},{rb["worst"]:.2f},{rb["dist"]:.1f},'
                        f'{len(pop[best])},{median:.2f},'
                        + (f'{bench["deliv"]:.2f},{bench["blind"]:.2f},{bl},{bench["dist"]:.1f}' if bench else ',,,')
                        + ',' + ' '.join(f'{k}:{v}' for k, v in sorted(won.items())) + '\n')

            # Next generation, island by island: elites unchanged, the rest are
            # children of that island's top third.
            new_pop, new_kinds = [], []
            for k in range(n_isl):
                idx = isl_order[k]
                elites = [pop[i] for i in idx[:cfg['elite']]]
                parents = [pop[i] for i in idx[:max(cfg['elite'], isl_size // 3)]]
                isl_pop, isl_kinds = list(elites), ['elite'] * len(elites)
                heavy = stag['shake'] > 0 and k != best // isl_size
                while len(isl_pop) < isl_size:
                    r = rng.random()
                    if r < (0.20 if heavy else 0.04):
                        child, kind = random_brain(rng, 6, min(20, cfg['max_synapses'])), 'random'
                    elif r < 0.24:
                        child, kind = crossover(rng.choice(parents), rng.choice(parents), rng, cfg['max_synapses']), 'cross'
                    else:
                        # Rank-biased parent choice: the better half is picked twice as often.
                        p = parents[min(rng.randrange(len(parents)), rng.randrange(len(parents)))]
                        child, kind = mutate(p, rng, cfg['max_synapses'])
                        if rng.random() < 0.3:
                            child, k2 = mutate(child, rng, cfg['max_synapses'])
                            kind = kind + '+' + k2
                        if heavy:
                            for _ in range(rng.randint(2, 5)):
                                child, _k = mutate(child, rng, cfg['max_synapses'])
                            kind = 'heavy'
                    isl_pop.append(child)
                    isl_kinds.append(kind)
                new_pop += isl_pop
                new_kinds += isl_kinds
            if stag['shake'] > 0:
                stag['shake'] -= 1
            # Migration: now and then each island's best brain is copied into
            # the next island, replacing its last child.
            if n_isl > 1 and (gen + 1) % cfg.get('migrate_every', 10) == 0:
                for k in range(n_isl):
                    dst = ((k + 1) % n_isl) * isl_size + isl_size - 1
                    new_pop[dst] = [list(x) for x in pop[isl_order[k][0]]]
                    new_kinds[dst] = 'migrant'
            pop, kinds = new_pop, new_kinds
            save_all(run_id, cfg, gen + 1, pop, hall, rng, stag)

    print(f'\nDone. Champion file: {os.path.join(OUT_DIR, run_id)}.champion.json')


if __name__ == '__main__':
    try:
        main_cli()
    except KeyboardInterrupt:
        print('Stopped. Continue with: python train.py --resume <run_id>')
    except Exception:
        import traceback
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, 'trainer_crash.txt'), 'a') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S') + chr(10) + traceback.format_exc() + chr(10))
        raise
