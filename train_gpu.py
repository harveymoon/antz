"""
GPU colony trainer - breeds brains by whole-colony foraging score, with every
colony of a generation simulated at once on the graphics card (gpu_sim.py).

Run it with the PyTorch environment on the bulk drive:

  Q:\\PROJECTS\\ANTZ\\venv\\Scripts\\python.exe train_gpu.py
  Q:\\PROJECTS\\ANTZ\\venv\\Scripts\\python.exe train_gpu.py --resume <run_id>
  ... train_gpu.py --shapes pc,pi        # also train on Pi-sized worlds

Same breeding scheme as train.py (islands, mostly small weight changes,
stagnation shake-up), only much bigger and faster: by default 192 brains x 8
worlds = 1,536 colonies per generation, about a minute on an RTX A4500.

World shapes (--shapes):
  pc    125 x 125 tiles, 150 ants, food at least 25 tiles out   (the benchmark)
  pi    the Pi's field: 20 x 80 tiles, 80 ants, food from 7 tiles
  big   250 x 250 tiles, 300 ants

Output, in dataSave/colony/ (same formats as train.py):
  <run_id>.log.csv   <run_id>.state.json   <run_id>.champion.json
Check a champion in the Python sim with:
  python evaluate.py dataSave/colony/<run_id>.champion.json
"""
import argparse
import json
import os
import random
import time
import uuid

import numpy as np

import gpu_sim
import train
from train import OUT_DIR, PICKUP_CREDIT, SIZE_PENALTY, crossover, mutate, random_brain

SHAPES = {
    #        world pixels   tile  pi     ants
    'pc':  ((1000, 1000),   8,    False, 150),
    'pi':  ((120, 480),     6,    True,  80),
    'big': ((2000, 2000),   8,    False, 300),
}
BENCH_SEEDS = list(range(1000, 1008))
BENCH_ANTS, BENCH_STEPS = 200, 3000
BANK = 48          # worlds per shape the trainer draws from (seeds 50000...)


def bank_seeds():
    return [50000 + i for i in range(BANK)]


def score_population(pop, gen, cfg):
    """Every brain on the same worlds. Returns per-brain result dicts."""
    P = len(pop)
    weights = np.stack([gpu_sim.brain_matrix(b) for b in pop])
    raws, delivs, picks, dists = [], [], [], []
    for shape in cfg['shapes']:
        size_px, tile, pi, ants = SHAPES[shape]
        n_w = cfg['worlds']
        # Half of last generation's worlds come back, so one lucky draw counts less.
        seeds = [bank_seeds()[(gen * (n_w // 2) + k) % BANK] for k in range(n_w)]
        worlds = [gpu_sim.load_world(s, size_px, ants, tile, pi) for s in seeds]
        sim = gpu_sim.Sim(np.repeat(weights, n_w, axis=0), worlds * P, ants,
                          home_sense=cfg['home_sense'], seed=random.getrandbits(48))
        r = sim.run(cfg['steps'])
        d = r['deliv_per_1k'].reshape(P, n_w)
        p = r['pickups_per_1k'].reshape(P, n_w)
        raw = d + PICKUP_CREDIT * p
        best = raw.max(axis=0, keepdims=True)
        raws.append(np.where(best > 0, raw / np.maximum(best, 1e-9), 0.0))
        delivs.append(d)
        picks.append(p)
        dists.append(r['avg_dist'].reshape(P, n_w))
    norm = np.concatenate(raws, axis=1).mean(axis=1)
    d_all, p_all = np.concatenate(delivs, axis=1), np.concatenate(picks, axis=1)
    dist_all = np.concatenate(dists, axis=1)
    return [{'fitness': float(norm[i] * max(0.0, 1.0 - SIZE_PENALTY * len(pop[i]))),
             'deliv': float(d_all[i].mean()), 'pick': float(p_all[i].mean()),
             'worst': float(d_all[i].min()), 'dist': float(dist_all[i].mean()),
             'by_shape': [float(d.mean(axis=1)[i]) for d in delivs]} for i in range(P)]


def benchmark(brains, cfg):
    """Fixed exam for several brains at once: the benchmark worlds, with all
    scent, no scent, no food scent and no nest scent."""
    size_px, tile, pi, _ = SHAPES['pc']
    worlds = [gpu_sim.load_world(s, size_px, BENCH_ANTS, tile, pi) for s in BENCH_SEEDS]
    modes = [False, True, 'food', 'nest']
    bs, ws, bl = [], [], []
    for b in brains:
        for w in worlds:
            for m in modes:
                bs.append(b)
                ws.append(w)
                bl.append(m)
    r = gpu_sim.run_colonies(bs, ws, BENCH_ANTS, BENCH_STEPS, home_sense=cfg['home_sense'], blind=bl, seed=12345)
    d = r['deliv_per_1k'].reshape(len(brains), len(worlds), len(modes))
    dist = r['avg_dist'].reshape(len(brains), len(worlds), len(modes))
    out = []
    for i in range(len(brains)):
        n, b = float(d[i, :, 0].mean()), float(d[i, :, 1].mean())
        out.append({'deliv': n, 'blind': b, 'lift': (n / b) if b > 0 else None,
                    'no_food_scent': float(d[i, :, 2].mean()), 'no_nest_scent': float(d[i, :, 3].mean()),
                    'worst': float(d[i, :, 0].min()), 'dist': float(dist[i, :, 0].mean())})
    return out


def save_all(run_id, cfg, gen, pop, hall, rng, stag):
    train._write_json(os.path.join(OUT_DIR, f'{run_id}.state.json'),
                      {'run_id': run_id, 'cfg': cfg, 'gen': gen, 'pop': pop, 'hall': hall, 'stag': stag,
                       'rng': [rng.getstate()[0], list(rng.getstate()[1]), rng.getstate()[2]]})
    train._write_json(os.path.join(OUT_DIR, f'{run_id}.champion.json'),
                      {'runID': run_id, 'trainer': 'colony-gpu', 'homeSense': cfg['home_sense'],
                       'BestAnts': [{'brain': h['brain'], 'fitness': round(h['deliv'], 2), 'food': 0,
                                     'benchBlind': round(h['blind'], 2), 'benchNoFoodScent': round(h['no_food_scent'], 2),
                                     'benchNoNestScent': round(h['no_nest_scent'], 2), 'gen': h['gen']}
                                    for h in sorted(hall, key=lambda h: -h['deliv'])]})


def main_cli():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--resume', metavar='RUN_ID')
    ap.add_argument('--gens', type=int, default=100, help='generations to run in this session')
    ap.add_argument('--pop', type=int, default=192, help='brains in total, split evenly over the islands')
    ap.add_argument('--islands', type=int, default=6)
    ap.add_argument('--elite', type=int, default=4, help='brains per island that survive unchanged')
    ap.add_argument('--worlds', type=int, default=8, help='worlds per brain per generation, per shape')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--shapes', default='pc', help='comma list of world shapes: pc, pi, big')
    ap.add_argument('--max-synapses', type=int, default=40)
    ap.add_argument('--home-sense', action='store_true',
                    help='give ants the built-in direction/distance to the nest (off by default)')
    ap.add_argument('--stagnate-after', type=int, default=20)
    ap.add_argument('--bench-every', type=int, default=5)
    ap.add_argument('--gpu-share', type=float, default=1.0,
                    help='share of GPU time to use, e.g. 0.5 = half (runs take twice as long)')
    a = ap.parse_args()

    gpu_sim.GPU_SHARE = max(0.05, min(1.0, a.gpu_share))
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random()
    if a.resume:
        with open(os.path.join(OUT_DIR, f'{a.resume}.state.json')) as f:
            st = json.load(f)
        run_id, cfg, gen0, pop, hall, stag = st['run_id'], st['cfg'], st['gen'], st['pop'], st['hall'], st['stag']
        rng.setstate((st['rng'][0], tuple(st['rng'][1]), st['rng'][2]))
        print(f'Resuming {run_id} at generation {gen0}')
    else:
        run_id = 'g' + uuid.uuid4().hex[:7]
        a.pop -= a.pop % a.islands
        cfg = {'pop': a.pop, 'islands': a.islands, 'elite': a.elite, 'worlds': a.worlds, 'steps': a.steps,
               'shapes': a.shapes.split(','), 'max_synapses': a.max_synapses, 'home_sense': a.home_sense,
               'stagnate_after': a.stagnate_after, 'shake_gens': 3, 'migrate_every': 10}
        gen0, hall, stag = 0, [], {'best': 0.0, 'since': 0, 'shake': 0}
        pop = [random_brain(rng, 6, min(20, cfg['max_synapses'])) for _ in range(cfg['pop'])]
        print(f'New run {run_id}: {cfg["pop"]} random brains')

    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(f'Antz GPU trainer {run_id}')
        except Exception:
            pass

    n_isl, isl_size = cfg['islands'], cfg['pop'] // cfg['islands']
    print(f'{n_isl} islands of {isl_size}. Shapes {cfg["shapes"]}, {cfg["worlds"]} worlds each, {cfg["steps"]} steps. '
          f'Home sense {"on" if cfg["home_sense"] else "OFF"}.')
    print('Preparing worlds (first time only) ...', flush=True)
    for shape in cfg['shapes']:
        size_px, tile, pi, ants = SHAPES[shape]
        gpu_sim.ensure_worlds(bank_seeds(), size_px, ants, tile, pi)
    gpu_sim.ensure_worlds(BENCH_SEEDS, SHAPES['pc'][0], BENCH_ANTS, SHAPES['pc'][1], False)
    print(f'Files: {os.path.join(OUT_DIR, run_id)}.*\n', flush=True)

    log_path = os.path.join(OUT_DIR, f'{run_id}.log.csv')
    if not os.path.exists(log_path):
        with open(log_path, 'w') as f:
            f.write('gen,seconds,best_deliv,best_pick,best_worst,best_dist,best_size,median_deliv,'
                    'bench_deliv,bench_blind,bench_no_food_scent,bench_no_nest_scent,bench_worst,bench_dist,by_shape,kinds\n')

    kinds = ['seed'] * len(pop)
    for gen in range(gen0, gen0 + a.gens):
        t0 = time.time()
        res = score_population(pop, gen, cfg)
        isl_order, won = [], {}
        for k in range(n_isl):
            idx = sorted(range(k * isl_size, (k + 1) * isl_size), key=lambda i: -res[i]['fitness'])
            isl_order.append(idx)
            for i in idx[:cfg['elite']]:
                won[kinds[i]] = won.get(kinds[i], 0) + 1
        best = max(range(len(pop)), key=lambda i: res[i]['fitness'])
        median = sorted(r['deliv'] for r in res)[len(res) // 2]

        bench = None
        if (gen + 1) % a.bench_every == 0 or gen == gen0 + a.gens - 1:
            # Exam for each island's leader; the hall of fame keeps the best.
            leaders = [pop[idx[0]] for idx in isl_order]
            marks = benchmark(leaders, cfg)
            top = max(range(n_isl), key=lambda k: marks[k]['deliv'])
            bench = marks[top]
            for k in range(n_isl):
                hall.append({'gen': gen, 'island': k, 'brain': leaders[k], **marks[k]})
            hall.sort(key=lambda h: -h['deliv'])
            del hall[12:]
            if bench['deliv'] > stag['best'] * 1.03:
                stag['best'], stag['since'] = bench['deliv'], -1
        stag['since'] += 1
        limit = cfg['stagnate_after']
        if limit and stag['since'] >= limit and stag['shake'] == 0 and n_isl > 1:
            stag['shake'], stag['since'] = cfg['shake_gens'], 0
            print(f'          STAGNATION: no benchmark gain in {limit} generations - shaking up '
                  f'{n_isl - 1} islands (leader island {best // isl_size} left alone)', flush=True)

        secs = time.time() - t0
        rb = res[best]
        line = (f'gen {gen:>4}  best {rb["deliv"]:>7.1f}/1k (worst world {rb["worst"]:>6.1f}, '
                f'pickups {rb["pick"]:>7.1f}, {len(pop[best]):>2} syn)  median {median:>6.1f}  {secs:>4.0f}s')
        if bench:
            line += (f'\n          BENCHMARK {bench["deliv"]:.1f}/1k | no scent {bench["blind"]:.1f} | '
                     f'no food scent {bench["no_food_scent"]:.1f} | no nest scent {bench["no_nest_scent"]:.1f} | '
                     f'worst world {bench["worst"]:.1f} | avg dist {bench["dist"]:.0f}')
        print(line, flush=True)
        with open(log_path, 'a') as f:
            f.write(f'{gen},{secs:.0f},{rb["deliv"]:.2f},{rb["pick"]:.2f},{rb["worst"]:.2f},{rb["dist"]:.1f},'
                    f'{len(pop[best])},{median:.2f},'
                    + (f'{bench["deliv"]:.2f},{bench["blind"]:.2f},{bench["no_food_scent"]:.2f},'
                       f'{bench["no_nest_scent"]:.2f},{bench["worst"]:.2f},{bench["dist"]:.1f}' if bench else ',,,,,')
                    + ',' + ' '.join(f'{s}:{v:.1f}' for s, v in zip(cfg['shapes'], rb['by_shape']))
                    + ',' + ' '.join(f'{k}:{v}' for k, v in sorted(won.items())) + '\n')

        # Next generation, island by island.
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
        if n_isl > 1 and (gen + 1) % cfg['migrate_every'] == 0:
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
        print('Stopped. Continue with: train_gpu.py --resume <run_id>')
    except Exception:
        import traceback
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, 'trainer_crash.txt'), 'a') as f:
            f.write(time.strftime('%Y-%m-%d %H:%M:%S') + chr(10) + traceback.format_exc() + chr(10))
        raise
