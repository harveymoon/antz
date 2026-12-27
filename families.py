"""
Living evolution by families (what the Raspberry Pi runs).

A few families of clones share one world, one nest and one scent field. Each
family is one brain. All families are scored over the same stretch of time in
the same world, so luck with terrain and food hits them all alike. At the end
of every round the weakest family's ants take on a new brain:

  usually   a slightly mutated copy of the leading family's brain
  sometimes a random brain from the history pool, trying for a family slot

One round is a noisy test, so families are rated over their whole life, and a
newcomer has to do better for several rounds before it can take the lead.
Breeding from single-round winners made the brains slowly worse.

A family that keeps winning is added to the history pool, so its brain can
come back later. Everything is saved after each round, and the next start
carries on from there.

The first brains come from the GPU-trained colony files in colonies/.
"""
import glob
import json
import os
import random
import time

import antz_paths
import train

COLONY_DIR = os.path.join(antz_paths.ROOT, 'colonies')
STATE_DIR = os.path.join(antz_paths.DATA, 'families')

ROUND_STEPS = 3000        # steps per round
POOL_CHANCE = 0.15        # how often the free slot goes to a history brain
RATING_CAUTION = 3        # rounds of 'average' a newcomer's rating starts with
PICKUP_CREDIT = 0.1       # same as the trainers
MAX_SYNAPSES = 40
WINS_FOR_POOL = 3         # round wins in a row that earn a place in the pool
POOL_MAX = 60             # history brains earned here (trained ones always stay)
COLLAPSE_FRACTION = 0.1   # a round below this share of normal counts as failed
COLLAPSE_ROUNDS = 2       # failed rounds in a row before trained brains return

# Easy to tell apart, and away from the blue, red and green used for nest
# scent, food scent and food.
COLORS = [(255, 220, 40), (60, 235, 255), (255, 90, 235), (255, 255, 255),
          (255, 150, 60), (180, 140, 255)]


def trained_brains(path=None):
    """[(brain, label, fitness)] from GPU trainer files, best first."""
    files = [path] if path else sorted(glob.glob(os.path.join(COLONY_DIR, '*.json')))
    found, seen = [], set()
    for f in files:
        try:
            with open(f) as fh:
                data = json.load(fh)
        except (OSError, ValueError) as e:
            print(f'[FAMILIES] Could not read {f}: {e}')
            continue
        # Brains trained under the old brain rules do not work any more.
        if not isinstance(data, dict) or data.get('trainer') != 'colony-gpu':
            print(f'[FAMILIES] Skipping {os.path.basename(f)}: not a GPU-trained colony file')
            continue
        for a in data.get('BestAnts', []):
            brain = [train._fix(s) for s in a.get('brain') or []]
            key = json.dumps(brain)
            if brain and key not in seen:
                seen.add(key)
                label = f"{data.get('runID', '?')}/gen{a.get('gen', '?')}"
                found.append((brain, label, a.get('fitness', 0)))
    found.sort(key=lambda t: t[2], reverse=True)
    return found


class Family:
    def __init__(self, fid, brain, color, origin, parent=-1, wins=0, rounds=0):
        self.id = fid
        self.brain = [train._fix(s) for s in brain]
        self.color = color
        self.origin = origin        # e.g. 'trained g7691ff9/gen99', 'weight', 'pool ...'
        self.parent = parent
        self.wins = wins            # round wins in a row
        self.rounds = rounds        # rounds survived
        self.score = 0.0            # last round's score
        self.edge = 0.0             # summed lead over the round average (0.1 = 10% better)
        self.new_round()

    def new_round(self):
        self.deliveries = 0
        self.pickups = 0
        self.ant_steps = 0

    def measure(self):
        """Food brought home per 1,000 steps by 20 ants (pickups count a tenth)."""
        if not self.ant_steps:
            return 0.0
        return (self.deliveries + PICKUP_CREDIT * self.pickups) * 20000.0 / self.ant_steps

    def rating(self):
        """Average lead over the other families, held near 0 while young."""
        return self.edge / (self.rounds + RATING_CAUTION)

    def to_json(self):
        return {'id': self.id, 'brain': self.brain, 'color': list(self.color),
                'origin': self.origin, 'parent': self.parent, 'wins': self.wins,
                'rounds': self.rounds, 'score': self.score, 'edge': self.edge}


class FamilyEvolution:
    def __init__(self, colony, n=4, colony_file=None, fresh=False, state_dir=STATE_DIR,
                 round_steps=ROUND_STEPS, rng=None):
        self.colony = colony
        self.n = max(2, min(n, len(COLORS)))
        self.rng = rng or random.Random()
        self.round_steps = round_steps
        self.state_path = os.path.join(state_dir, 'state.json')
        self.backup_path = os.path.join(state_dir, 'state.prev.json')
        self.log_path = os.path.join(state_dir, 'rounds.jsonl')
        self.trained = trained_brains(colony_file)
        self.pool = []              # winners bred here: {'brain', 'label', 'score'}
        self.families = []
        self.next_id = 0
        self.round = 0
        self.normal = 0.0           # running average of a round's total score
        self.failed_rounds = 0
        self.round_start = colony.totalSteps
        if fresh or not self._load():
            if not self.trained:
                raise RuntimeError(f'no GPU-trained colony file in {COLONY_DIR}')
            for i in range(self.n):
                brain, label, _ = self.trained[i % len(self.trained)]
                self.families.append(self._make(brain, COLORS[i], f'trained {label}'))
            print(f'[FAMILIES] Starting {self.n} families from {len(self.trained)} trained brains')
        colony.ants = []
        self.populate()
        self._publish()

    # ------------------------------------------------------------- ants ---
    def _make(self, brain, color, origin, parent=-1):
        f = Family(self.next_id, brain, color, origin, parent)
        self.next_id += 1
        return f

    def _dress(self, ant, fam):
        ant.family = fam
        ant.Color = list(fam.color)
        ant.antID[1] = 'F'
        ant.antID[2] = fam.id

    def populate(self):
        """Bring the colony to maxAnts: add to the smallest family, or remove
        from the largest when the limit has dropped. Waiting for deaths would
        not shrink it: well-fed ants can live for a very long time."""
        c = self.colony
        if len(c.ants) == c.maxAnts:
            return
        count = {f.id: 0 for f in self.families}
        for a in c.ants:
            count[a.family.id] += 1
        while len(c.ants) > c.maxAnts:
            fam = max(self.families, key=lambda f: count[f.id])
            # Shortest life left goes first; the ant on the brain view stays.
            ant = min((a for a in c.ants if a.family is fam), key=lambda a: (a.DebugBrain, a.life))
            if ant.recorded:
                c._finalizeRecordPath(ant)
            c.ants.remove(ant)
            count[fam.id] -= 1
        while len(c.ants) < c.maxAnts:
            fam = min(self.families, key=lambda f: count[f.id])
            self._dress(c.add_ant(brain=fam.brain, startP=c.hivePos), fam)
            count[fam.id] += 1

    def _replace(self, old, new):
        """The old family's ants carry on with the new brain. Waiting for them
        to die would not work: well-fed ants can live for a very long time."""
        self.families[self.families.index(old)] = new
        weights = [tuple(s) for s in new.brain]
        for a in self.colony.ants:
            if a.family is old:
                a.brain = list(weights)
                a.neurons = [0] * len(a.neurons)
                self._dress(a, new)

    # ----------------------------------------------------------- rounds ---
    def step(self):
        """Call once per simulation step."""
        for a in self.colony.ants:
            a.family.ant_steps += 1
        if self.colony.totalSteps - self.round_start >= self.round_steps:
            self.end_round()

    def _history_pick(self):
        """A random history brain that is not already playing."""
        playing = [f.brain for f in self.families]
        options = [(b, f'trained {l}') for b, l, _ in self.trained if b not in playing]
        options += [(p['brain'], f"pool {p['label']}") for p in self.pool if p['brain'] not in playing]
        return self.rng.choice(options) if options else None

    def _remember(self, fam):
        if any(p['brain'] == fam.brain for p in self.pool) or any(b == fam.brain for b, _, _ in self.trained):
            return
        self.pool.append({'brain': fam.brain, 'label': f'family {fam.id}', 'score': fam.score})
        if len(self.pool) > POOL_MAX:
            del self.pool[self.rng.randrange(len(self.pool) - 1)]
        print(f'[FAMILIES] Family {fam.id} won {fam.wins} rounds in a row and joins the history pool')

    def end_round(self):
        self.round += 1
        for f in self.families:
            f.score = f.measure()
            f.rounds += 1
        ranked = sorted(self.families, key=lambda f: f.score, reverse=True)
        best = ranked[0]
        total = sum(f.score for f in ranked)
        # Timeline point for the families that just played, before the swap
        # (a newcomer has no score yet and would plot as zero).
        self._publish()
        self.colony.updateFitnessHistory()
        record = {'round': self.round, 'time': time.strftime('%Y-%m-%d %H:%M:%S'),
                  'scores': {f.id: round(f.score, 1) for f in ranked}}

        failed = total <= self.normal * COLLAPSE_FRACTION
        self.failed_rounds = self.failed_rounds + 1 if failed else 0
        if not failed:
            self.normal = total if not self.normal else self.normal * 0.9 + total * 0.1

        if self.failed_rounds >= COLLAPSE_ROUNDS and self.trained:
            # The colony stopped feeding itself: go back to trained brains in
            # a fresh world instead of breeding from noise.
            print('[FAMILIES] The colony stopped bringing food home - trained brains return')
            for i, old in enumerate(list(self.families)):
                brain, label, _ = self.trained[i % len(self.trained)]
                self._replace(old, self._make(brain, old.color, f'trained {label}'))
            self.failed_rounds = 0
            record['event'] = 'restart'
            self.colony.reset_world(move_nest=True, reason='families_collapse')
        elif not failed:
            for f in self.families:
                f.wins = f.wins + 1 if f is best else 0
                f.edge += f.score * len(ranked) / total - 1.0
            leader = max(ranked, key=Family.rating)
            worst = min(reversed(ranked), key=Family.rating)  # on a tie, not the leader
            if best is leader and best.wins >= WINS_FOR_POOL:
                self._remember(best)
            pick = self._history_pick() if self.rng.random() < POOL_CHANCE else None
            if pick:
                new = self._make(pick[0], worst.color, pick[1])
            else:
                brain, kind = train.mutate(leader.brain, self.rng, MAX_SYNAPSES)
                new = self._make(brain, worst.color, kind, parent=leader.id)
            self._replace(worst, new)
            record.update({'best': best.id, 'leader': leader.id, 'out': worst.id, 'in': new.id,
                           'origin': new.origin, 'parent': new.parent})
            print(f'[FAMILIES] Round {self.round}: best family {best.id} ({best.score:.0f}), leader {leader.id}, '
                  f'family {worst.id} ({worst.score:.0f}) makes way for {new.id} ({new.origin})')

        for f in self.families:
            f.new_round()
        self.round_start = self.colony.totalSteps
        self._publish()
        self.save(record)

    def _publish(self):
        """Keep the leaderboard, timeline and autosave showing the families."""
        self.colony.BestAnts = [
            {'food': f.rounds, 'brain': f.brain, 'antID': [f.id, 'F', f.parent],
             'fitness': f.score, 'color': list(f.color)}
            for f in sorted(self.families, key=lambda f: f.score, reverse=True)]

    # ------------------------------------------------------------ state ---
    def save(self, record=None):
        state = {'round': self.round, 'next_id': self.next_id, 'normal': self.normal,
                 'families': [f.to_json() for f in self.families], 'pool': self.pool}
        try:
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            # Write, flush to the card, then swap in: the power can go at any time.
            tmp = self.state_path + '.tmp'
            with open(tmp, 'w') as fh:
                json.dump(state, fh)
                fh.flush()
                os.fsync(fh.fileno())
            if os.path.exists(self.state_path):
                os.replace(self.state_path, self.backup_path)
            os.replace(tmp, self.state_path)
            if record:
                with open(self.log_path, 'a') as fh:
                    fh.write(json.dumps(record) + '\n')
        except OSError as e:
            print(f'[FAMILIES] Could not save: {e}')

    def _load(self):
        """The last save, or the one before it if that is missing or damaged."""
        return self._load_file(self.state_path) or self._load_file(self.backup_path)

    def _load_file(self, path):
        if not os.path.exists(path):
            return False
        try:
            with open(path) as fh:
                s = json.load(fh)
            fams = []
            for d in s['families'][:self.n]:
                f = Family(d['id'], d['brain'], tuple(d['color']), d['origin'],
                           d['parent'], d['wins'], d['rounds'])
                f.score = d['score']
                f.edge = d.get('edge', 0.0)
                fams.append(f)
            if len(fams) < 2:
                raise ValueError('fewer than two families saved')
            pool = [{'brain': [train._fix(x) for x in p['brain']], 'label': p['label'],
                     'score': p['score']} for p in s['pool']]
            next_id, rnd, normal = int(s['next_id']), int(s['round']), float(s['normal'])
        except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
            print(f'[FAMILIES] {os.path.basename(path)} is unreadable ({e})')
            try:
                os.replace(path, path + '.bad')
            except OSError:
                pass
            return False
        self.families, self.pool = fams, pool
        self.next_id, self.round, self.normal = next_id, rnd, normal
        for i in range(len(fams), self.n):      # more families asked for than saved
            used = [f.color for f in self.families]
            color = next(c for c in COLORS if c not in used)
            brain, kind = train.mutate(self.families[i % len(fams)].brain, self.rng, MAX_SYNAPSES)
            self.families.append(self._make(brain, color, kind, self.families[i % len(fams)].id))
        print(f'[FAMILIES] Carrying on from round {self.round} with {len(self.families)} families '
              f'and {len(self.pool)} brains in the history pool')
        return True
