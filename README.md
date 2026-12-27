# Antz - Evolving Ant Colony Simulation

A genetic algorithm-based ant colony simulation where ants evolve neural network "brains" to find food and return it to the hive. Over time, successful ants reproduce and pass on their neural patterns, leading to emergent foraging behaviors.

## How It Works

Each ant has a simple neural network brain with:
- **Inputs**: 28 sensors for direction, food location, pheromones (nest/food, 4 directions each), terrain density, hive direction/distance, carrying food state, last move/turn, a constant bias, and a **goal-scent compass** (`trailDir`, `trailStr`). Goal sensors are state-gated because the brain can only add signals: `foodDir` reads 0 while carrying, `getHiveDirection` reads 0 while *not* carrying, and the scent compass points up the *food* scent while searching and up the *nest* scent while carrying.
- **Hidden Neurons**: 6 internal neurons that store and process information
- **Outputs**: Movement (forward/backward) and turning

Pheromones are a distance map, not a traffic counter: a cell keeps the **strongest** deposit made on it, and deposit strength falls with distance from the source (the nest for nest scent, the pickup site for food scent). Following a scent uphill therefore leads to its source. Scent evaporates, so trails to exhausted food fade. Foragers walking on food scent burn up to 80% less life. Turning is summed over the brain pass and capped at 1 radian per step. Dirt costs up to 8 life per cell (it slows ants; it no longer kills them in a few cells).

Ants that successfully find food and return it to the hive gain fitness points. When ants die, the best performers are added to a leaderboard (top 200). New ants are spawned using mutations and crossovers of the best-performing brains.

## Installation

```bash
pip install pygame numpy
```

## Usage

```bash
python main.py [options]
```

## Command Line Arguments

| Argument | Description |
|----------|-------------|
| `--load` | Load best ants from saved data files in `dataSave/best/` folder |
| `--single-brain FILE` | Monoculture test: seed **every** ant with one brain from a best-ants JSON file and disable evolution (no mutation/crossover/stagnation). Lets you watch a single brain forage in a clean sim. |
| `--brain-rank N` | Which ranked brain to use from `--single-brain` (0 = highest fitness, the default) |
| `--families [N]` | Living evolution: N families of clones (default 4) share one nest and compete, starting from GPU-trained brains. `--pi --load` does this too |
| `--colony FILE` | GPU-trained colony file for `--families` (default: every file in `colonies/`) |
| `--fresh-families` | Ignore the saved families and start again from the trained brains |
| `--headless` | Run without graphics. Auto-saves every 60 seconds. Press `Ctrl+C` to stop |
| `--test` | Test mode: 1 ant, 1 FPS, brain debug enabled |
| `--paths` | Start with trail/path view mode enabled |
| `--debug` | Enable debug mode with extra console output |
| `--pi` | Raspberry Pi mode: fullscreen, optimized for small screens |
| `--scale N` | Pixel scale factor for Pi / fullscreen mode (default: 2). `1` = native, higher = render at lower res and stretch |
| `--fullscreen` | Fullscreen on a desktop monitor; resolution auto-detected |
| `--monitor N` | Which monitor to use with `--fullscreen` (0=primary, 1=second, ...) |
| `--size WxH` | Window/world size in pixels for windowed or headless runs, e.g. `2000x2000` (default `1000x1000`; ignored with `--pi`/`--fullscreen`) |
| `--capture N` | Timelapse: save a clean PNG frame (no HUD) every N sim steps to `<bulk>/captures/{runID}/` |
| `--profile N` | Run N frames under cProfile, print hotspots, save `dataSave/profile_last.pstats`, exit |

### Examples

```bash
# Start fresh simulation with graphics
python main.py

# Continue training from saved ants
python main.py --load

# Monoculture test: all ants are clones of the single best brain in a file,
# evolution disabled - watch how that one brain behaves in a clean sim
python main.py --single-brain dataSave/best/89d1b64d_20260612-234427.json

# Test the 3rd-best brain from a file instead of the best
python main.py --single-brain dataSave/best/89d1b64d_20260612-234427.json --brain-rank 2

# Fast training without graphics
python main.py --headless --load

# Debug a single ant step-by-step
python main.py --test

# Run on Raspberry Pi
python main.py --pi --load
```

## Living evolution on the Pi (families)

The heavy training runs on the GPU (`train_gpu.py`). The Pi then keeps evolving
the trained brains by itself (`families.py`):

- Four families of 20 clones share one nest and one scent field. Each has its own color.
- Every 3,000 steps the families are scored on food brought home. The weakest
  family's ants take on a slightly mutated copy of the leading brain, or
  (15% of the time) a random brain from the history pool that gets to try for the slot.
- Families are rated over their whole life, not one round, so a lucky mutant cannot
  push out a good brain.
- The leading family joins the history pool once it wins three rounds in a row.
- If the colony stops bringing food home for two rounds, the trained brains return
  in a fresh world.
- Families have no built-in sense of where the nest is, same as in training.

Everything is saved after each round to `dataSave/families/` (`state.json`, plus one
line per round in `rounds.jsonl`), so switching the Pi off loses at most one round.
The save before it is kept as `state.prev.json` and used if `state.json` is damaged.

On the Pi the world is regenerated (same nest) once 40% of its dirt is dug away.
Without that, deliveries drop as the world ages.

To give the Pi a new colony, copy the trainer's `dataSave/colony/<id>.champion.json`
to `colonies/<id>.json`, commit, and `git pull` on the Pi. New brains join the
history pool; add `--fresh-families` once to start over from them.

## Timelapse recording

Capture the run as a frame sequence and assemble it into a video:

```bash
# 2000x2000 world, one frame every 100 steps (or double-click record_timelapse.bat)
python main.py --size 2000x2000 --capture 100

# Pass extra flags through the bat file too:
record_timelapse.bat --load --paths
```

Frames are saved as `<bulk>/captures/{runID}/frame_000001.png` (see Data Files), `frame_000002.png`, ...
sequentially numbered and HUD-free, so one run = one folder = one video. Assemble with
ffmpeg from inside the capture folder:

```bash
ffmpeg -framerate 30 -i frame_%06d.png -c:v libx264 -pix_fmt yuv420p timelapse.mp4
```

At 2000x2000 the world is 250x250 tiles (~7.7x the default 1000x1000 / 125x125 world),
so expect a slower step rate and plan the capture interval accordingly.

If the requested `--size` doesn't fit on your monitor, the window automatically opens
scaled down to fit - the simulation still renders (and captures) at the full requested
resolution, and mouse clicks are mapped back to the right world cell.

## Colony benchmark (the finish-line test)

```bash
python evaluate.py dataSave/best/<file>.json     # top brain in a save file
python evaluate.py handwired                     # hand-written trail follower (reference)
python evaluate.py random                        # a random brain (floor)
```

Runs one brain as a colony of clones, with no evolution, on seeded random worlds where
food is never closer than 25 tiles (ants see food from 10) and nothing is dropped near
the nest. Each world is run twice: normally, and with every ant's pheromone senses off.
It reports food delivered per 1,000 steps and the **lift** (with / without pheromones).
A lift above 1 means the ants forage better because they can smell each other's trails.
Same brain + same code = same score, so it is the yardstick for every future change.

Reference scores (4 worlds, 3,000 steps, 200 ants): random brain 0, hand-written
forager without trail-following 231, with trail-following 409 (lift 1.77).

## Parallel Training

Run multiple instances simultaneously for faster evolution:

```bash
# Run 10 parallel headless instances
python parallel_runner.py -n 10

# Run 4 instances for 30 minutes
python parallel_runner.py -n 4 --duration 1800

# Start fresh (no load)
python parallel_runner.py --no-load
```

Each instance gets a unique Run ID. All instances share the `dataSave/` folder.

## Data Organization

Use `organize_data.py` to clean up save files:

```bash
# Preview changes (dry run)
python organize_data.py --dry-run

# Keep top 1% performers, archive the rest
python organize_data.py --top-percent 1

# Keep only files with fitness >= 50000
python organize_data.py --min-fitness 50000

# Delete archive instead of moving
python organize_data.py --delete-archive
```

Or double-click `organize_best.bat` to keep top 1%.

**File format**: `{runID}_{timestamp}.json` (e.g., `a1b2c3d4_20260121-160604.json`)

## Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Save current best ants |
| `R` | Reset world (regenerate terrain, clear pheromones) |
| `T` | Toggle trail/path view mode |
| `P` | Toggle brain debug overlay (slows to 1 FPS) |
| `L` | Toggle lifeline view (per-ant timelines: pickup `X`, deliver `O`, death `\|`) |
| `F` | (Lifeline view only) Toggle follow-bottom mode |
| `H` | Halve the maximum ant count |
| `A` | Increase maximum ant count by 1000 |
| `U` | Fast-forward 1000 simulation steps |
| `C` | Cull bottom 50% of leaderboard |
| `V` | Start/stop recording ant paths to SVG + PDF (for a pen/drawing machine) |
| `G` | Toggle the bottom fitness timeline graph |
| `B` | Toggle the top-ants leaderboard popup |
| `[` / `]` | Decrease / increase mutation rate by 5% |
| `+` / `=` | Increase target FPS |
| `-` | Decrease target FPS |
| `X` | Shutdown Raspberry Pi (Pi mode only) |

## Mouse Controls

| Action | Effect |
|--------|--------|
| **Right-click** | Add +5 food at mouse position |
| **Left-click** | Show cell info (food, pheromones, terrain) |

## Display

Top-right corner shows:
- `FPS: 5.2/6` - Current FPS / Target FPS
- `Ants: 450/500` - Current ants / Max ants
- `Food: 1234` - Total food on field

## Data Files

Data is split between the project and a bulk data drive (see `antz_paths.py`):

**Project `dataSave/`** (small, kept on C:):
- **best/**: the `--load` seed pool. Promote a run into it with `python promote_run.py <runID> --top 1`
- **{runID}.manifest.json**: per-run flags/world size/commit
- **viewer_cache/**: distilled series for the web viewer

**Bulk folder** (`Q:\PROJECTS\ANTZ` on the desktop; override with the `ANTZ_BULK_DIR`
env var; machines without it, like the Pi, fall back to `dataSave/`):
- **deaths/**: per-death JSONL logs + `{runID}.resets.jsonl`
- **captures/{runID}/**: timelapse frames
- **timelapses/**: assembled videos
- **recordings/**: SVG/PDF path recordings
- **snapshots/**: per-run autosaves (newest 5 per run). Each `BestAnts` JSON holds the top 200 brains with fitness scores

## Sim history viewer (web)

```bash
python viewer.py        # index new data, serve http://localhost:8008
python viewer.py --index  # just refresh the caches and exit
```

A dependency-free local web app for browsing current and past runs: run list
(live runs badged), summary cards, delivery/pickup/lifespan/board-fitness
charts with world-reset markers, the run manifest, and a timeline scrubber
synced to the run's timelapse video (or raw capture frames).

Death logs are distilled once into small caches (`dataSave/viewer_cache/`) -
a multi-GB log becomes ~100 KB of binned series, updated incrementally while
a run is live. **Once cached, raw death logs can be deleted to reclaim disk**;
the viewer keeps working from the cache. Every run also writes a manifest
(`dataSave/{runID}.manifest.json`) recording its flags, world size, capture
interval and code commit.

## Observability: per-death log + analyzer

Every ant death appends one JSON line to `<bulk>/deaths/{runID}.jsonl`. Each line includes:

- `step`, `antID`, `birth_step`, `lifespan`
- `food_consumed`, `farthest`, `carrying_at_death`
- `fitness_final` and the **`fitness_breakdown`** — fitness contribution per source: `pickup`, `deliver_base`, `deliver_distance`, `death_nav`, `death_exploration` (`trail_step` appears in logs from older runs; trail-following now pays in reduced life drain instead of fitness)
- `brain_size`, `brain_hash`, `color` (RGB)
- `events` — list of `[step, "pickup", dist]` / `[step, "deliver", dist]` entries, where `dist` is the food's distance from the nest in tiles (logs from before 2026-10-06 have no `dist`)

This lets you answer the questions you actually care about — *what % of ants delivered food? what reward source dominates the winners?* — without staring at the simulation for days.

### Analyze a run

After (or during) a run:

```bash
python analyze_deaths.py dataSave/deaths/<runID>.jsonl
```

The analyzer prints six sections:

1. **Survival & trip completion** — % pickup, % deliver, multi-trip rate, lifespan/fitness percentiles
2. **Aggregate reward decomposition** — which fitness sources drove the entire run
3. **Top performers' reward decomposition** — which sources are *being selected for* in the winners
4. **Top N ants** by fitness with full breakdown
5. **Time-bucketed trends** — does %deliver / median fitness rise over the run? (this is your "is learning happening" answer)
6. **Brain-size vs fitness vs deliver rate** — does brain capacity correlate with success?

### Live lifeline view in-app

Press `L` during a graphical run to overlay a scrolling list of dead ants. Each row is a brain-colored line scaled to the ant's lifespan, with `X` markers for food pickups, `O` for deliveries, and a `|` cap at death.

Default mode is `[SCROLL]` — the viewport is anchored to the rows you scrolled to, so new deaths appended below don't move what you're reading. Press `F` to toggle `[FOLLOW]` mode where the view sticks to the latest deaths. Any scroll-wheel input drops follow mode. `HOME` jumps to the oldest entry, `END` snaps to the newest without enabling follow.

The death log file persists across runs, so you can also analyze prior runs offline.

## Recording paths for a drawing machine (SVG + PDF)

Press `V` to **start** recording, `V` again to **stop**. The result is written to
`<bulk>/recordings/` as both an `.svg` (for a pen plotter / drawing machine) and
a `.pdf` (dependency-free, for preview/print). Paths are in world-tile coordinates,
so the drawing has the same proportions as the field.

The recording only captures **complete, birth-to-death ant paths**:

- When you **start**, only ants spawned *from that moment on* are recorded — ants
  already wandering are skipped, so you never get a partial "second half" of a run.
- When you **stop**, no new ants are added to the recording, but every ant that was
  spawned during the window keeps drawing its path until it dies. The file is saved
  only once **all** of those ants have died — so the last drawings are whole too.

While recording, a red `● REC` indicator (bottom-left) shows the number of paths
banked and how many recorded ants are still alive; after you stop it turns amber
(`■ SAVING`) until the last ant dies and the files are written. A world reset mid-
recording (`R`, or a stagnation reset) breaks each path cleanly instead of drawing a
line across the canvas. Files are named `rec_{runID}_{session}.svg` / `.pdf`.

## Ant Types

The second element of ant IDs indicates creation method:
- `L` - Loaded from file
- `M` - Mutated from a best ant
- `CL` - Clone of a best ant
- `CH` - Child (crossover of two parents)
- `EM` - Evolution mutated (heavy mutation during stagnation)
- `HY` - Hybrid (mixed from multiple parents)

## Tips

- Use `parallel_runner.py` for overnight training (10+ instances)
- Run `organize_best.bat` periodically to clean up data files
- Press `C` to cull leaderboard if evolution stagnates
- Adjust target FPS with `+`/`-` to balance speed vs ant count
- Right-click to add food and guide ants during debugging

## Colony trainer

`train.py` breeds brains by how well a whole colony of clones forages, instead
of by one ant's food count. Each candidate brain runs as a clone colony on a
few random worlds (new worlds every generation, the same ones for every
brain); the best survive and the rest are replaced by their children, mostly
small weight changes. Every 5 generations the best brain takes the fixed
benchmark above.

    python train.py                     # new run
    python train.py --resume <run_id>   # continue one

Output goes to `dataSave/colony/`: `<run_id>.log.csv` (one line per
generation), `<run_id>.state.json` (for `--resume`) and
`<run_id>.champion.json`, which `evaluate.py` and
`main.py --single-brain` can load.

## Findings

- **Evolution only cooperates when it has to.** With the built-in
  direction-to-nest input, trained colonies reached 604 deliveries per 1,000
  steps on the benchmark without using pheromones at all (identical score
  with scent switched off). With that input removed, trail-following
  appeared within 10 generations, and the champion's deliveries fell from
  225 to 88 without food scent and to 12 without nest scent. If a collective
  behaviour is not evolving, look for an individual shortcut and remove it.
