"""Where antz keeps its data.

Small, precious data stays in the project's dataSave/ folder:
  best/ (the --load seed pool), run manifests, viewer_cache/.

Bulky, regenerable data goes to BULK, an external drive when there is one:
  deaths/ (multi-GB JSONL logs), captures/ (timelapse frames),
  timelapses/ (videos), recordings/ (SVG/PDF), snapshots/ (per-run autosaves).

BULK is chosen in this order:
  1. the ANTZ_BULK_DIR environment variable,
  2. Q:\\PROJECTS\\ANTZ if that folder exists (the main desktop),
  3. dataSave/ itself (the Pi and any other machine keep the old layout).
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, 'dataSave')
BEST = os.path.join(DATA, 'best')
CACHE = os.path.join(DATA, 'viewer_cache')

_DEFAULT_BULK = r'Q:\PROJECTS\ANTZ'


def _pick_bulk():
    env = os.environ.get('ANTZ_BULK_DIR')
    if env:
        return env
    if os.name == 'nt' and os.path.isdir(_DEFAULT_BULK):
        return _DEFAULT_BULK
    return DATA


BULK = _pick_bulk()
DEATHS = os.path.join(BULK, 'deaths')
CAPTURES = os.path.join(BULK, 'captures')
TIMELAPSES = os.path.join(BULK, 'timelapses')
RECORDINGS = os.path.join(BULK, 'recordings')
# Autosaves: on the bulk drive when there is one, else dataSave/ as before.
SNAPSHOTS = DATA if os.path.normcase(BULK) == os.path.normcase(DATA) else os.path.join(BULK, 'snapshots')


def manifest_path(run_id):
    return os.path.join(DATA, f'{run_id}.manifest.json')
