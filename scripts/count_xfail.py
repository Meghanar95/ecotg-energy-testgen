"""Count passed and strict-xfail tests per suite for every evaluated S1 suite of repetition 0 (pytest only, no mutation).
Usage: python scripts/count_xfail.py --split s1 > runs/s1/xfail_counts.csv"""
import argparse, csv, json, pathlib, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]

def one(done):
    work, rec = done.parent, json.loads(done.read_text())
    mod = rec["module"]
    tests = [t for t in sorted(work.glob(f"test_{mod}*.py")) if re.search(r"^\s*(async\s+)?def test", t.read_text(), re.M)]
    row = dict(label=done.parts[-4], module=mod, passed=0, xfailed=0)
    if not tests:
        return row
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        shutil.copy(work / f"{mod}.py", d)
        for t in tests:
            shutil.copy(t, d)
        try:
            p = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", *[t.name for t in tests]],
                               cwd=d, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return row
        for k in ("passed", "xfailed"):
            m = re.search(rf"(\d+) {k}", p.stdout)
            row[k] = int(m[1]) if m else 0
    return row

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="s1"); ap.add_argument("--workers", type=int, default=32)
a = ap.parse_args()
dones = sorted(d for d in (ROOT / "runs" / a.split).glob("*/rep0/*/done.json") if not d.parts[-4].endswith("-raw")
               and not d.parts[-4].startswith("probe-"))
with ThreadPoolExecutor(a.workers) as ex:
    rows = list(ex.map(one, dones))
w = csv.DictWriter(sys.stdout, fieldnames=["label", "module", "passed", "xfailed"]); w.writeheader(); w.writerows(rows)
