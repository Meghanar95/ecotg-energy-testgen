"""Evaluate every generated suite of a split (not energy-measured): coverage + Cosmic Ray mutation score.

python scripts/evaluate.py --split pilot            # writes runs/<split>/results.csv
Run inside .venv-eval310 (Python 3.10, same as the subjects were checked with).
"""
import argparse, csv, json, pathlib, re, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path.home() / "ecotg"


def evaluate(done):
    work = done.parent
    rec = json.loads(done.read_text())
    mod = rec["module"]
    tests = [t for t in sorted(work.glob(f"test_{mod}*.py"))
             if re.search(r"^\s*(async\s+)?def test", t.read_text(), re.M)]
    out = dict(rec, test_files=len(tests), tests_kept=0, line_cov=0.0, branch_cov=0.0, mutants=0, killed=0,
               mut_score=0.0, eval_note="")
    if not tests:
        out["eval_note"] = "no tests"
        return out
    names = " ".join(t.name for t in tests)
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        shutil.copy(work / f"{mod}.py", d)
        for t in tests:
            shutil.copy(t, d)
        run = lambda *a, t=600: subprocess.run(a, cwd=d, capture_output=True, text=True, timeout=t)
        try:
            p = run("python", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--cov={mod}",
                    "--cov-branch", "--cov-report=json:cov.json", *[t.name for t in tests])
        except subprocess.TimeoutExpired:
            out["eval_note"] = "pytest timeout"
            return out
        count = lambda word: int((re.search(rf"(\d+) {word}", p.stdout) or [0, 0])[1])
        out["tests_kept"] = count("passed") + count("xfailed")   # xfail(strict) = expected-exception tests
        out["xfailed"] = count("xfailed")
        if (d / "cov.json").exists():
            t = json.loads((d / "cov.json").read_text())["totals"]
            out["line_cov"] = round(100 * t["covered_lines"] / max(t["num_statements"], 1), 1)
            out["branch_cov"] = round(100 * t.get("covered_branches", 0) / max(t.get("num_branches", 0), 1), 1)
        if p.returncode != 0:
            out["eval_note"] = "suite not green after drop"
            return out
        (d / "cr.toml").write_text(
            f'[cosmic-ray]\nmodule-path = "{mod}.py"\ntimeout = 10.0\nexcluded-modules = []\n'
            f'test-command = "python -m pytest -x -q -p no:cacheprovider {names}"\n'
            f'[cosmic-ray.distributor]\nname = "local"\n')
        try:
            run("cosmic-ray", "init", "cr.toml", "s.sqlite")
            run("cosmic-ray", "exec", "cr.toml", "s.sqlite", t=3600)
            rep = run("cr-report", "s.sqlite").stdout
            total = int((re.search(r"total jobs: (\d+)", rep) or [0, 0])[1])
            rate = run("cr-rate", "s.sqlite").stdout.strip()      # survival rate in %
            surv_pct = float(rate) if re.fullmatch(r"[\d.]+", rate) else 100.0
            out.update(mutants=total, killed=round(total * (100 - surv_pct) / 100),
                       mut_score=round(100 - surv_pct, 1) if total else 0.0)
        except subprocess.TimeoutExpired:
            out["eval_note"] = "mutation timeout"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--only", default="", help="evaluate only labels starting with this prefix (writes results_<prefix>.csv)")
    ap.add_argument("--rep", type=int, default=-1, help="evaluate only this repetition (default: all)")
    ap.add_argument("--out", default="", help="results file name (default results.csv / results_<prefix>.csv)")
    ap.add_argument("--exclude", default="", help="comma-separated label prefixes to leave out")
    ap.add_argument("--merge", default="", help="existing results CSV: suites already in it are not re-evaluated; "
                                                "its rows are kept and the new rows are added")
    args = ap.parse_args()
    old_rows = []
    if args.merge:
        old_rows = list(csv.DictReader(open(args.merge)))
    seen = {(r["label"], str(r["rep"]), r["module"]) for r in old_rows}
    dones = sorted(d for d in (ROOT / "runs" / args.split).glob("*/rep*/*/done.json")
                   if not d.parts[-4].endswith("-raw") and not d.parts[-4].startswith("probe-")
                   and d.parts[-4].startswith(args.only)            # EcoTG raw runs are scored via their variants
                   and (args.rep < 0 or d.parts[-3] == f"rep{args.rep}")
                   and not any(d.parts[-4].startswith(x) for x in args.exclude.split(",") if x))
    if seen:
        def key(d):
            r = json.loads(d.read_text())
            return (r["label"], str(r["rep"]), r["module"])
        dones = [d for d in dones if key(d) not in seen]
    print(f"evaluating {len(dones)} suites with {args.workers} workers ({len(old_rows)} kept from --merge)", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = old_rows + list(ex.map(evaluate, dones))
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path = ROOT / "runs" / args.split / (args.out or (f"results_{args.only.rstrip('-')}.csv" if args.only else "results.csv"))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # short summary per generator
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    print(f"\n{'generator':22s} {'n':>3s} {'net Wh':>8s} {'line%':>6s} {'branch%':>8s} {'mut%':>6s}")
    for lab, rs in sorted(by.items()):
        mean = lambda k: sum(float(x.get(k) or 0) for x in rs) / len(rs)   # rows from --merge are strings
        print(f"{lab:22s} {len(rs):3d} {mean('net_wh'):8.3f} {mean('line_cov'):6.1f} "
              f"{mean('branch_cov'):8.1f} {mean('mut_score'):6.1f}")
    print("\nresults:", path)


if __name__ == "__main__":
    main()
