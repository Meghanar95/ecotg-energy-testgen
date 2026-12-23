"""Reviewer controls for the EcoTG paper: MF-1R, CF-1R, EcoTG round without Pynguin, repeat runs, xfail counts.
Adds a "controls" block to numbers.json. Run after stats.py:  python ctrl_stats.py
"""
import csv, json, random, statistics as S, collections
from scipy.stats import wilcoxon

f = lambda v: float(v) if v not in ("", None) else 0.0
M = "qwen-coder-32b-awq"
NAMES = {"pynguin60": "Pynguin", M: "LLM-32B", f"mutgen-{M}": "MF", f"coverup-{M}": "CF",
         f"mutgen-{M}-f1": "MF-1R", f"coverup-{M}-f1": "CF-1R", f"ecotg4-{M}-k1": "NoPyn-1R"}
for k in ["k0", "k1", "k2", "k3", "lam0.5", "lam1", "lam2", "stopfail"]:
    NAMES[f"ecotg5-{M}-{k}"] = f"EcoTG-{k}"


def load(*paths):
    R = collections.defaultdict(dict)
    for p in paths:
        for r in csv.DictReader(open(p)):
            R[NAMES[r["label"]]][r["module"]] = r
    return R


R = load("s1.csv", "cf.csv", "ctrl/mf1.csv", "ctrl/cf1.csv", "ctrl/nopyn.csv")
mods = sorted(R["MF-1R"])
for g in ("CF-1R", "NoPyn-1R"):
    assert sorted(R[g]) == mods, g


def boot(d, n=10000, seed=1):
    rnd = random.Random(seed)
    ms = sorted(S.mean(rnd.choices(d, k=len(d))) for _ in range(n))
    return [round(S.mean(d), 2), round(ms[int(0.025 * n)], 2), round(ms[int(0.975 * n) - 1], 2)]


def compare(R, a, b, ms):
    res = {}
    for k in ("mut_score", "line_cov", "branch_cov", "net_wh"):
        d = [f(R[a][m][k]) - f(R[b][m][k]) for m in ms]
        nz = [x for x in d if abs(x) > 1e-9]
        p = wilcoxon(nz).pvalue if len(nz) > 5 else None
        res[k] = {"mean_ci": boot(d), "wins": sum(x > 0.05 for x in d), "ties": sum(abs(x) <= 0.05 for x in d),
                  "losses": sum(x < -0.05 for x in d), "wilcoxon_p": None if p is None else float(f"{p:.2g}")}
    return res


def means(R, g, ms):
    return {k: round(S.mean(f(R[g][m][k]) for m in ms), 3)
            for k in ("net_wh", "line_cov", "branch_cov", "mut_score", "seconds", "tokens_out", "llm_calls")}


C = {"gen": {g: means(R, g, mods) for g in ("MF", "MF-1R", "CF", "CF-1R", "NoPyn-1R", "EcoTG-k1", "EcoTG-k0", "LLM-32B")},
     "cmp": {}}
for a, b in [("EcoTG-k1", "MF-1R"), ("EcoTG-k1", "CF-1R"), ("MF", "MF-1R"), ("CF", "CF-1R"),
             ("NoPyn-1R", "LLM-32B"), ("NoPyn-1R", "MF"), ("NoPyn-1R", "MF-1R"), ("NoPyn-1R", "CF"),
             ("NoPyn-1R", "CF-1R"), ("EcoTG-k1", "NoPyn-1R")]:
    C["cmp"][f"{a} vs {b}"] = compare(R, a, b, mods)
# NoPyn round: how often it ran and kept
C["nopyn_round"] = {"called": sum(1 for m in mods if f(R["NoPyn-1R"][m]["llm_calls"]) > 0),
                    "kept": sum(1 for m in mods if f(R["NoPyn-1R"][m]["rounds_kept"]) > 0)}
# first-round keep rate of the one-round baselines
C["mf1_kept"] = sum(1 for m in mods if f(R["MF-1R"][m]["feedback_files_kept"]) > 0)
C["mf1_rounds"] = sum(1 for m in mods if f(R["MF-1R"][m]["feedback_rounds"]) > 0)
C["cf1_kept"] = sum(1 for m in mods if f(R["CF-1R"][m]["feedback_files_kept"]) > 0)
C["cf1_rounds"] = sum(1 for m in mods if f(R["CF-1R"][m]["feedback_rounds"]) > 0)

# ---- repeat runs on 32 functions (8 per band): rep0 from the main run, rep1/rep2 new
reps = {0: R, 1: load("ctrl/rep1.csv"), 2: load("ctrl/rep2.csv")}
rmods = sorted(reps[1]["MF"])
assert sorted(reps[2]["MF"]) == rmods and len(rmods) == 32
G = ("Pynguin", "LLM-32B", "EcoTG-k0", "EcoTG-k1", "EcoTG-k3", "MF")
rep = {"n": len(rmods), "per_rep": {}, "k1_vs_MF": {}, "func_sd": {}, "func_cv_energy": {}}
for r in (0, 1, 2):
    rep["per_rep"][r] = {g: {"mut": round(S.mean(f(reps[r][g][m]["mut_score"]) for m in rmods), 1),
                             "wh": round(S.mean(f(reps[r][g][m]["net_wh"]) for m in rmods), 2)} for g in G}
    rep["k1_vs_MF"][r] = compare(reps[r], "EcoTG-k1", "MF", rmods)
for g in G:
    sds = [S.stdev([f(reps[r][g][m]["mut_score"]) for r in (0, 1, 2)]) for m in rmods]
    rep["func_sd"][g] = round(S.mean(sds), 2)
    cvs = []
    for m in rmods:
        e = [f(reps[r][g][m]["net_wh"]) for r in (0, 1, 2)]
        if S.mean(e) > 0.5:
            cvs.append(S.stdev(e) / S.mean(e))
    rep["func_cv_energy"][g] = round(100 * S.median(cvs), 1) if cvs else None
# spread of the generator means across the three runs
rep["mean_range"] = {g: [min(rep["per_rep"][r][g]["mut"] for r in (0, 1, 2)),
                         max(rep["per_rep"][r][g]["mut"] for r in (0, 1, 2))] for g in G}
rep["wh_range"] = {g: [min(rep["per_rep"][r][g]["wh"] for r in (0, 1, 2)),
                       max(rep["per_rep"][r][g]["wh"] for r in (0, 1, 2))] for g in G}
# pooled over the three runs: per-function mean of the three runs
pooled = {g: {m: {k: str(S.mean(f(reps[r][g][m][k]) for r in (0, 1, 2))) for k in ("mut_score", "line_cov", "branch_cov", "net_wh")}
              for m in rmods} for g in G}
rep["pooled_k1_vs_MF"] = compare(pooled, "EcoTG-k1", "MF", rmods)
C["repeats"] = rep

# ---- xfail counts (strict xfail tests that count as passing), main rep0 suites
X = collections.defaultdict(lambda: [0, 0, 0])
for r in csv.DictReader(open("ctrl/xfail300.csv")):
    g = NAMES.get(r["label"], r["label"])
    X[g][0] += int(r["passed"]); X[g][1] += int(r["xfailed"]); X[g][2] += int(int(r["xfailed"]) > 0)
C["xfail"] = {g: {"passed": v[0], "xfailed": v[1], "share_pct": round(100 * v[1] / max(1, v[0] + v[1]), 1),
                  "functions_with_xfail": v[2]} for g, v in X.items()}

out = json.load(open("numbers.json"))
out["controls"] = C
json.dump(out, open("numbers.json", "w"), indent=1)
print(json.dumps(C, indent=1))

# ---- Holm over the main family (stats.py) plus the control comparisons reported in the paper
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj
fam = [(k, v["mut_score"]["wilcoxon_p"]) for k, v in out["cmp"].items() if v["mut_score"]["wilcoxon_p"] is not None]
ctrl_keys = ["EcoTG-k1 vs MF-1R", "EcoTG-k1 vs CF-1R", "EcoTG-k1 vs NoPyn-1R", "NoPyn-1R vs MF-1R", "NoPyn-1R vs MF",
             "MF vs MF-1R", "CF vs CF-1R"]
fam += [(k, C["cmp"][k]["mut_score"]["wilcoxon_p"]) for k in ctrl_keys]
adj = holm([p for _, p in fam])
out["holm_all"] = {k: float(f"{a:.2g}") for (k, _), a in zip(fam, adj)}
out["holm_all_n"] = len(fam)
json.dump(out, open("numbers.json", "w"), indent=1)
print("HOLM", out["holm_all_n"], {k: out["holm_all"][k] for k in ctrl_keys + ["EcoTG-k1 vs MF", "EcoTG-k0 vs MF", "EcoTG-k0 vs CF", "MF vs CF", "EcoTG-k3 vs EcoTG-k2", "EcoTG-k1 vs CF"]})
