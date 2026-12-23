"""Single source of truth for every number in the EcoTG paper.

Reads the S1 result files and writes numbers.json. The manuscript takes its numbers only from that file.
Usage: python stats.py [--coverup results_coverup.csv]
"""
import csv, json, random, statistics as S, sys, collections
from scipy.stats import wilcoxon

f = lambda v: float(v) if v not in ("", None) else 0.0
NAMES = {"pynguin60": "Pynguin", "qwen-coder-32b-awq": "LLM-32B", "mutgen-qwen-coder-32b-awq": "MF",
         "coverup-qwen-coder-32b-awq": "CF"}
for k in ["k0", "k1", "k2", "k3", "lam0.5", "lam1", "lam2", "stopfail"]:
    NAMES[f"ecotg5-qwen-coder-32b-awq-{k}"] = f"EcoTG-{k}"

rows = list(csv.DictReader(open("s1.csv")))
if "--coverup" in sys.argv:
    rows += list(csv.DictReader(open(sys.argv[sys.argv.index("--coverup") + 1])))
R = collections.defaultdict(dict)
for r in rows:
    R[NAMES[r["label"]]][r["module"]] = r
mods = sorted(R["MF"])
assert all(len(R[g]) == len(mods) for g in R), {g: len(R[g]) for g in R}
band = {m: int(R["MF"][m]["band"]) for m in mods}

def val(g, m, k):
    return f(R[g][m][k])

out = {"n_functions": len(mods), "per_band": dict(collections.Counter(band.values())),
       "no_cr_mutants": sum(1 for m in mods if f(R["Pynguin"][m]["mutants"]) == 0), "gen": {}, "cmp": {}}
for g in R:
    out["gen"][g] = {k: round(S.mean(val(g, m, k) for m in mods), 3)
                     for k in ("net_wh", "line_cov", "branch_cov", "mut_score", "seconds", "tests_kept")}
    out["gen"][g]["total_wh"] = round(sum(val(g, m, "net_wh") for m in mods), 1)

def boot(d, n=10000, seed=1):
    rnd = random.Random(seed)
    ms = sorted(S.mean(rnd.choices(d, k=len(d))) for _ in range(n))
    return [round(S.mean(d), 2), round(ms[int(0.025 * n)], 2), round(ms[int(0.975 * n) - 1], 2)]

def compare(a, b):
    res = {}
    for k in ("mut_score", "line_cov", "branch_cov", "net_wh"):
        d = [val(a, m, k) - val(b, m, k) for m in mods]
        nz = [x for x in d if abs(x) > 1e-9]
        p = wilcoxon(nz).pvalue if len(nz) > 5 else None
        res[k] = {"mean_ci": boot(d), "wins": sum(x > 0.05 for x in d), "ties": sum(abs(x) <= 0.05 for x in d),
                  "losses": sum(x < -0.05 for x in d), "wilcoxon_p": None if p is None else float(f"{p:.2g}")}
    ea, eb = out["gen"][a]["net_wh"], out["gen"][b]["net_wh"]
    res["energy_change_pct"] = round(100 * (ea - eb) / eb, 1)
    return res

for a in [g for g in R if g.startswith("EcoTG")] + ["LLM-32B"]:
    for b in ["MF", "LLM-32B"] + (["CF"] if "CF" in R else []):
        if a != b:
            out["cmp"][f"{a} vs {b}"] = compare(a, b)
if "CF" in R:
    out["cmp"]["MF vs CF"] = compare("MF", "CF")
for a, b in [("EcoTG-k1", "EcoTG-k0"), ("EcoTG-k2", "EcoTG-k1"), ("EcoTG-k3", "EcoTG-k2"), ("EcoTG-k0", "Pynguin")]:
    out["cmp"][f"{a} vs {b}"] = compare(a, b)

# per complexity band (EcoTG-k1 vs MF)
out["band"] = {}
for b in range(4):
    ms = [m for m in mods if band[m] == b]
    out["band"][b] = {g: {"mut": round(S.mean(val(g, m, "mut_score") for m in ms), 1),
                          "wh": round(S.mean(val(g, m, "net_wh") for m in ms), 2)}
                      for g in ("Pynguin", "LLM-32B", "MF", "EcoTG-k0", "EcoTG-k1") + (("CF",) if "CF" in R else ())}
    ccs = [int(R["MF"][m]["cc"]) for m in ms]
    d = [val("EcoTG-k1", m, "mut_score") - val("MF", m, "mut_score") for m in ms]
    out["band"][b]["cc_range"] = [min(ccs), max(ccs)]
    out["band"][b]["k1_vs_MF"] = {"mean_ci": boot(d), "wins": sum(x > 0.05 for x in d), "ties": sum(abs(x) <= 0.05 for x in d),
                                  "losses": sum(x < -0.05 for x in d)}

# EcoTG run anatomy from the raw log
J = [json.loads(l) for l in open("eco_s1.jsonl") if l.strip()]
assert len(J) == len(mods)
first = [j["rounds"][0] for j in J]
rounds = [r for j in J for r in j["rounds"] if r.get("tokens", 0) > 0]
k1 = [j["rounds"][0] for j in J if j["rounds"][0].get("tokens", 0) > 0]
out["anatomy"] = {
    "base_pynguin_wh": round(S.mean(j["base2_net_wh"] for j in J), 3),
    "base_llm_wh": round(S.mean(j["base1_net_wh"] for j in J), 3),
    "nothing_left_before_round1": sum(r.get("note") == "nothing left" for r in first),
    "round1_called": len(k1),
    "round1_kept": sum(r["kept"] for r in k1),
    "round1_mean_wh_when_called": round(S.mean(r["net_wh"] for r in k1), 3),
    "llm_rounds_total": len(rounds),
    "llm_rounds_kept": sum(r["kept"] for r in rounds),
    "round_wh_total": round(sum(r["net_wh"] for r in rounds), 1),
    "round_wh_failed": round(sum(r["net_wh"] for r in rounds if not r["kept"]), 1),
    "fresh_rounds": sum(r.get("mode") == "fresh" for r in rounds),
    "fresh_kept": sum(r.get("mode") == "fresh" and r["kept"] for r in rounds),
    "repeat_skipped": sum(r.get("note") == "repeat skipped" for j in J for r in j["rounds"]),
    "prompt_too_long": sum(j["prompt_too_long"] > 0 for j in J),
    "survivors_before_round1_mean": round(S.mean(r["survivors"] for r in first), 2),
    "internal_mutants_mean": round(S.mean(j["n_mutants"] for j in J), 2),
}
a = out["anatomy"]
a["round_wh_failed_pct"] = round(100 * a["round_wh_failed"] / a["round_wh_total"], 1)
json.dump(out, open("numbers.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("n_functions", "per_band", "no_cr_mutants")}, indent=0))
for g, v in sorted(out["gen"].items(), key=lambda x: x[1]["net_wh"]):
    print(f"{g:16s} Wh {v['net_wh']:7.3f}  line {v['line_cov']:5.1f}  br {v['branch_cov']:5.1f}  mut {v['mut_score']:5.1f}  tests {v['tests_kept']:5.1f}  s {v['seconds']:6.1f}")
for k, v in out["cmp"].items():
    if " vs MF" in k or k.startswith("LLM"):
        m = v["mut_score"]
        print(f"{k:24s} mut {m['mean_ci']} W/T/L {m['wins']}/{m['ties']}/{m['losses']} p={m['wilcoxon_p']}  "
              f"line {v['line_cov']['mean_ci']} br {v['branch_cov']['mean_ci']}  Wh {v['net_wh']['mean_ci']} ({v['energy_change_pct']}%)")
print(json.dumps(out["anatomy"], indent=0))
print(json.dumps(out["band"], indent=0))

# ---------------------------------------------------------------- added 21 Dec: energy breakdown, first-round split, losses vs MF
def gc(r):
    s = f(r["seconds"])
    return f(r["gpu_wh"]) - f(r["idle_gpu_w"]) * s / 3600, f(r["cpu_wh"]) - f(r["idle_cpu_w"]) * s / 3600
JM = {j["module"]: j for j in J}
eb = {}
for g in ("Pynguin", "LLM-32B", "CF", "MF"):
    xs = [gc(R[g][m]) for m in mods]
    eb[g] = {"gpu": round(S.mean(x[0] for x in xs), 3), "cpu": round(S.mean(x[1] for x in xs), 3),
             "net": out["gen"][g]["net_wh"], "tokens": round(S.mean(val(g, m, "tokens_out") for m in mods)),
             "calls": round(S.mean(val(g, m, "llm_calls") for m in mods), 2)}
r1 = [(JM[m], JM[m]["rounds"][0]) for m in mods]
r1g = [r["gpu_wh"] - j["idle_gpu_w"] * r["seconds"] / 3600 for j, r in r1]
r1c = [r["cpu_wh"] - j["idle_cpu_w"] * r["seconds"] / 3600 for j, r in r1]
eb["EcoTG-1R"] = {"gpu": round(eb["Pynguin"]["gpu"] + eb["LLM-32B"]["gpu"] + S.mean(r1g), 3),
                  "cpu": round(eb["Pynguin"]["cpu"] + eb["LLM-32B"]["cpu"] + S.mean(r1c), 3),
                  "net": out["gen"]["EcoTG-k1"]["net_wh"],
                  "tokens": round(eb["LLM-32B"]["tokens"] + S.mean(r.get("tokens", 0) for j, r in r1)),
                  "calls": round(eb["LLM-32B"]["calls"] + S.mean(r.get("llm_calls", 0) for j, r in r1), 2),
                  "stage_pynguin": out["gen"]["Pynguin"]["net_wh"], "stage_llm_base": out["gen"]["LLM-32B"]["net_wh"],
                  "stage_round1": round(out["gen"]["EcoTG-k1"]["net_wh"] - out["gen"]["EcoTG-k0"]["net_wh"], 3)}
for g in eb:
    eb[g]["gpu_share_pct"] = round(100 * eb[g]["gpu"] / eb[g]["net"], 1)
    if eb[g]["tokens"]:
        eb[g]["wh_per_1k_tokens"] = round(1000 * eb[g]["net"] / eb[g]["tokens"], 2) if g != "EcoTG-1R" else None
called = [r for j, r in r1 if r.get("tokens", 0) > 0]
out["energy_breakdown"] = eb
out["round1"] = {"called": len(called), "kept": sum(r["kept"] for r in called),
                 "wh_total": round(sum(r["net_wh"] for r in called), 1),
                 "wh_failed": round(sum(r["net_wh"] for r in called if not r["kept"]), 1),
                 "analysis_only": sum(r.get("tokens", 0) == 0 for j, r in r1),
                 "analysis_only_mean_wh": round(S.mean(r["net_wh"] for j, r in r1 if r.get("tokens", 0) == 0), 3)}
out["round1"]["wh_failed_pct"] = round(100 * out["round1"]["wh_failed"] / out["round1"]["wh_total"], 1)
d = {m: val("EcoTG-k1", m, "mut_score") - val("MF", m, "mut_score") for m in mods}
loss = [m for m in mods if d[m] < -0.05]
st = collections.Counter("nothing left" if JM[m]["rounds"][0].get("note") == "nothing left" else
                         ("kept" if JM[m]["rounds"][0]["kept"] else "failed") for m in loss)
out["losses_vs_MF"] = {
    "n": len(loss), "mean": round(S.mean(d[m] for m in loss), 2), "median": round(S.median(d[m] for m in loss), 2),
    "worst": round(min(d[m] for m in loss), 1), "under5": sum(-d[m] < 5 for m in loss), "atleast10": sum(-d[m] >= 10 for m in loss),
    "bands": {str(b): sum(band[m] == b for m in loss) for b in range(4)}, "round1": dict(st),
    "mf_kept_feedback": sum(val("MF", m, "feedback_files_kept") > 0 for m in loss),
    "mf_kept_feedback_all": sum(val("MF", m, "feedback_files_kept") > 0 for m in mods),
    "line_diff": round(S.mean(val("EcoTG-k1", m, "line_cov") - val("MF", m, "line_cov") for m in loss), 2),
    "wh_diff": round(S.mean(val("EcoTG-k1", m, "net_wh") - val("MF", m, "net_wh") for m in loss), 2),
    "mut": {g: round(S.mean(val(g, m, "mut_score") for m in loss), 1) for g in ("LLM-32B", "EcoTG-k0", "EcoTG-k1", "EcoTG-k3", "MF")},
    "wh": {g: round(S.mean(val(g, m, "net_wh") for m in loss), 2) for g in ("EcoTG-k1", "EcoTG-k3", "MF")},
    "mf_feedback_rounds": round(S.mean(val("MF", m, "feedback_rounds") for m in loss), 2),
    "mf_feedback_rounds_all": round(S.mean(val("MF", m, "feedback_rounds") for m in mods), 2),
}
json.dump(out, open("numbers.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("energy_breakdown", "round1", "losses_vs_MF")}, indent=1))

# worked example (Section 5.4): one function through each generator
EX = "ult_14240"
out["example"] = {"module": EX, "func": R["MF"][EX]["func"], "cc": int(R["MF"][EX]["cc"]), "f_lines": JM[EX]["f_lines"],
                  "cr_mutants": int(val("MF", EX, "mutants")),
                  "gen": {g: {k: round(val(g, EX, k), 2) for k in ("net_wh", "line_cov", "branch_cov", "mut_score", "killed")}
                          for g in ("Pynguin", "LLM-32B", "EcoTG-k0", "EcoTG-k1", "EcoTG-k3", "CF", "MF")},
                  "rounds": [{k: (round(r[k], 2) if isinstance(r[k], float) else r[k]) for k in
                              ("mode", "survivors", "survivors_after", "n_mutants", "missing_lines", "missing_branches", "tokens", "llm_calls", "net_wh", "kept")}
                             for r in JM[EX]["rounds"]],
                  "mf_feedback_kept": int(val("MF", EX, "feedback_files_kept"))}
json.dump(out, open("numbers.json", "w"), indent=1)
print(json.dumps(out["example"]))

# ---------------------------------------------------------------- added 21 Dec (review round): Holm, non-inferiority, complementarity, baselines
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj
fam = [(k, v["mut_score"]["wilcoxon_p"]) for k, v in out["cmp"].items() if v["mut_score"]["wilcoxon_p"] is not None]
adj = holm([p for _, p in fam])
out["holm"] = {k: float(f"{a:.2g}") for (k, _), a in zip(fam, adj)}
out["holm_n"] = len(fam)
# non-inferiority (margin 3 points): one-sided 95% lower bound of the bootstrap distribution
def lower95(a, b, k="mut_score", n=10000, seed=1):
    d = [val(a, m, k) - val(b, m, k) for m in mods]
    rnd = random.Random(seed)
    ms = sorted(S.mean(rnd.choices(d, k=len(d))) for _ in range(n))
    return round(ms[int(0.05 * n)], 2)
out["noninf"] = {f"{a} vs {b}": lower95(a, b) for a, b in [("EcoTG-k0", "MF"), ("EcoTG-k0", "CF"), ("EcoTG-k1", "MF"), ("EcoTG-k1", "CF")]}
# complementarity: combined base suite vs the better of its two parts
comp = [val("EcoTG-k0", m, "mut_score") - max(val("Pynguin", m, "mut_score"), val("LLM-32B", m, "mut_score")) for m in mods]
out["complementarity"] = {"mean_gain_over_best_part": round(S.mean(comp), 2), "n_gain_gt_0.05": sum(c > 0.05 for c in comp),
                          "n_pynguin_better": sum(val("Pynguin", m, "mut_score") > val("LLM-32B", m, "mut_score") + 0.05 for m in mods),
                          "br_gain_over_best_part": round(S.mean(val("EcoTG-k0", m, "branch_cov") - max(val("Pynguin", m, "branch_cov"), val("LLM-32B", m, "branch_cov")) for m in mods), 2)}
# baselines: follow-up share of energy and failed rounds
fb = {}
for g in ("CF", "MF"):
    rounds = sum(val(g, m, "feedback_rounds") for m in mods); kept = sum(val(g, m, "feedback_files_kept") for m in mods)
    fb[g] = {"followup_share_pct": round(100 * (out["gen"][g]["net_wh"] - out["gen"]["LLM-32B"]["net_wh"]) / out["gen"][g]["net_wh"], 1),
             "rounds": int(rounds), "kept": int(kept), "failed_pct": round(100 * (rounds - kept) / rounds, 1),
             "max_rounds_used": int(max(val(g, m, "feedback_rounds") for m in mods))}
out["baselines"] = fb
# truncation and prompt length, base LLM suite
out["limits"] = {"g4_answers_hit_limit_fns": sum(val("LLM-32B", m, "answers_hit_token_limit") > 0 for m in mods),
                 "g4_prompt_too_long_fns": sum(val("LLM-32B", m, "prompt_too_long") > 0 for m in mods),
                 "fewer_than_20_internal_mutants": sum(JM[m]["n_mutants"] < 20 for m in mods),
                 "internal_mutants_min": min(JM[m]["n_mutants"] for m in mods),
                 "func_share_of_module_median": round(S.median(JM[m]["f_lines"] / JM[m]["f_module_lines"] for m in mods), 3),
                 "func_ge_80pct_of_module": sum(JM[m]["f_lines"] / JM[m]["f_module_lines"] >= 0.8 for m in mods)}
# EcoTG-base vs CF distribution
dd = sorted(val("EcoTG-k0", m, "mut_score") - val("CF", m, "mut_score") for m in mods)
out["k0_vs_cf_dist"] = {"median": round(S.median(dd), 2), "q10": round(dd[11], 1), "q90": round(dd[107], 1), "min": round(dd[0], 1), "max": round(dd[-1], 1),
                        "n_le_-20": sum(x <= -20 for x in dd)}
out["unique_modules"] = len(set(mods))
json.dump(out, open("numbers.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("holm", "noninf", "complementarity", "baselines", "limits", "k0_vs_cf_dist", "unique_modules")}, indent=1))
