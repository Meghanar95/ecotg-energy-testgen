"""RQ4 design study on the router set: one residual round with 7B and with 32B from each Pynguin suite.
Reproduces the cascade, oracle and success-classifier numbers of Section V-F.  python router_analysis.py probe.jsonl
"""
import json, sys, collections, warnings
import numpy as np

warnings.filterwarnings("ignore")
P = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "probe.jsonl") if l.strip()]
by = collections.defaultdict(dict)
for p in P:
    by[p["module"]]["7B" if "7b" in p["model"] else "32B"] = p
mods = sorted(m for m in by if len(by[m]) == 2)
surv = sum(by[m]["32B"]["survivors"] for m in mods)
kills = lambda m, k: by[m][k]["kill_gain"]
wh = lambda m, k: by[m][k]["net_wh"]
res = {"functions": len(mods), "surviving_internal_mutants": surv}
for k in ("7B", "32B"):
    K = sum(kills(m, k) for m in mods); E = sum(wh(m, k) for m in mods)
    res[f"always_{k}"] = {"killed": K, "pct": round(100 * K / surv, 1), "wh": round(E, 1), "kills_per_wh": round(K / E, 2),
                          "no_usable_tests": sum(by[m][k]["n_tests"] == 0 or by[m][k]["note"] != "" for m in mods)}
K = E = 0
for m in mods:
    E += wh(m, "7B")
    if kills(m, "7B") > 0:
        K += kills(m, "7B")
    else:
        K += kills(m, "32B"); E += wh(m, "32B")
res["cascade_7B_then_32B"] = {"killed": K, "pct": round(100 * K / surv, 1), "wh": round(E, 1), "kills_per_wh": round(K / E, 2)}
K = E = 0
for m in mods:   # oracle: the model with more kills; on a tie, the cheaper one
    k = max(("7B", "32B"), key=lambda k: (kills(m, k), -wh(m, k)))
    K += kills(m, k); E += wh(m, k)
res["oracle"] = {"killed": K, "pct": round(100 * K / surv, 1), "wh": round(E, 1), "kills_per_wh": round(K / E, 2)}

# success classifiers: predict whether a round kills any mutant, from static and coverage features
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
FEAT = ["cc", "f_lines", "f_params", "f_branches", "f_loops", "f_returns", "f_raises", "f_calls", "f_depth",
        "f_str_consts", "f_annotated", "f_regex", "f_module_lines", "n_tests", "func_line_cov", "missing_lines",
        "missing_branches", "survivors", "surv_frac"]
res["n_features"] = len(FEAT)
withsurv = [m for m in mods if by[m]["32B"]["survivors"] > 0]
res["functions_with_survivors"] = len(withsurv)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
for k in ("32B", "7B"):
    X = np.array([[float(by[m][k][f] or 0) for f in FEAT] for m in withsurv])
    y = np.array([int(kills(m, k) > 0) for m in withsurv])
    aucs = {}
    for name, clf in [("logistic", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                      ("random_forest", RandomForestClassifier(n_estimators=300, random_state=42)),
                      ("gradient_boosting", GradientBoostingClassifier(random_state=42))]:
        aucs[name] = round(float(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean()), 2)
    corr = max(abs(np.corrcoef(X[:, i], y)[0, 1]) for i in range(X.shape[1]) if X[:, i].std() > 0)
    res[f"auc_{k}"] = aucs; res[f"max_abs_feature_corr_{k}"] = round(float(corr), 2)
print(json.dumps(res, indent=1))
