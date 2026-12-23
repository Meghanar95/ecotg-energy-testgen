"""Turn one EcoTG run (up to K residual rounds, each metered) into its stopping-policy variants.

Because every round is metered separately and rounds only ADD test files, a policy that stops earlier is
reproduced exactly by truncating the run: keep the Pynguin suite plus the kept round files up to the stop,
and count Pynguin energy plus the energy of every round actually executed (including the round that
triggered the stop).

python scripts/ecotg_variants.py --split pilot --model qwen-coder-32b-awq
then:  python scripts/evaluate.py --split pilot
"""
import argparse, json, pathlib, re, shutil

ROOT = pathlib.Path.home() / "ecotg"
LAMBDAS = [0.5, 1.0, 2.0]          # internal mutants killed per net Wh needed to continue


MAX_ROUNDS = 3


def policies(rounds):
    """Yield (name, number of rounds executed) for every stopping policy."""
    n = len(rounds)
    yield "k0", 0                            # base suite only (Pynguin, or the plain 32B suite in EcoTG v4)
    for k in range(1, MAX_ROUNDS + 1):       # a run that ended early (nothing left) counts with all its rounds
        yield f"k{k}", min(k, n)
    # stop after the first round that did not help
    used = next((i + 1 for i, r in enumerate(rounds) if not r["kept"]), n)
    yield "stopfail", used
    # EcoTG v3 with lambda: a round that kept tests continues only while its realised kills per Wh >= lambda;
    # a failed residual round falls back once to the fresh-suite round (already in the raw run); a failed fresh
    # round ends the run (the raw run stops there too)
    for lam in LAMBDAS:
        used = n
        for i, r in enumerate(rounds):
            if r["kept"]:
                rate = r["kill_gain"] / r["net_wh"] if r["net_wh"] > 0.05 else 1e9
                if rate < lam:
                    used = i + 1
                    break
            elif r.get("mode", "residual") == "fresh":
                used = i + 1
                break
        yield f"lam{lam:g}", used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--model", default="qwen-coder-32b-awq")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--tag", default="", help="same tag as gen.py --tag (4 = EcoTG v4)")
    args = ap.parse_args()
    raw = ROOT / "runs" / args.split / f"ecotg{args.tag}-{args.model}-raw" / f"rep{args.rep}"
    made = {}
    for done in sorted(raw.glob("*/done.json")):
        rec = json.loads(done.read_text())
        mod, rounds = rec["module"], rec["rounds"]
        if not rounds:
            rounds = []
        for name, used in (policies(rounds) if rounds else [("k1", 0)]):
            label = f"ecotg{args.tag}-{args.model}-{name}"
            dst = ROOT / "runs" / args.split / label / f"rep{args.rep}" / mod
            if dst.exists():
                shutil.rmtree(dst)
            dst.mkdir(parents=True)
            shutil.copy(done.parent / f"{mod}.py", dst)
            for bf in done.parent.glob(f"test_{mod}*.py"):         # base suites (LLM and/or Pynguin), not round files
                if not re.search(r"_e\d+\.py$", bf.name):
                    shutil.copy(bf, dst)
            for r in rounds[:used]:
                f = done.parent / f"test_{mod}_e{r['round']}.py"
                if r["kept"] and f.exists():
                    shutil.copy(f, dst)
            llm = rounds[:used]
            out = {k: v for k, v in rec.items() if k != "rounds"}
            out.update(label=label, gen="ecotg", policy=name, rounds_used=used,
                       rounds_kept=sum(r["kept"] for r in llm),
                       llm_net_wh=sum(r["net_wh"] for r in llm),
                       seconds=rec.get("base_seconds", 0.0) + sum(r["seconds"] for r in llm),
                       net_wh=rec.get("base_net_wh", 0.0) + sum(r["net_wh"] for r in llm),
                       internal_kills=sum(r["kill_gain"] for r in llm if r["kept"]))
            (dst / "done.json").write_text(json.dumps(out))
            made.setdefault(name, []).append(out)
    print(f"{'policy':10s} {'n':>3s} {'rounds used':>11s} {'net Wh':>8s} {'internal kills':>15s}")
    for name, outs in made.items():
        print(f"{name:10s} {len(outs):3d} {sum(o['rounds_used'] for o in outs) / len(outs):11.2f} "
              f"{sum(o['net_wh'] for o in outs) / len(outs):8.3f} {sum(o['internal_kills'] for o in outs):15d}")


if __name__ == "__main__":
    main()
