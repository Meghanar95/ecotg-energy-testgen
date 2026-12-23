"""EcoTG v5 offline check: combine the Pynguin suite with each EcoTG v4 variant (G4 suite + 0..3 rounds).

No new generation: tests and energies come from existing runs; Cosmic Ray scoring is done afterwards by
evaluate.py. Also builds 'gate' variants: rounds are skipped when the combined Pynguin + G4 suite already
kills every internal mutant and covers the whole target function (rounds' energies are those measured in
the v4 run, which started from the G4 suite alone - an approximation that the real v5 run replaces).

python scripts/hybrid_variants.py --split router
then: python scripts/evaluate.py --split router
"""
import argparse, json, pathlib, shutil, sys, zlib

ROOT = pathlib.Path.home() / "ecotg"
sys.path.insert(0, str(ROOT / "scripts"))
import gen  # noqa: E402  (coverage and internal-mutant helpers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="router")
    ap.add_argument("--model", default="qwen-coder-32b-awq")
    ap.add_argument("--pyn", default="pynguin60")
    ap.add_argument("--rep", type=int, default=0)
    args = ap.parse_args()
    runs = ROOT / "runs" / args.split
    raw = runs / f"ecotg4-{args.model}-raw" / f"rep{args.rep}"
    summary = {}
    for done in sorted(raw.glob("*/done.json")):
        rec = json.loads(done.read_text())
        mod, func, rounds = rec["module"], rec["func"], rec["rounds"]
        pdir = runs / args.pyn / f"rep{args.rep}" / mod
        prec = json.loads((pdir / "done.json").read_text()) if (pdir / "done.json").exists() else {}
        p_wh, p_s = prec.get("net_wh", 0.0), prec.get("seconds", 0.0)
        ptest = pdir / f"test_{mod}.py"

        def build(label, k):
            src = runs / f"ecotg4-{args.model}-k{k}" / f"rep{args.rep}" / mod
            dst = runs / label / f"rep{args.rep}" / mod
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            if ptest.exists():
                shutil.copy(ptest, dst / f"test_{mod}_pyn.py")
            out = json.loads((src / "done.json").read_text())
            out.update(label=label, gen="ecotg5", pyn_net_wh=p_wh,
                       net_wh=out["net_wh"] + p_wh, seconds=out.get("seconds", 0.0) + p_s)
            (dst / "done.json").write_text(json.dumps(out))
            summary.setdefault(label, []).append(out)
            return dst

        for k in range(4):
            build(f"hyb-{args.model}-k{k}", k)
        # gate: state of Pynguin + G4 suite (= hyb k0)
        d0 = runs / f"hyb-{args.model}-k0" / f"rep{args.rep}" / mod
        src = (d0 / f"{mod}.py").read_text()
        files = gen.test_files(d0, mod)
        mutants = gen.sample_mutants(src, func, n=20, seed=zlib.crc32(mod.encode()))
        surv = gen.surviving(d0, mod, files, mutants) if mutants else []
        info = gen.cov_info(d0, mod, files)
        lo, hi = gen.func_range(src, func)
        missing = [x for x in (info or {}).get("missing_lines", list(range(lo, hi + 1))) if lo <= x <= hi]
        done_already = not surv and not missing
        for name, kmax in (("gate-k1", 1), ("gate-k2", 2), ("gate-k3", 3)):
            k = 0 if done_already else min(kmax, len(rounds))
            dst = build(f"hyb-{args.model}-{name}", k)
            meta = json.loads((dst / "done.json").read_text())
            meta.update(gate_skip=done_already, hyb_k0_survivors=len(surv), hyb_k0_missing=len(missing))
            (dst / "done.json").write_text(json.dumps(meta))
    print(f"{'variant':34s} {'n':>4s} {'net Wh':>8s}")
    for label, outs in summary.items():
        print(f"{label:34s} {len(outs):4d} {sum(o['net_wh'] for o in outs) / len(outs):8.3f}")
    skipped = sum(json.loads(p.read_text()).get("gate_skip", False)
                  for p in (runs / f"hyb-{args.model}-gate-k1" / f"rep{args.rep}").glob("*/done.json"))
    print(f"gate: rounds skipped for {skipped} functions (Pynguin + G4 already complete)")


if __name__ == "__main__":
    main()
