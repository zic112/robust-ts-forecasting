"""Audit paired forecast origins and summarize independent training effects."""
import argparse
from collections import defaultdict
import numpy as np
from feedback import ROOT, baseline, run, DATASETS, json, torch
from report import read, pooled, plt
from protocol import WINDOW, SEVERITIES, OUTAGE_STEPS

SCENARIOS = ("clean", "drift", "regime", "outage")
ARMS = ("baseline", "adaptive", "outage")


def collect(path, arm, control):
    digest = run.fingerprint(path/"best.pt")
    if json.loads((path/"evaluation.json").read_text())["checkpoint_sha256"] != digest:
        raise ValueError(path)
    config = torch.load(path/"best.pt", map_location="cpu", weights_only=True)["contract"]
    if config.get("arm","baseline") != arm or config.get("control_sha256",control) != control:
        raise ValueError(path)
    groups, keys = defaultdict(list), set()
    for r in read(path/"origins.csv"):
        scenario, level = r["scenario"], float(r["severity"])
        event, origin = r["event"], int(r["origin"])
        key = scenario, level, event, origin, r["count"]
        if key in keys or r["checkpoint"] != digest:
            raise ValueError((path,key))
        keys.add(key)
        if scenario == "regime" and abs(origin-int(event)) >= WINDOW:
            continue
        groups[scenario,level].append(r)
    expected = {(s,float(v)) for s,levels in zip(SCENARIOS,([0],SEVERITIES,SEVERITIES,OUTAGE_STEPS))
                for v in levels}
    if set(groups) != expected:
        raise ValueError(path)
    return keys, {k:pooled(v) for k,v in groups.items()}


def generate(root, smoke, arms):
    rows = []
    for ds in DATASETS:
        for model in run.MODELS:
            ref = root/"baseline"/ds/model if smoke else baseline(ds,model)
            digest = run.fingerprint(ref/"best.pt")
            keys, base = collect(ref,"baseline",digest)
            for arm in arms:
                current, values = collect(root/arm/ds/model,arm,digest)
                if current != keys:
                    raise ValueError(f"Origins differ for {ds}/{model}/{arm}")
                for k,v in values.items():
                    row = dict(dataset=ds, model=model, arm=arm, scenario=k[0], severity=k[1])
                    for m in ("mae","rmse"):
                        b = base[k][m]
                        if not np.isfinite([b,v[m]]).all() or b <= 0:
                            raise ValueError(row)
                        row["baseline_"+m], row[m] = b,v[m]
                        row[m+"_pct"] = 100*(v[m]/b-1)
                        row[m+"_extra_degradation"] = v["delta_"+m]-base[k]["delta_"+m]
                    rows.append(row)
    out = root/("comparison" if len(arms)==2 else arms[0]+"-comparison")
    out.mkdir(exist_ok=True)
    run.write_csv(out/"paired.csv",rows)
    title = "SMOKE ONLY — pipeline check" if smoke else "Independent training ablations"
    lines = ["# "+title,"","Mean percentage change vs clean-trained baseline. Negative is better.",
             "Each pair has equal weight. Fault averages exclude zero severity. Regime scores pool transition windows.",
             "", "| Training change | Condition | MAE | RMSE | Pairs with lower RMSE |",
             "|---|---|---:|---:|---:|"]
    fig,axes = plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for arm in arms:
        label = "Adaptive normalization" if arm=="adaptive" else "Outage training"
        for j,s in enumerate(SCENARIOS):
            subset = [r for r in rows if r["arm"]==arm and r["scenario"]==s]
            effects = []
            for ds in DATASETS:
                for model in run.MODELS:
                    effects.append(np.mean([[r["mae_pct"],r["rmse_pct"]] for r in subset
                        if r["dataset"]==ds and r["model"]==model and (s=="clean" or r["severity"]>0)],axis=0))
            a,b = np.mean(effects,axis=0)
            lines.append(f"| {label} | {s} | {a:+.2f}% | {b:+.2f}% | {sum(x[1]<0 for x in effects)}/16 |")
            if j:
                levels = sorted({r["severity"] for r in subset})
                for i,m in enumerate(("mae","rmse")):
                    ax = axes[i,j-1]
                    ax.axhline(0,color="0.6",lw=.8)
                    ax.plot(levels,[np.mean([r[m+"_pct"] for r in subset if r["severity"]==x])
                                    for x in levels],marker="o",label=label)
                    ax.set(title=s.capitalize(),ylabel=m.upper()+" change (%)",
                           xlabel="Missing steps" if s=="outage" else "Severity",xticks=levels)
    axes[0,0].legend(fontsize=8)
    fig.suptitle(title+" · relative to baseline at each severity")
    fig.savefig(out/"curves.png",dpi=240)
    lines.extend(["","![Relative robustness curves](curves.png)"])
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    print(out,"verified",len(rows),"paired scores")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--device",choices=["cpu","mps"],default="mps")
    p.add_argument("--arm",choices=ARMS[1:])
    args=p.parse_args()
    generate(ROOT/f"feedback-{'smoke' if args.smoke else 'full'}-{args.device}",
             args.smoke,[args.arm] if args.arm else ARMS[1:])
