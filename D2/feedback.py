"""Run the two independent reviewer ablations against the D2 baseline."""
import argparse
import json
import run
import torch
from protocol import DATASETS, ETT_DATASETS

ROOT = run.D2 / "runs"


def baseline(dataset, name):
    return ROOT / ("baseline" if dataset in ETT_DATASETS else "baseline-extended") / dataset / name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["smoke", "preflight", "run"])
    p.add_argument("--device", choices=["cpu","mps"], default="mps")
    p.add_argument("--arm", choices=["adaptive", "outage"])
    p.add_argument("--dataset", choices=DATASETS, action="append")
    p.add_argument("--model", choices=run.MODELS, action="append")
    args = p.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        p.error("MPS unavailable")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    smoke = args.stage == "smoke"
    root = ROOT / f"feedback-{'smoke' if smoke else 'full'}-{device}"
    root.mkdir(exist_ok=True, parents=True)
    sources = json.loads((run.D2 / "data_sources.json").read_text())
    with run.run_lock(root):
        for ds in args.dataset or DATASETS:
            data = run.load_data(run.PROJECT / "data", ds)
            if data.digest != sources[ds]["sha256"]:
                raise ValueError(ds)
            if args.stage == "preflight":
                run.validate_protocol(data)
            for name in args.model or run.MODELS:
                config = run.contract(data, name, device, smoke)
                if not smoke:
                    ref = baseline(ds,name)
                    saved = torch.load(ref/"best.pt", map_location="cpu", weights_only=True)
                    if not run.compatible(saved["contract"], config):
                        raise ValueError(f"Baseline contract differs for {ds}/{name}: " +
                            str([k for k in config if config[k]!=saved["contract"][k]]))
                    digest = run.fingerprint(ref/"best.pt")
                    if json.loads((ref/"evaluation.json").read_text())["checkpoint_sha256"] != digest:
                        raise ValueError(ref)
                    config["control_sha256"] = digest
                if args.stage == "preflight":
                    run.model_check(data,name,device)
                    print(ds,name,"baseline verified")
                    continue
                for file in ("training_arms.py","interventions.py","feedback.py"):
                    config["code"]["D2/"+file] = run.fingerprint(run.D2/file)
                arms = [args.arm] if args.arm else ["adaptive","outage"]
                for arm in (["baseline"] if smoke else []) + arms:
                    print(ds,name,arm,flush=True)
                    out = root/arm/ds/name
                    settings = dict(config, arm=arm)
                    run.train(data,name,device,out,settings)
                    run.run_evaluation(data,name,device,out,settings,smoke)


if __name__ == "__main__":
    main()
