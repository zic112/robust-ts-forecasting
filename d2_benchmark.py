"""Register the D2 forecasters in a stock SensorFault-Bench subprocess."""

import argparse
import csv
import json
from pathlib import Path
import runpy
import sys


HPARAMS = {
    "Informer": dict(d_model=32, d_ff=160, n_heads=4, dropout=0.1, label_len=48, factor=3),
    "Autoformer": dict(d_model=32, d_ff=180, n_heads=4, dropout=0.1, label_len=48, factor=3, moving_avg=25),
    "iTransformer": dict(d_model=48, d_ff=128, n_heads=4, dropout=0.1),
    "GAT": dict(d_model=64, d_ff=128, n_heads=4, dropout=0.1),
}
for parameters in HPARAMS.values():
    parameters["lr"] = 0.0005

ENTRYPOINTS = {"train": "run_training.py", "test": "run_testing.py", "analysis": "run_analysis.py"}
INFORMER_TRIALS = {
    "control": {},
    "lower_lr": {"lr": 0.0001},
    "level_residual": {"lr": 0.0001, "level_skip": 12},
}


def register(name, parameters):
    import config_loader
    import models
    import d2_forecasters

    model = getattr(d2_forecasters, name)
    setattr(models, name, model)
    load_hparams = config_loader.load_hparams
    load_scope = config_loader.load_benchmark_scope

    def hparams(*args, **kwargs):
        grid = load_hparams(*args, **kwargs)
        grid[name] = {key: [value] for key, value in parameters.items()}
        return grid

    def scope(*args, **kwargs):
        manifest = load_scope(*args, **kwargs)
        architectures = manifest["architectures"]
        architectures["display_order"].append(name)
        architectures["display_labels"][name] = name
        architectures["roles"]["baseline_only_reference"].append(name)
        architectures["families"][name] = "Graph Attention" if name == "GAT" else "Attention"
        manifest["methods"]["method_architecture_applicability"]["baseline"].append(name)
        return manifest

    config_loader.load_hparams = hparams
    config_loader.load_benchmark_scope = scope
    return model


def inspect(model, accelerator, parameters):
    import torch
    import config_loader
    from models import PatchTST

    artifact = Path("paper_artifact/supplementary_tables/selected_clean_validation_hyperparameters.csv")
    with artifact.open(newline="", encoding="utf-8") as stream:
        paper_row, = (
            row for row in csv.DictReader(stream)
            if (row["training_seed"], row["dataset"], row["model_architecture"])
            == ("42", "ETTh1", "PatchTST")
        )
    task = dict(
        d_input_features=7, d_target_features=7,
        d_seq_in=96, d_seq_out=96, target_indices=list(range(7)),
    )
    patchtst = PatchTST(**task, **json.loads(paper_row["hyperparameters_json"]))
    candidate = model(**task, **parameters)
    if accelerator == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Use ACCELERATOR='cpu' in the notebook.")
    candidate.to(accelerator).train()
    inputs = torch.randn(2, 96, 7, device=accelerator)
    labels = torch.randn_like(inputs)
    output = candidate._shared_step(inputs, labels)
    output["loss"].backward()
    if output["pred"].shape != labels.shape or not torch.isfinite(output["loss"]).item():
        raise RuntimeError("Model forward/backward smoke check failed.")
    if any(p.grad is None or not torch.isfinite(p.grad).all().item() for p in candidate.parameters() if p.requires_grad):
        raise RuntimeError("A trainable parameter has no finite gradient.")
    patch_count = sum(p.numel() for p in patchtst.parameters() if p.requires_grad)
    count = sum(p.numel() for p in candidate.parameters() if p.requires_grad)
    if abs(count / patch_count - 1) > 0.05:
        raise RuntimeError(f"Parameter budget mismatch: {count} vs {patch_count}.")
    print(json.dumps({
        "architecture": model.__name__,
        "trainable_parameters": count,
        "patchtst_trainable_parameters": patch_count,
        "hyperparameters": parameters,
        "accelerator": accelerator,
        "torch": torch.__version__,
        "scenarios": config_loader.load_defaults()["PERTURBATION_SCENARIOS"],
    }))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--informer-trial", choices=INFORMER_TRIALS)
    parser.add_argument("architecture", choices=HPARAMS)
    parser.add_argument("stage", choices=["inspect", *ENTRYPOINTS])
    parser.add_argument("args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    parameters = HPARAMS[options.architecture].copy()
    if options.informer_trial is not None:
        if options.architecture != "Informer":
            parser.error("--informer-trial requires the Informer architecture")
        parameters.update(INFORMER_TRIALS[options.informer_trial])
    # The launcher is stored in the project root. Benchmark imports are resolved
    # from the checkout that the notebook supplies as the subprocess cwd.
    sys.path.insert(0, str(Path.cwd()))
    model = register(options.architecture, parameters)
    if options.stage == "inspect":
        inspect(model, options.args[0] if options.args else "cpu", parameters)
        return
    entry = ENTRYPOINTS[options.stage]
    sys.argv = [entry, *options.args]
    runpy.run_path(entry, run_name="__main__")


if __name__ == "__main__":
    main()
