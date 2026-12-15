"""Explicit opt-in reproduction. All generated files stay under artifacts/."""

import argparse

from core import SETS, validate_files


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SETS)
    parser.add_argument(
        "--train", action="store_true", help="Run 24 CUDA fits for this dataset"
    )
    parser.add_argument(
        "--noise", action="store_true", help="Also replay the inference perturbations"
    )
    args = parser.parse_args()
    ds = args.dataset
    validate_files(ds)
    if not args.train:
        print("All three inputs matched. Use --train explicitly to launch fitting.")
        return
    from calibration import choose
    from evaluate3 import run as evaluate
    from mmgf import run as mmgf
    from threadpoolctl import threadpool_limits
    from worker import training

    with threadpool_limits(limits=2):
        for kind in [
            "mgcl",
            "lightgcn",
            "freedom",
            "trust",
            "hard",
            "safe_hard",
            "adapt",
            "adapt_hard",
        ]:
            if kind == "adapt":
                choose(ds)
            for seed in (42, 43, 44):
                training(ds, f"{kind}_{seed}", dict(kind=kind, seed=seed))
        evaluate(ds, "main")
        mmgf(ds)
        if args.noise:
            evaluate(ds, "noise")


if __name__ == "__main__":
    run()
