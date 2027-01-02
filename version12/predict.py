"""Fit the model used by Kaggle notebook 12 and create a local prediction CSV."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import ID, fit_diverse_root

RULE = "vote31_shared"


def check_output(frame, template):
    if list(frame.columns) != [ID, "prediction"] or frame.empty:
        raise ValueError("Expected the two competition columns and at least one row.")
    if frame[ID].isna().any() or not frame[ID].is_unique or not frame[ID].equals(template[ID]):
        raise ValueError("The identifiers must match the template in order and be unique.")
    if not np.isfinite(frame["prediction"].to_numpy(dtype=float)).all():
        raise ValueError("Every risk score must be finite.")


def run(root, output):
    if not __debug__:
        raise RuntimeError("Run Python without -O so the model assertions are active.")
    if output.exists():
        raise FileExistsError("Choose a new output path to preserve existing files.")
    sample = pd.read_csv(root / "sample_submission.csv", dtype={ID: str})
    with threadpool_limits(limits=1):
        submission, _ = fit_diverse_root(root, RULE)
    check_output(submission, sample)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output, index=False, mode="x")
    reread = pd.read_csv(output, dtype={ID: str})
    check_output(reread, sample)
    np.testing.assert_allclose(reread.prediction, submission.prediction, rtol=1e-12, atol=1e-12)
    print(f"Verified {len(reread)} predictions in template order. File saved locally.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Authorized competition input directory")
    parser.add_argument("--output", type=Path, default=Path("private/submission.csv"))
    args = parser.parse_args()
    run(args.data, args.output)
