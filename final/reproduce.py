"""Rebuild the published rule chain in a fresh directory and compare by ID."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "final"
STAGES = (
    ("day_consistency36_20261113", "evaluate_exports.py"),
    ("episode_day_followup_20261113", "run.py"),
    ("dual_amount_20261113", "experiment.py"),
    ("main_episode_envelope_20261113", "experiment.py"),
    ("one_hour_research_20261113", "prepare.py"),
    ("one_hour_research_20261113", "evaluate_envelope.py"),
    ("one_hour_research_20261113", "export.py"),
)
SUBMISSION_DIRS = (
    "submission_structural36_day_20261113", "submission_episode_day_followup_20261113",
    "submission_dual_amount_20261113", "submission_main_episode_envelope_20261113",
    "submission_trajectory_20261113",
)
NAMES = (
    "submission_structural36_ready.csv", "submission_full_ready.csv",
    "submission_trajectory_cost_ready.csv",
)
PROBABILITY_FILES = ("oof_abl_G2_offprox_train.csv.gz", "te_abl36_probabilities.csv")


def compare(actual, reference):
    assert list(actual.columns) == list(reference.columns) == ["ID", "is_fraud"]
    assert actual.is_fraud.isin([0, 1]).all() and reference.is_fraud.isin([0, 1]).all()
    left = actual.set_index("ID", verify_integrity=True).is_fraud
    right = reference.set_index("ID", verify_integrity=True).is_fraud
    assert len(left) == len(right) and left.index.difference(right.index).empty
    left = left.reindex(right.index)
    return {
        "rows": len(left), "flagged": int(left.sum()),
        "different_ids": int(left.ne(right).sum()),
        "added": int((left.eq(1) & right.eq(0)).sum()),
        "removed": int((left.eq(0) & right.eq(1)).sum()),
    }


def make_keys(work, exports):
    id_columns = ["first", "last", "dob", "street"]
    frames = {}
    for split in ("Train", "Test"):
        columns = ["ID", "unix_time", *id_columns]
        if split == "Train":
            columns.append("is_fraud")
        frames[split] = pd.read_csv(ROOT / f"fraud{split}.csv", usecols=columns)
    combined = pd.concat(frames, names=["split", "row"])
    combined["pid"] = combined.groupby(id_columns).ngroup()
    combined = combined.rename(columns={"unix_time": "ts"})
    for split, probability_file in zip(frames, PROBABILITY_FILES):
        keys = combined.loc[split, ["ID", "ts", "pid", "is_fraud"]].set_index("ID", verify_integrity=True)
        ids = pd.read_csv(exports / probability_file, usecols=["ID"]).ID
        assert ids.is_unique and len(ids) == len(keys)
        keys = keys.loc[ids].reset_index()
        keys.to_pickle(work / "models/day_consistency36_20261113" / f"{split}_keys.pkl")


def copy_inputs(work, exports):
    for name in ("fraudTrain.csv", "fraudTest.csv"):
        # A copy also works across drives and leaves the original untouched.
        shutil.copyfile(ROOT / name, work / name)
    model_names = {name for name, _ in STAGES} | {"episode_routine_edge_20261113"}
    for name in sorted(model_names):
        dest = work / "models" / name
        dest.mkdir(parents=True)
        for source in (ROOT / "models" / name).glob("*.py"):
            shutil.copyfile(source, dest / source.name)
    for name in SUBMISSION_DIRS:
        (work / "outputs" / name).mkdir(parents=True)
    dest = work / "outputs/submission_structural_episode_20261110/probability_exports"
    dest.mkdir(parents=True)
    for name in PROBABILITY_FILES:
        shutil.copyfile(exports / name, dest / name)
    (work / "structural_model").mkdir()
    shutil.copyfile(FINAL / NAMES[0], work / "structural_model" / NAMES[0])
    make_keys(work, dest)


def apply_with_refitted_probabilities(work, exports, reference):
    # The historical scripts assert the original development scores. To measure
    # refit drift, run the same frozen rules with the original selected branches.
    scripts = work / "models"
    sys.path.insert(0, str(scripts / "one_hour_research_20261113"))
    from prepare import load, env
    from envelope import augment, predictions

    train = load("Train")
    fraud = train[train.export_label.eq(1)]
    test = load("Test")
    _, base, dropped = env["inspect"](test, fraud, [])
    test["flag_half"] = base & ~test.ID.isin(dropped.ID)
    test["y"] = -1
    decisions = predictions(augment(test), "half").set_index("ID", verify_integrity=True)
    raw_test = pd.read_csv(exports / PROBABILITY_FILES[1], float_precision="round_trip")
    structural = raw_test[["ID"]].assign(is_fraud=raw_test.p.ge(.01).astype(int))
    structural_stats = compare(structural, pd.read_csv(FINAL / NAMES[0]))
    result = reference.assign(is_fraud=decisions.loc[reference.ID, "cost_rule"].to_numpy(dtype=int))
    return result, structural_stats


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--work", type=Path, required=True, help="New scratch directory")
    args.add_argument("--refitted-probabilities", type=Path, help="Directory from structural_probabilities.py")
    options = args.parse_args()
    work = options.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    exports = options.refitted_probabilities or FINAL / "probability_exports"
    copy_inputs(work, exports)
    reference = pd.read_csv(FINAL / NAMES[2])
    if options.refitted_probabilities:
        actual, structural_stats = apply_with_refitted_probabilities(work, exports, reference)
        result = work / NAMES[2]
        actual.to_csv(result, index=False)
        summary = {"mode": "refitted", "structural36": structural_stats}
    else:
        for folder, script in STAGES:
            subprocess.run([sys.executable, "-B", str(work / "models" / folder / script)],
                           cwd=work, check=True)
        result = work / "outputs" / SUBMISSION_DIRS[-1] / NAMES[2]
        actual = pd.read_csv(result)
        envelope = work / "outputs" / SUBMISSION_DIRS[-2] / NAMES[1]
        summary = {"mode": "historical_exports",
                   "main_episode_envelope": compare(pd.read_csv(envelope), pd.read_csv(FINAL / NAMES[1]))}
    summary["trajectory"] = compare(actual, reference)
    summary["sha256"] = hashlib.sha256(result.read_bytes()).hexdigest()
    summary["reference_sha256"] = hashlib.sha256((FINAL / NAMES[2]).read_bytes()).hexdigest()
    (work / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not options.refitted_probabilities and any(
        summary[stage]["different_ids"] for stage in ("main_episode_envelope", "trajectory")
    ):
        raise SystemExit("Historical rule replay diverged")


if __name__ == "__main__":
    main()
