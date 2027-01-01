"""Rebuild public aggregates, report sections and figures in a temporary directory."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .formatting import ROOT

DIAGNOSTICS = ("arc-check", "decode-check", "fixed-decode", "mmlu-check")
GENERATED = Path("tables/mmlu-origins.csv")
PAGES = (*DIAGNOSTICS, "stages", "external", "costs", "rules")
JOBS = (
    "outcomes",
    "publish --complete",
    "publish_checks --complete --fixed",
    "publish_rules",
    "mmlu_publish",
    "figures depth trajectories online depth_gaps decomposition external time_depth "
    "improvements arc_order repeats fixed_gaps",
)


def prepare(source, dest):
    (dest / "tables").mkdir(parents=True)
    for csv in (source / "tables").glob("*.csv"):
        if csv != source / GENERATED:
            shutil.copyfile(csv, dest / "tables" / csv.name)
    for stem in DIAGNOSTICS:
        name = stem + ".md"
        intro, _ = (source / name).read_text().split("\n## 数值结果\n")
        (dest / name).write_text(intro.rstrip() + "\n")


def compare(source, dest, files, exact_images):
    changed = sorted(
        str(p)
        for p in files
        if not (dest / p).is_file()
        or (source / p).read_bytes() != (dest / p).read_bytes()
    )
    if changed:
        raise ValueError(f"Table or report mismatch {changed}")
    ref = {p.name for p in (source / "figures").glob("*.png")}
    plots = {p.name for p in (dest / "figures").glob("*.png")}
    if ref != plots or not ref:
        raise ValueError(f"Figure set mismatch {ref ^ plots}")
    different = sorted(
        name
        for name in plots
        if (source / "figures" / name).read_bytes()
        != (dest / "figures" / name).read_bytes()
    )
    if exact_images and different:
        raise ValueError(f"Image bytes differ {different}")
    return len(files), len(plots), different


def run(exact_images):
    with tempfile.TemporaryDirectory(prefix="ouro-public-") as tmp:
        work = Path(tmp)
        tools = work / "experiments/posttraining"
        tools.mkdir(parents=True)
        for p in Path(__file__).parent.glob("*.py"):
            if not p.name.startswith("test_"):
                shutil.copyfile(p, tools / p.name)
        dest = work / "docs/empirical_study/ouro-pilot"
        prepare(ROOT, dest)
        env = dict(
            os.environ,
            PYTHONPATH=str(work),
            CUDA_VISIBLE_DEVICES="",
            MPLCONFIGDIR=str(work / "mpl"),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        for key in ("PS_ROOT", "PS_DATA", "BASE_MODEL", "HF_HOME"):
            env.pop(key, None)
        for job in JOBS:
            subprocess.run(
                [sys.executable, "-m", *("experiments.posttraining." + job).split()],
                env=env,
                cwd=work,
                check=True,
            )
        files = {Path(stem + ".md") for stem in PAGES} | {GENERATED}
        reports, plots, diff = compare(ROOT, dest, files, exact_images)
        print(
            f"Matched {reports} text outputs. Rebuilt {plots} figures, {plots - len(diff)} byte-identical."
        )
        if diff:
            print("Rendering bytes differ for", ", ".join(diff))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--exact-images", action="store_true", help="Require byte-identical PNG files."
    )
    run(cli.parse_args().exact_images)
