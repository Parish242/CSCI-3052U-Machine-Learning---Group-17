import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RESULTS = ROOT / "results"
LOG = ROOT / "reproduce.log"

STEPS = [
    ("baselines.py", "Dummy, TF-IDF + LR / NB grid search, question ablation", True),
    ("score_llms.py", "Score saved LLM predictions on the shared test set and CV folds", True),
    ("export_test_predictions.py", "Per-item test predictions of the tuned classical models", True),
    ("paired_bootstrap.py", "95% bootstrap CIs and paired model differences", True),
    ("cluster_bootstrap_check.py", "Same differences, resampling whole Background passages", False),
    ("country_grouped_cv.py", "Robustness: country-grouped vs Background-grouped nested CV", False),
    ("make_results.py", "Main results table and Figures 1-2", True),
    ("error_analysis.py", "Confusion matrices, per-country/subaxis errors, error cases", False),
]

# Result files checked against their committed versions
CHECKED = [
    ("baseline_results.csv", True),
    ("baseline_results_no_question.csv", True),
    ("llm_test_scores.csv", True),
    ("llm_cv_scores.csv", True),
    ("bootstrap_ci.csv", True),
    ("bootstrap_differences.csv", True),
    ("main_table.csv", True),
    ("cluster_bootstrap_check.csv", False),
    ("country_grouped_cv.csv", False),
    ("error_analysis/model_summary.csv", False),
]

TOLERANCE = 1e-6


def check_environment():
    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    pinned = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line:
            name, version = line.split(";")[0].strip().split("==")
            pinned[name.lower()] = version
    try:
        import sklearn
        import pandas
    except ImportError as e:
        sys.exit(f"Missing dependency ({e.name}). Run: pip install -r requirements.txt")
    for name, module in [("scikit-learn", sklearn), ("pandas", pandas)]:
        want = pinned.get(name)
        if want and module.__version__ != want:
            print(f"  Warning: {name} {module.__version__} is installed but {want} is pinned; "
                  "numbers may differ slightly.")


def snapshot(files):
    """Read the committed result files before they are overwritten."""
    import pandas as pd
    saved = {}
    for name in files:
        path = RESULTS / name
        if path.exists():
            saved[name] = pd.read_csv(path, keep_default_na=False)
    return saved


def compare(name, before, after):
    """Return a list of differences between two versions of a result table."""
    import numpy as np
    import pandas as pd
    if list(before.columns) != list(after.columns):
        return [f"columns changed: {list(before.columns)} -> {list(after.columns)}"]
    if len(before) != len(after):
        return [f"row count changed: {len(before)} -> {len(after)}"]
    problems = []
    for col in before.columns:
        a = pd.to_numeric(before[col].replace("", np.nan), errors="coerce")
        b = pd.to_numeric(after[col].replace("", np.nan), errors="coerce")
        numeric = a.notna() & b.notna()
        bad = numeric & ~np.isclose(a, b, rtol=0, atol=TOLERANCE)
        bad |= ~numeric & (before[col].astype(str) != after[col].astype(str))
        for i in np.flatnonzero(bad.to_numpy())[:3]:
            problems.append(f"row {i}, {col}: {before[col].iloc[i]} -> {after[col].iloc[i]}")
    return problems


def run_step(script, verbose, log):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONHASHSEED="0", MPLBACKEND="Agg")
    cmd = [sys.executable, "-u", str(SRC / script)]
    log.write(f"\n{'=' * 70}\n$ python src/{script}\n{'=' * 70}\n")
    log.flush()
    if not verbose:
        return subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        sys.stdout.write("    " + line)
        log.write(line)
    return proc.wait()


def tail(path, n=25):
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join("    " + line for line in lines[-n:])


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate the main results table, figures and analyses.")
    parser.add_argument("--quick", action="store_true",
                        help="only the steps needed for the main table and Figures 1-2")
    parser.add_argument("--verbose", action="store_true",
                        help="stream each script's output to the terminal")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        # The results table contains ± and —, which the Windows default code page can mangle
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    check_environment()
    steps = [s for s in STEPS if s[2] or not args.quick]
    checked = [f for f, quick in CHECKED if quick or not args.quick]
    committed = snapshot(checked)

    print(f"\nRunning {len(steps)} steps ({'quick' if args.quick else 'full'}); "
          f"script output -> {LOG.name}\n")
    start = time.time()
    with open(LOG, "w", encoding="utf-8") as log:
        for i, (script, what, _) in enumerate(steps, 1):
            print(f"[{i}/{len(steps)}] {script:<28} {what}", flush=True)
            t0 = time.time()
            code = run_step(script, args.verbose, log)
            if code != 0:
                log.flush()
                print(f"\nFAILED: src/{script} exited with code {code}. Last lines of {LOG.name}:\n")
                print(tail(LOG))
                sys.exit(code)
            print(f"      done in {time.time() - t0:.0f}s", flush=True)
    minutes, seconds = divmod(time.time() - start, 60)
    print(f"\nAll steps finished in {int(minutes)}m {seconds:.0f}s.")

    print("\nMain results table (results/main_table.md):\n")
    print((RESULTS / "main_table.md").read_text(encoding="utf-8"))
    print("Figures: results/figures/fig1_test_macro_f1.png, results/figures/fig2_question_ablation.png")
    if not args.quick:
        print("Error analysis: results/error_analysis/")

    print(f"\nCheck against the committed results (tolerance {TOLERANCE:g}):")
    regenerated = snapshot(checked)
    mismatches = 0
    for name in checked:
        if name not in committed:
            print(f"  NEW       results/{name} (no committed version to compare)")
            continue
        if name not in regenerated:
            print(f"  MISSING   results/{name} was not regenerated")
            mismatches += 1
            continue
        problems = compare(name, committed[name], regenerated[name])
        if problems:
            mismatches += 1
            print(f"  DIFFERS   results/{name}")
            for p in problems:
                print(f"              {p}")
        else:
            print(f"  MATCHES   results/{name}")

    if mismatches:
        print(f"\n{mismatches} file(s) differ from the committed results. "
              "Check the package versions against requirements.txt.")
        sys.exit(1)
    print("\nAll checked results match the committed versions.")


if __name__ == "__main__":
    main()
