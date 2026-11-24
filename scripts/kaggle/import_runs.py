"""Import the runs of one Kaggle session (D-020): validate with check_runs, then move into results/runs/.

  uvx kaggle kernels output <user>/ecgxai-<session> -p results/kaggle_inbox/<session>
  uv run python scripts/kaggle/import_runs.py --inbox results/kaggle_inbox/<session> --sha <sha>

Every run directory found under the inbox must pass ``check_runs.check`` with git_sha == <sha>, clean, device cuda;
it is then moved to results/runs/<run_id>. An existing run_id is never overwritten (the run is reported and left in
the inbox). Session files (env.json, benchmark.txt, queue_status.json, ABORT.txt) are copied to
results/kaggle/<session>/. Exit code 1 if any run failed validation or clashed.
"""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_runs import check  # noqa: E402

from ecgxai.data import REPO_ROOT  # noqa: E402

SESSION_FILES = ("env.json", "benchmark.txt", "queue_status.json", "ABORT.txt")


def find_runs(inbox: Path) -> list[Path]:
    """Run directories (those holding run.json) under ``inbox``, excluding any _failed/ subtree."""
    return sorted(p.parent for p in inbox.rglob("run.json") if "_failed" not in p.parts)


def import_runs(inbox: Path, sha: str, dest: Path, session_dir: Path) -> tuple[list[str], list[str]]:
    """(imported run_ids, problems)."""
    imported, problems, already = [], [], []
    session_dir.mkdir(parents=True, exist_ok=True)
    for name in SESSION_FILES:
        for f in inbox.rglob(name):
            shutil.copyfile(f, session_dir / name)
    for d in find_runs(inbox):
        if not check(d, expect_sha=sha, expect_device="cuda"):
            problems.append(f"{d.name}: failed validation")
            continue
        target = dest / d.name
        if target.exists():
            if _same_tree(d, target):
                already.append(d.name)  # imported earlier from a previous (cumulative) zip, byte-identical
            else:
                problems.append(f"{d.name}: exists in {dest} with different content, not overwritten")
            continue
        dest.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(target))
        imported.append(d.name)
    import_runs.already = already  # reported by main(); kept out of the return value for compatibility
    return imported, problems


def _same_tree(a: Path, b: Path) -> bool:
    """True when both run directories hold the same relative file names with identical bytes."""
    fa = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    fb = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    return fa == fb and all(
        hashlib.sha256((a / f).read_bytes()).digest() == hashlib.sha256((b / f).read_bytes()).digest() for f in fa
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inbox", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    args = ap.parse_args()
    session = args.inbox.name
    imported, problems = import_runs(
        args.inbox, args.sha, REPO_ROOT / "results" / "runs", REPO_ROOT / "results" / "kaggle" / session
    )
    for r in imported:
        print(f"[import] {r}")
    for r in getattr(import_runs, "already", []):
        print(f"[import] {r} already imported (identical), skipped")
    for p in problems:
        print(f"[import] PROBLEM {p}")
    print(
        f"[import] {len(imported)} imported, {len(getattr(import_runs, 'already', []))} already imported "
        f"(identical), {len(problems)} problems"
    )
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
