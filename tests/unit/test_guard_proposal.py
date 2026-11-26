"""The proposed narrower bash guard (docs/proposals/guard_bash_narrow.py, not active yet) on example commands."""

import importlib.util

from ecgxai.data import REPO_ROOT

_spec = importlib.util.spec_from_file_location("guard", REPO_ROOT / "docs" / "proposals" / "guard_bash_narrow.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
SCRIPT = "scripts/" + "final" + "_eval.py"
FLAG = "results/" + "FINAL_EVAL" + "_UNLOCKED"


def test_running_the_final_evaluation_is_blocked_before_the_unlock(tmp_path) -> None:
    for cmd in (
        f"python {SCRIPT}",
        f"uv run python {SCRIPT} --device cuda",
        f"cd repo && .venv/bin/python3 {SCRIPT}",
        "make final-eval",
        'make final-eval PY=".venv/bin/python" FINAL_ARGS="--device cuda"',
        f"env PYTHONPATH=src python {SCRIPT}",
    ):
        assert G.verdict(cmd, str(tmp_path)) is not None, cmd
    (tmp_path / "results").mkdir()
    (tmp_path / FLAG).write_text("")
    assert G.verdict(f"uv run python {SCRIPT}", str(tmp_path)) is None  # after the human unlock


def test_reading_editing_and_mentioning_pass(tmp_path) -> None:
    for cmd in (
        f"git diff -- {SCRIPT}",
        f"grep -n device {SCRIPT}",
        f"sed -n 1,20p {SCRIPT}",
        f"python3 - <<'EOF'\np = '{SCRIPT}'\nEOF",
        'git commit -m "M14: make final-eval passes --device"',
        f"test -f {FLAG} && echo unlocked",
        f"ls -l {FLAG}",
    ):
        assert G.verdict(cmd, str(tmp_path)) is None, cmd


def test_creating_or_removing_the_flag_and_rm_data_are_blocked(tmp_path) -> None:
    for cmd in (f"touch {FLAG}", f"rm -f {FLAG}", f"echo x > {FLAG}", f"cp a {FLAG}", "rm -rf data/processed"):
        assert G.verdict(cmd, str(tmp_path)) is not None, cmd
