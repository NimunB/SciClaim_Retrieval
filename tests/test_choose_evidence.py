import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "choose_evidence.py"


# Load the script as a module so its rule can be tested without any saved runs
def load_script():
    spec = importlib.util.spec_from_file_location("choose_evidence", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Span wins unless another setting is both more accurate and reliably better than it
def test_pick_winner():
    pick = load_script().pick_winner
    assert pick({"cut_1000": 0.50, "uncut": 0.55, "span": 0.60}, {"cut_1000": 0.01, "uncut": 0.01})[0] == "span"
    assert pick({"cut_1000": 0.50, "uncut": 0.63, "span": 0.58}, {"cut_1000": 0.60, "uncut": 0.21})[0] == "span"
    assert pick({"cut_1000": 0.50, "uncut": 0.63, "span": 0.58}, {"cut_1000": 0.60, "uncut": 0.04})[0] == "uncut"
    # A tie for the highest accuracy goes to span
    assert pick({"cut_1000": 0.60, "uncut": 0.60, "span": 0.60}, {"cut_1000": 1.0, "uncut": 1.0})[0] == "span"
