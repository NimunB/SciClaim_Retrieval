from pathlib import Path

import pytest

from sciclaim.config import split_revision
from sciclaim.runs import load_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


# Every experiment config in the repo must load and be named after its file
@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.toml")), ids=lambda p: p.stem)
def test_config_loads(path):
    cfg = load_config(path)
    assert cfg["name"] == path.stem
    assert cfg["split"] == "test"


# Every experiment must be run by exactly one make target and have a place in the results table
def test_every_config_is_registered():
    import importlib.util
    import re

    root = CONFIG_DIR.parent
    configs = sorted(p.stem for p in CONFIG_DIR.glob("*.toml"))
    # Join continued lines, then read the three run lists out of the Makefile
    makefile = (root / "Makefile").read_text().replace("\\\n", " ")
    listed = [name for group in ("BASELINE", "FINETUNED", "GENERATION") for name in re.search(rf"^{group} = (.*)$", makefile, flags=re.MULTILINE).group(1).split()]
    assert sorted(listed) == configs
    spec = importlib.util.spec_from_file_location("make_results_table", root / "scripts" / "make_results_table.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    assert sorted(table.ORDER) == configs


# The no-reranker verdict run must differ from gen_qwen only in having reranking off
def test_gen_qwen_no_rerank_matches_gen_qwen():
    with_rerank, without = load_config(CONFIG_DIR / "gen_qwen.toml"), load_config(CONFIG_DIR / "gen_qwen_no_rerank.toml")
    assert with_rerank["rerank"]["enabled"] and not without["rerank"]["enabled"]
    for section in ("retriever", "rewrite", "generate"):
        assert with_rerank[section] == without[section]


# A pinned model name splits into the Hub name and its revision; an unpinned one has no revision
def test_split_revision():
    assert split_revision("org/model@abc123") == ("org/model", "abc123")
    assert split_revision("org/model") == ("org/model", None)
    assert split_revision("models/local-model") == ("models/local-model", None)


# Configs under configs/dev/ are for choosing settings, so they must run on the held-out claims and never on the test set
@pytest.mark.parametrize("path", sorted((CONFIG_DIR / "dev").glob("*.toml")), ids=lambda p: p.stem)
def test_dev_config_uses_dev_split(path):
    from sciclaim.runs import run_name

    cfg = load_config(path)
    assert cfg["split"] == "dev"
    # The run folder is marked, so a dev run can never overwrite a test run
    assert run_name(cfg) == f"{path.stem}__dev"


# The pipeline default shows whole abstracts, so any saved run made with the 1000-character cut must say so in its config
def test_verdict_configs_set_evidence_chars():
    from sciclaim.pipeline import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["generate"]["evidence_chars"] >= 100000
    for path in sorted(CONFIG_DIR.glob("gen_*.toml")) + sorted((CONFIG_DIR / "dev").glob("*.toml")):
        assert "evidence_chars" in path.read_text(), path.name
