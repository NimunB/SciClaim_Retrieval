from pathlib import Path

import pytest

from sciclaim.runs import load_config

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


# Every experiment config in the repo must load and be named after its file
@pytest.mark.parametrize("path", sorted(CONFIG_DIR.glob("*.toml")), ids=lambda p: p.stem)
def test_config_loads(path):
    cfg = load_config(path)
    assert cfg["name"] == path.stem
    assert cfg["split"] == "test"
