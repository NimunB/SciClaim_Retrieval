from sciclaim import config
from sciclaim.cli import build_parser, config_from_args
from sciclaim.demo import SNIPPET_CHARS, doc_cards
from sciclaim.pipeline import DEFAULT_CONFIG, merge_config
from sciclaim.runs import load_config


# The config a command would run with, defaults filled in
def resolved(argv: list, base_config=None) -> dict:
    args = build_parser().parse_args(argv)
    return merge_config(config_from_args(args, generate=base_config is not None, base_config=base_config))


# With no config named, verify and the demo run the default experiment's setup
def test_verify_and_demo_default_to_gen_default():
    expected = load_config(config.DEFAULT_PIPELINE_CONFIG)
    assert config.DEFAULT_PIPELINE_CONFIG.name == "gen_default.toml"
    assert expected["generate"]["enabled"] and expected["retriever"]["dense_model"].startswith("nimunb/mpnet-scifact@")
    assert resolved(["verify", "a claim"], config.DEFAULT_PIPELINE_CONFIG) == expected
    assert resolved(["demo"], config.DEFAULT_PIPELINE_CONFIG) == expected


# An option typed on the command line changes that one setting and leaves the rest of the default setup alone
def test_typed_option_overrides_default_setup():
    expected = load_config(config.DEFAULT_PIPELINE_CONFIG)
    cfg = resolved(["demo", "--rerank", "--k", "5"], config.DEFAULT_PIPELINE_CONFIG)
    assert cfg["rerank"]["enabled"] and cfg["retriever"]["k"] == 5
    assert cfg["retriever"]["dense_model"] == expected["retriever"]["dense_model"]
    assert cfg["generate"] == expected["generate"]


# A named config is used as written
def test_named_config_wins():
    cfg = resolved(["verify", "a claim", "--config", str(config.REPO_ROOT / "configs" / "gen_qwen.toml")], config.DEFAULT_PIPELINE_CONFIG)
    assert cfg["name"] == "gen_qwen" and cfg["rerank"]["enabled"]


# Experiments without a config still start from the built-in defaults, not from the default experiment
def test_eval_without_config_uses_builtin_defaults():
    cfg = resolved(["eval"])
    assert {key: cfg[key] for key in ("retriever", "rewrite", "rerank", "generate")} == {key: DEFAULT_CONFIG[key] for key in ("retriever", "rewrite", "rerank", "generate")}
    assert resolved(["eval", "--retriever", "bm25"])["retriever"]["type"] == "bm25"


# A long abstract is folded after the snippet, with the rest inside a details element and escaped
def test_long_abstract_card_expands_without_script():
    text = "a" * SNIPPET_CHARS + "<b>rest</b>"
    html_out = doc_cards([{"doc_id": "1", "score": 0.5}], {"1": {"raw_text": text}})
    assert "<details" in html_out and "&lt;b&gt;rest&lt;/b&gt;" in html_out
    assert "<b>rest" not in html_out and "<script" not in html_out
    # A short abstract needs no expander
    assert "<details" not in doc_cards([{"doc_id": "1", "score": 0.5}], {"1": {"raw_text": "short"}})
