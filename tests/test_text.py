import pytest

from sciclaim.data import build_full_text, make_bm25_text, make_raw_text, normalize_bm25_query, normalize_dense_query, split_train_dev
from sciclaim.evidence import snippet_around_span, split_into_sentences
from sciclaim.generation import build_generation_messages, extract_section, extract_verdict
from sciclaim.rewriting import PROMPTS, build_rewrite_messages, extract_json_multi_block
from sciclaim.runs import cited_numbers, dump_config, percentile
from sciclaim.pipeline import DEFAULT_CONFIG, merge_config


def test_build_full_text():
    assert build_full_text("Title.. ", "Body") == "Title. Body"
    assert build_full_text("", "Body") == "Body"
    assert build_full_text("Title", "") == "Title"


def test_text_cleaning():
    assert make_raw_text("a\tb\n\nc") == "a b c"
    assert make_bm25_text("Vitamin–D  Levels") == "vitamin-d levels"
    assert normalize_bm25_query("  Vitamin D  ") == "vitamin d"
    # Dense queries keep their case
    assert normalize_dense_query("Vitamin\x00 D") == "Vitamin D"


# The split must be the same on every machine and never overlap
def test_split_is_stable():
    qrels = {str(i): {"d"} for i in range(100)}
    fit, dev = split_train_dev(qrels)
    assert (len(fit), len(dev)) == (80, 20)
    assert not set(fit) & set(dev)
    assert split_train_dev(qrels) == (fit, dev)


def test_extract_verdict():
    assert extract_verdict("Verdict: SUPPORTS\nReasoning: ...") == "SUPPORTS"
    assert extract_verdict("verdict:  not enough info") == "NOT_ENOUGH_INFO"
    assert extract_verdict("I think it is true") == "UNKNOWN"
    # Bold labels and underscores are common in model output and must still parse
    assert extract_verdict("Verdict: **REFUTES**") == "REFUTES"
    assert extract_verdict("Verdict: NOT_ENOUGH_INFO") == "NOT_ENOUGH_INFO"


def test_extract_section():
    out = "Verdict: REFUTES\nEvidence Summary:\n[1] One.\n[2] Two.\nReasoning:\nBecause [1].\nCounter Evidence:\n[2] disagrees."
    assert extract_section(out, "Reasoning") == "Because [1]."
    assert extract_section(out, "Counter Evidence") == "[2] disagrees."
    assert extract_section(out, "Missing") == ""


def test_generation_prompt_numbers_evidence():
    messages = build_generation_messages("A claim.", [{"text": "first"}, {"text": "second"}])
    assert messages[0]["role"] == "system"
    assert "[1] first\n[2] second" in messages[1]["content"]


# Model replies are messy; each of these shapes must still yield both queries
@pytest.mark.parametrize(
    "text",
    [
        '{"sparse_query": "a b", "dense_query": "A b."}',
        'Here you go: {"sparse_query": "a b", "dense_query": "A b."} Hope that helps.',
        '{"sparse_query": "a b", "dense_query": "A b."',
        '{"sparse_query": "a b"} {"dense_query": "A b."}',
        "{'sparse_query': 'a b', 'dense_query': 'A b.'}",
    ],
)
def test_rewrite_parser(text):
    assert extract_json_multi_block(text) == {"sparse_query": "a b", "dense_query": "A b."}


def test_rewrite_parser_rejects_garbage():
    with pytest.raises(ValueError):
        extract_json_multi_block("no json here")


# Every prompt must accept a claim and end with it
def test_rewrite_prompts_format():
    for name in PROMPTS:
        messages = build_rewrite_messages("Aspirin prevents stroke.", name)
        assert "Aspirin prevents stroke." in messages[-1]["content"]
        assert "{claim}" not in messages[-1]["content"]


def test_sentence_snippet():
    text = "First one. Second has 12.5% in it. Third one. Fourth one."
    assert len(split_into_sentences(text)) == 4
    start = text.index("12.5%")
    assert snippet_around_span(text, start, start + 5) == "First one. Second has 12.5% in it. Third one."


def test_cited_numbers():
    assert cited_numbers("See [1] and [3], also [1].") == [1, 3]
    assert cited_numbers("") == []


def test_percentile():
    assert percentile([3, 1, 2], 50) == 2
    assert percentile([], 95) == 0.0


# Unknown settings are almost always typos, so they must be rejected
def test_merge_config():
    cfg = merge_config({"retriever": {"type": "bm25"}})
    assert cfg["retriever"]["type"] == "bm25"
    assert cfg["retriever"]["k"] == DEFAULT_CONFIG["retriever"]["k"]
    assert DEFAULT_CONFIG["retriever"]["type"] == "hybrid"
    with pytest.raises(ValueError):
        merge_config({"retriever": {"typo": 1}})
    with pytest.raises(ValueError):
        merge_config({"nonsense": 1})


# A saved config must read back as the same settings
def test_config_round_trip():
    import tomllib

    cfg = merge_config({"name": "x", "rerank": {"enabled": True}})
    assert merge_config(tomllib.loads(dump_config(cfg))) == cfg
