import re

from sciclaim.config import get_device, split_revision


# Load an extractive question-answering model, which points at a span of text in a passage
def load_span_model(model_name: str = "mrm8488/spanbert-finetuned-squadv2"):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    # A pinned name carries its Hub revision after an "@"
    model_name, revision = split_revision(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name, revision=revision).to(get_device())
    model.eval()
    return tokenizer, model


# Split text into sentences at ., ! or ? followed by a capital letter, digit or bracket
def split_into_sentences(text: str) -> list:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\(\[])", text) if s.strip()]


# Character start and end of each sentence within the text
def sentence_offsets(text: str, sentences: list) -> list:
    offsets, cursor = [], 0
    for sentence in sentences:
        start = text.find(sentence, cursor)
        if start == -1:
            continue
        offsets.append((sentence, start, start + len(sentence)))
        cursor = start + len(sentence)
    return offsets


# The sentence containing a character span, plus `window` sentences on each side
def snippet_around_span(text: str, span_start: int, span_end: int, window: int = 1) -> str:
    offsets = sentence_offsets(text, split_into_sentences(text))
    for i, (_, start, end) in enumerate(offsets):
        if span_start >= start and span_end <= end:
            return " ".join(s for s, _, _ in offsets[max(0, i - window) : i + window + 1]).strip()
    return ""


# Find the span of the passage the model considers most related to the claim
def best_span(claim: str, context: str, tokenizer, model, max_length: int = 512, max_answer_tokens: int = 30) -> tuple:
    import torch

    # The claim plays the role of the question; only the passage is truncated to fit
    encoded = tokenizer(claim, context, return_tensors="pt", truncation="only_second", max_length=max_length, return_offsets_mapping=True)
    offsets = encoded.pop("offset_mapping")[0]
    in_context = torch.tensor([sid == 1 for sid in encoded.sequence_ids(0)])
    with torch.no_grad():
        outputs = model(**{k: v.to(model.device) for k, v in encoded.items()})
    start_logits, end_logits = outputs.start_logits[0].cpu(), outputs.end_logits[0].cpu()

    # Score every (start, end) pair at once, then rule out the pairs that are not allowed
    scores = start_logits[:, None] + end_logits[None, :]
    n = scores.shape[0]
    idx = torch.arange(n)
    length = idx[None, :] - idx[:, None] + 1
    # A valid span lies inside the passage, does not end before it starts, and is short
    allowed = in_context[:, None] & in_context[None, :] & (length >= 1) & (length <= max_answer_tokens)
    if not allowed.any():
        return -1, -1
    scores = scores.masked_fill(~allowed, float("-inf"))
    best = int(torch.argmax(scores))
    start_token, end_token = best // n, best % n
    return int(offsets[start_token][0]), int(offsets[end_token][1])


# Reduce a document to the sentences around its most claim-relevant span
def extract_evidence(claim: str, text: str, tokenizer, model, window: int = 1, max_context_chars: int = 4000, fallback_chars: int = 1000) -> str:
    context = (text or "").strip()[:max_context_chars]
    claim = (claim or "").strip()
    if not context or not claim:
        return context[:fallback_chars]
    # Sentence offsets are computed on whitespace-normalised text, so normalise first
    context = re.sub(r"\s+", " ", context)
    start_char, end_char = best_span(claim, context, tokenizer, model)
    if start_char < 0 or end_char <= start_char:
        return context[:fallback_chars]
    # Prefer the surrounding sentences, then the span itself, then the start of the document
    return snippet_around_span(context, start_char, end_char, window) or context[start_char:end_char].strip() or context[:fallback_chars]
