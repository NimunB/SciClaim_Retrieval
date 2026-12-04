import copy

from sciclaim import config
from sciclaim.data import download_scifact, load_corpus, preprocess_corpus, verify_scifact
from sciclaim.retrieval.bm25 import BM25Retriever, build_bm25_collection, build_bm25_index
from sciclaim.retrieval.hybrid import HybridRetriever

# Every experiment setting and its default; a config file only lists what it changes
DEFAULT_CONFIG = {
    "name": "adhoc",
    "split": "test",
    "limit": 0,
    "seed": 42,
    "retriever": {"type": "hybrid", "dense_model": config.DENSE_MODEL_NAME, "fusion": "weighted", "alpha": 0.5, "k": 20},
    "rewrite": {"enabled": False, "model": config.REWRITE_MODEL_NAME, "prompt": "detailed"},
    "rerank": {"enabled": False, "model": config.RERANKER_MODEL_NAME},
    "generate": {
        "enabled": False,
        "model": config.GENERATOR_MODEL_NAME,
        "evidence_docs": 3,
        "evidence": "full",
        # Longer than any abstract in the corpus, so by default the model reads each abstract whole
        "evidence_chars": 100000,
        "span_model": "mrm8488/spanbert-finetuned-squadv2",
    },
}


# Overlay a partial config on the defaults, section by section
def merge_config(overrides: dict) -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in overrides.items():
        if key not in cfg:
            raise ValueError(f"Unknown config key: {key}")
        if isinstance(cfg[key], dict):
            unknown = set(value) - set(cfg[key])
            if unknown:
                raise ValueError(f"Unknown keys in [{key}]: {sorted(unknown)}")
            cfg[key].update(value)
        else:
            cfg[key] = value
    return cfg


# Download SciFact if it is missing, and check it matches the expected version
def prepare_data() -> None:
    if config.CORPUS_PATH.exists():
        verify_scifact()
        print("[data] SciFact already present and verified.")
    else:
        download_scifact()


# Build every index that is missing; safe to run repeatedly
def prepare_indexes(dense_model: str = None) -> None:
    from sciclaim.retrieval.dense import build_dense_index, dense_index_exists

    if not config.PROCESSED_DATA_PATH.exists():
        print("[index] Preprocessing corpus")
        preprocess_corpus(config.CORPUS_PATH, config.PROCESSED_DATA_PATH)
    if not config.BM25_COLLECTION_FILE.exists():
        print("[index] Building BM25 collection")
        build_bm25_collection(config.PROCESSED_DATA_PATH, config.BM25_COLLECTION_FILE)
    if not config.BM25_INDEX_DIR.exists():
        print("[index] Building BM25 index")
        build_bm25_index(config.BM25_COLLECTION_DIR, config.BM25_INDEX_DIR)
    # Passing no model skips the dense index, for runs that only use BM25
    if dense_model and not dense_index_exists(dense_model):
        print(f"[index] Building dense index for {dense_model}")
        build_dense_index(config.PROCESSED_DATA_PATH, dense_model)


# The full claim-verification pipeline; every model is loaded once and reused
class ClaimVerifier:
    def __init__(self, cfg: dict = None):
        self.cfg = merge_config(cfg or {})
        retriever, rewrite, rerank, generate = (self.cfg[k] for k in ("retriever", "rewrite", "rerank", "generate"))
        if retriever["type"] not in {"bm25", "dense", "hybrid"}:
            raise ValueError("retriever type must be 'bm25', 'dense' or 'hybrid'")
        if generate["evidence"] not in {"full", "span"}:
            raise ValueError("generate evidence must be 'full' or 'span'")
        self.k = retriever["k"]
        self.corpus = load_corpus(config.PROCESSED_DATA_PATH)

        # Language models load before the embedding models; the reverse order crashed on some Macs
        self.rewriter = None
        if rewrite["enabled"]:
            from sciclaim.rewriting import Rewriter

            # The rewriter loads its model lazily, so fully cached runs never load it
            self.rewriter = Rewriter(rewrite["model"], rewrite["prompt"])
        self.generator = None
        if generate["enabled"]:
            from sciclaim.generation import load_generator_model

            print(f"[load] Generator model: {generate['model']}")
            self.generator = load_generator_model(generate["model"])
        self.span_model = None
        if generate["enabled"] and generate["evidence"] == "span":
            from sciclaim.evidence import load_span_model

            print(f"[load] Evidence span model: {generate['span_model']}")
            self.span_model = load_span_model(generate["span_model"])

        # Only load the retrievers this configuration actually uses
        self.bm25 = BM25Retriever() if retriever["type"] in {"bm25", "hybrid"} else None
        self.dense = None
        if retriever["type"] in {"dense", "hybrid"}:
            from sciclaim.retrieval.dense import DenseRetriever

            print(f"[load] Dense retriever: {retriever['dense_model']}")
            self.dense = DenseRetriever(retriever["dense_model"])
        self.hybrid = None
        if retriever["type"] == "hybrid":
            self.hybrid = HybridRetriever(self.bm25, self.dense, alpha=retriever["alpha"], k_bm25=self.k, k_dense=self.k, fusion=retriever["fusion"])

        self.reranker = None
        if rerank["enabled"]:
            from sciclaim.reranking import load_reranker

            print(f"[load] Reranker: {rerank['model']}")
            self.reranker = load_reranker(rerank["model"])

    # Retrieve (and optionally rewrite and rerank) the documents for one claim
    def search(self, claim: str) -> dict:
        # Without rewriting, both retrievers see the original claim
        rewrite_info = {"claim": claim, "sparse_query": claim, "dense_query": claim, "rewrite_status": "off"}
        if self.rewriter is not None:
            rewrite_info = self.rewriter.rewrite(claim)

        kind = self.cfg["retriever"]["type"]
        if kind == "bm25":
            results = self.bm25.retrieve(rewrite_info["sparse_query"], k=self.k)
        elif kind == "dense":
            results = self.dense.retrieve(rewrite_info["dense_query"], k=self.k)
        else:
            results = self.hybrid.retrieve(rewrite_info["sparse_query"], rewrite_info["dense_query"], k=self.k)

        if self.reranker is not None:
            from sciclaim.reranking import rerank

            # The reranker judges documents against the original claim, not the rewrite
            results = rerank(claim, results, self.corpus, self.reranker, top_n=self.k)
        return {"rewrite": rewrite_info, "results": results}

    # Choose the text of one document that the language model will read as evidence
    def evidence_text(self, claim: str, doc_id: str) -> str:
        gen = self.cfg["generate"]
        raw_text = self.corpus.get(str(doc_id), {}).get("raw_text", "")
        if self.span_model is not None:
            from sciclaim.evidence import extract_evidence

            # Span mode keeps only the sentences around the most relevant passage
            return extract_evidence(claim, raw_text, *self.span_model, fallback_chars=gen["evidence_chars"])
        # Full mode trims long abstracts so the prompt's instructions are never cut off
        return raw_text[: gen["evidence_chars"]]

    # Run the whole pipeline for one claim and return the verdict with its evidence
    def verify(self, claim: str) -> dict:
        from sciclaim.generation import generate_verdict

        if self.generator is None:
            raise RuntimeError("This ClaimVerifier was created with generation disabled")
        searched = self.search(claim)
        # Only the best few documents are shown to the language model as evidence
        top = searched["results"][: self.cfg["generate"]["evidence_docs"]]
        top_docs = [{"doc_id": r["doc_id"], "text": self.evidence_text(claim, r["doc_id"])} for r in top]
        answer = generate_verdict(claim, top_docs, *self.generator)
        return {**answer, "claim": claim, "rewrite": searched["rewrite"], "evidence": top, "evidence_texts": top_docs, "results": searched["results"]}
