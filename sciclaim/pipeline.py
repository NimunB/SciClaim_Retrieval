from sciclaim import config
from sciclaim.data import download_scifact, load_corpus, preprocess_corpus, verify_scifact
from sciclaim.retrieval.bm25 import BM25Retriever, build_bm25_collection, build_bm25_index
from sciclaim.retrieval.hybrid import HybridRetriever


# Download SciFact if it is missing, and check it matches the expected version
def prepare_data() -> None:
    if config.CORPUS_PATH.exists():
        verify_scifact()
        print("[data] SciFact already present and verified.")
    else:
        download_scifact()


# Build every index that is missing; safe to run repeatedly
def prepare_indexes(dense_model: str = config.DENSE_MODEL_NAME) -> None:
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
    if not dense_index_exists(dense_model):
        print(f"[index] Building dense index for {dense_model}")
        build_dense_index(config.PROCESSED_DATA_PATH, dense_model)
    print("[index] All indexes ready.")


# The full claim-verification pipeline; every model is loaded once and reused
class ClaimVerifier:
    def __init__(
        self,
        retriever: str = "hybrid",
        rewrite: bool = True,
        rerank: bool = True,
        generate: bool = True,
        alpha: float = 0.5,
        k: int = 20,
        evidence_docs: int = 3,
        dense_model: str = config.DENSE_MODEL_NAME,
    ):
        if retriever not in {"bm25", "dense", "hybrid"}:
            raise ValueError("retriever must be 'bm25', 'dense' or 'hybrid'")
        self.retriever_name = retriever
        self.k = k
        self.evidence_docs = evidence_docs
        self.corpus = load_corpus(config.PROCESSED_DATA_PATH)

        # Language models load before the embedding models; the reverse order crashed on some Macs
        self.rewriter = None
        if rewrite:
            from sciclaim.rewriting import load_rewrite_model

            print(f"[load] Rewrite model: {config.REWRITE_MODEL_NAME}")
            self.rewriter = load_rewrite_model()
        self.generator = None
        if generate:
            from sciclaim.generation import load_generator_model

            print(f"[load] Generator model: {config.GENERATOR_MODEL_NAME}")
            self.generator = load_generator_model()

        # Only load the retrievers this configuration actually uses
        self.bm25 = BM25Retriever() if retriever in {"bm25", "hybrid"} else None
        self.dense = None
        if retriever in {"dense", "hybrid"}:
            from sciclaim.retrieval.dense import DenseRetriever

            print(f"[load] Dense retriever: {dense_model}")
            self.dense = DenseRetriever(dense_model)
        self.hybrid = HybridRetriever(self.bm25, self.dense, alpha=alpha, k_bm25=k, k_dense=k) if retriever == "hybrid" else None

        self.reranker = None
        if rerank:
            from sciclaim.reranking import load_reranker

            print(f"[load] Reranker: {config.RERANKER_MODEL_NAME}")
            self.reranker = load_reranker()

    # Retrieve (and optionally rewrite and rerank) the documents for one claim
    def search(self, claim: str) -> dict:
        # Without rewriting, both retrievers see the original claim
        rewrite_info = {"claim": claim, "sparse_query": claim, "dense_query": claim, "rewrite_status": "off"}
        if self.rewriter is not None:
            from sciclaim.rewriting import rewrite_and_normalize_claim

            rewrite_info = rewrite_and_normalize_claim(claim, *self.rewriter)

        if self.retriever_name == "bm25":
            results = self.bm25.retrieve(rewrite_info["sparse_query"], k=self.k)
        elif self.retriever_name == "dense":
            results = self.dense.retrieve(rewrite_info["dense_query"], k=self.k)
        else:
            results = self.hybrid.retrieve(rewrite_info["sparse_query"], rewrite_info["dense_query"], k=self.k)

        if self.reranker is not None:
            from sciclaim.reranking import rerank

            # The reranker judges documents against the original claim, not the rewrite
            results = rerank(claim, results, self.corpus, self.reranker, top_n=self.k)
        return {"rewrite": rewrite_info, "results": results}

    # Run the whole pipeline for one claim and return the verdict with its evidence
    def verify(self, claim: str) -> dict:
        from sciclaim.generation import generate_verdict

        if self.generator is None:
            raise RuntimeError("This ClaimVerifier was created with generate=False")
        searched = self.search(claim)
        # Only the best few documents are shown to the language model as evidence
        top = searched["results"][: self.evidence_docs]
        top_docs = [{"doc_id": r["doc_id"], "text": self.corpus.get(str(r["doc_id"]), {}).get("raw_text", "")} for r in top]
        answer = generate_verdict(claim, top_docs, *self.generator)
        return {**answer, "claim": claim, "rewrite": searched["rewrite"], "evidence": top, "results": searched["results"]}
