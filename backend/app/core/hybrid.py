"""Hybrid retrieval utilities: Okapi BM25 lexical scoring and Reciprocal Rank Fusion (RRF)."""

import math
import re
from collections import Counter
from typing import Dict, List, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    return _TOKEN_RE.findall(text.lower())


def bm25_scores(
    query: str,
    documents: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    """Compute Okapi BM25 relevance scores for a query across candidate documents."""
    n_docs = len(documents)
    if n_docs == 0:
        return []

    query_terms = tokenize(query)
    if not query_terms:
        return [0.0] * n_docs

    tokenized_docs = [tokenize(doc) for doc in documents]
    doc_lens = [len(tokens) for tokens in tokenized_docs]
    avg_dl = sum(doc_lens) / n_docs if n_docs > 0 else 0.0
    if avg_dl == 0.0:
        return [0.0] * n_docs

    doc_freqs: Counter[str] = Counter()
    term_freqs: List[Counter[str]] = []
    for tokens in tokenized_docs:
        counts = Counter(tokens)
        term_freqs.append(counts)
        for term in counts.keys():
            doc_freqs[term] += 1

    scores: List[float] = []
    for doc_len, counts in zip(doc_lens, term_freqs):
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / avg_dl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        scores.append(score)

    return scores


def reciprocal_rank_fusion(
    dense_ids: Sequence[str],
    lexical_ids: Sequence[str],
    rrf_k: int = 60,
    dense_weight: float = 0.6,
    lexical_weight: float = 0.4,
) -> Dict[str, float]:
    """Fuse two ranked chunk ID lists into weighted Reciprocal Rank Fusion scores."""
    fused: Dict[str, float] = {}
    for rank, chunk_id in enumerate(dense_ids, start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + dense_weight / (rrf_k + rank)
    for rank, chunk_id in enumerate(lexical_ids, start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + lexical_weight / (rrf_k + rank)
    return fused
