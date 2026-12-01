"""RAG generation engine enforcing citation grounding by page reference."""

import os
import time
import logging
from typing import List, Dict, Any, Optional
from .vectorstore import ChromaVectorStore
from .embeddings import EmbeddingService
from ..models.schemas import QueryResponse, Citation

logger = logging.getLogger(__name__)


RAG_SYSTEM_PROMPT = """You are DocuQuery, an enterprise document intelligence assistant.
Your job is to answer user queries based EXCLUSIVELY on the provided document excerpts.

STRICT CITATION RULES:
1. Every factual statement must cite its page reference in brackets, for example: "Revenues grew by 14% [Page 4]."
2. If multiple pages support a statement, cite them all: "[Page 2, Page 5]".
3. Do not assume or extrapolate facts not present in the excerpts.
4. If the provided excerpts do not contain the answer, reply: "I cannot find this information in the provided document."
"""


def _format_snippet(text: str, max_len: int = 180) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len].rstrip() + "..."


class RAGService:
    """Orchestrates ChromaDB retrieval and grounded response generation with page citations."""

    def __init__(
        self,
        vectorstore: ChromaVectorStore,
        embedding_service: EmbeddingService,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.1,
        api_key: Optional[str] = None,
    ):
        self.vectorstore = vectorstore
        self.embedding_service = embedding_service
        self.model_name = model_name
        self.temperature = temperature
        self.api_key = os.getenv("OPENAI_API_KEY", "") if api_key is None else api_key
        self.client = None

        if self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            except Exception as e:
                logger.warning("Could not initialize OpenAI LLM client: %s", e)

    def _synthesize_fallback_answer(self, query: str, contexts: List[Dict[str, Any]]) -> str:
        """Build a grounded multi-excerpt summary when an OpenAI LLM key is not configured."""
        top_refs = contexts[:3]
        segments = [
            f"[{ctx['source']} | Page {ctx['page']}] \"{_format_snippet(ctx['text'], 220)}\""
            for ctx in top_refs
        ]
        pages_cited = ", ".join(f"Page {p}" for p in dict.fromkeys(ctx["page"] for ctx in top_refs))
        return (
            f"Based on retrieved ChromaDB passages [{pages_cited}] for '{query}':\n\n"
            + "\n".join(f"• {seg}" for seg in segments)
        )

    def answer_query(
        self,
        query: str,
        doc_id: Optional[str] = None,
        top_k: int = 4,
        doc_ids: Optional[List[str]] = None,
        page_min: Optional[int] = None,
        page_max: Optional[int] = None,
        min_similarity: Optional[float] = None,
        retrieval_mode: str = "hybrid",
    ) -> QueryResponse:
        """Retrieve relevant pages from ChromaDB and synthesize an answer grounded with citations."""
        if retrieval_mode not in {"hybrid", "dense"}:
            raise ValueError(f"Unsupported retrieval_mode '{retrieval_mode}'. Expected 'hybrid' or 'dense'.")

        start_time = time.time()
        query_vec = self.embedding_service.embed_query(query)

        if retrieval_mode == "hybrid":
            contexts = self.vectorstore.hybrid_search(
                query_text=query,
                query_embedding=query_vec,
                top_k=top_k,
                filter_doc_id=doc_id,
                filter_doc_ids=doc_ids,
                page_min=page_min,
                page_max=page_max,
                min_similarity=min_similarity,
            )
        else:
            contexts = self.vectorstore.similarity_search(
                query_vec,
                top_k=top_k,
                filter_doc_id=doc_id,
                filter_doc_ids=doc_ids,
                page_min=page_min,
                page_max=page_max,
                min_similarity=min_similarity,
            )

        if not contexts:
            latency = (time.time() - start_time) * 1000
            return QueryResponse(
                answer="No relevant documents or pages were found matching your query.",
                citations=[],
                query_latency_ms=round(latency, 2),
                retrieval_mode=retrieval_mode,
            )

        context_str = "\n\n---\n\n".join(
            (
                f"[Source: {c['source']} | Page: {c['page']}"
                + (f" | Section: {c['section_title']}" if c.get("section_title") else "")
                + f"]\n{c['text']}"
            )
            for c in contexts
        )
        user_prompt = (
            f"DOCUMENT EXCERPTS:\n{context_str}\n\n"
            f"USER QUESTION:\n{query}\n\n"
            f"ANSWER (with [Page X] citations):"
        )

        answer_text = ""
        if self.client:
            try:
                completion = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": RAG_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=self.temperature,
                )
                answer_text = completion.choices[0].message.content or ""
            except Exception as e:
                logger.error("OpenAI LLM inference error: %s", e)

        if not answer_text:
            answer_text = self._synthesize_fallback_answer(query, contexts)

        citations = [
            Citation(
                page_number=c["page"],
                source_document=c["source"],
                snippet=_format_snippet(c["text"]),
                relevance_score=c["similarity_score"],
                doc_id=c.get("doc_id") or None,
                chunk_id=c.get("chunk_id") or None,
                section_title=c.get("section_title") or None,
            )
            for c in contexts
        ]

        latency = (time.time() - start_time) * 1000
        return QueryResponse(
            answer=answer_text,
            citations=citations,
            query_latency_ms=round(latency, 2),
            retrieval_mode=retrieval_mode,
        )
