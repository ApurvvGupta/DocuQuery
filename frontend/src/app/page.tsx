"use client";

import React, { useState, useCallback, useEffect } from "react";
import {
  UploadCloud,
  FileText,
  Search,
  BookOpen,
  Clock,
  AlertCircle,
  Trash2,
  History,
  CheckCircle2,
  Database,
  Layers,
  Eye,
  X,
} from "lucide-react";

interface Citation {
  page_number: number;
  source_document: string;
  snippet: string;
  relevance_score: number;
  doc_id?: string | null;
  chunk_id?: string | null;
  section_title?: string | null;
}

interface QueryResponse {
  answer: string;
  citations: Citation[];
  query_latency_ms: number;
  retrieval_mode?: string;
}

interface QueryHistoryEntry {
  question: string;
  scopeLabel: string;
  response: QueryResponse;
  timestamp: Date;
}

interface DocumentSummary {
  doc_id: string;
  filename: string;
  pages: number;
  chunks: number;
  uploaded_at: string;
  content_hash?: string;
  page_numbers?: number[];
}

interface VectorStoreStats {
  collection: string;
  mode: string;
  total_chunks: number;
  total_documents: number;
  heartbeat_ns: number;
}

interface ChunkRecord {
  chunk_id: string;
  doc_id: string;
  page: number;
  chunk_index: number;
  source: string;
  section_title?: string | null;
  text: string;
  word_count: number;
}

export default function DocuQueryHome() {
  const [file, setFile] = useState<File | null>(null);
  const [deduplicate, setDeduplicate] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(null);
  const [stats, setStats] = useState<VectorStoreStats | null>(null);

  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(4);
  const [retrievalMode, setRetrievalMode] = useState<"hybrid" | "dense">("hybrid");
  const [pageMin, setPageMin] = useState("");
  const [pageMax, setPageMax] = useState("");
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [queryHistory, setQueryHistory] = useState<QueryHistoryEntry[]>([]);
  const [showHistory, setShowHistory] = useState(false);

  const [inspectedDoc, setInspectedDoc] = useState<DocumentSummary | null>(null);
  const [inspectedChunks, setInspectedChunks] = useState<ChunkRecord[]>([]);
  const [loadingChunks, setLoadingChunks] = useState(false);

  const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

  const refreshLibrary = useCallback(async () => {
    try {
      const [docsRes, statsRes] = await Promise.all([
        fetch(`${API_BASE}/api/documents/list`),
        fetch(`${API_BASE}/api/documents/stats`),
      ]);
      if (docsRes.ok) {
        const docsData: DocumentSummary[] = await docsRes.json();
        setDocuments(docsData);
      }
      if (statsRes.ok) {
        const statsData: VectorStoreStats = await statsRes.json();
        setStats(statsData);
      }
    } catch (err) {
      console.error("Failed to load ChromaDB document library", err);
    }
  }, [API_BASE]);

  useEffect(() => {
    refreshLibrary();
  }, [refreshLibrary]);

  const handleUpload = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      if (!file) return;

      setUploading(true);
      setError(null);
      const formData = new FormData();
      formData.append("file", file);

      try {
        const res = await fetch(
          `${API_BASE}/api/documents/upload?deduplicate=${deduplicate}`,
          {
            method: "POST",
            body: formData,
          }
        );

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || `Upload failed (HTTP ${res.status})`);
        }

        const data = await res.json();
        setSelectedDocId(data.doc_id);
        setFile(null);
        await refreshLibrary();
      } catch (err: unknown) {
        const message =
          err instanceof Error ? err.message : "Upload failed. Please try again.";
        setError(message);
        console.error("Upload error", err);
      } finally {
        setUploading(false);
      }
    },
    [file, deduplicate, API_BASE, refreshLibrary]
  );

  const handleQuery = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      if (!query.trim()) return;

      const parsedMin = pageMin.trim() ? Number(pageMin) : undefined;
      const parsedMax = pageMax.trim() ? Number(pageMax) : undefined;
      if (
        parsedMin !== undefined &&
        parsedMax !== undefined &&
        parsedMin > parsedMax
      ) {
        setError("Minimum page cannot be greater than maximum page.");
        return;
      }

      setLoading(true);
      setError(null);
      try {
        const res = await fetch(`${API_BASE}/api/documents/query`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: query,
            doc_id: selectedDocId ?? undefined,
            top_k: topK,
            page_min: parsedMin,
            page_max: parsedMax,
            retrieval_mode: retrievalMode,
          }),
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || `Query failed (HTTP ${res.status})`);
        }

        const data: QueryResponse = await res.json();
        setResponse(data);
        const activeDoc = documents.find((d) => d.doc_id === selectedDocId);
        const scopeLabel = activeDoc ? activeDoc.filename : "All Documents";
        setQueryHistory((prev) => [
          { question: query, scopeLabel, response: data, timestamp: new Date() },
          ...prev,
        ]);
      } catch (err: unknown) {
        const message =
          err instanceof Error ? err.message : "Query failed. Please try again.";
        setError(message);
        console.error("Query error", err);
      } finally {
        setLoading(false);
      }
    },
    [query, selectedDocId, topK, retrievalMode, pageMin, pageMax, documents, API_BASE]
  );

  const handleDelete = useCallback(
    async (docId: string) => {
      try {
        const res = await fetch(`${API_BASE}/api/documents/${docId}`, {
          method: "DELETE",
        });
        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || `Delete failed (HTTP ${res.status})`);
        }
        if (selectedDocId === docId) {
          setSelectedDocId(null);
          setResponse(null);
        }
        if (inspectedDoc?.doc_id === docId) {
          setInspectedDoc(null);
          setInspectedChunks([]);
        }
        await refreshLibrary();
      } catch (err: unknown) {
        const message =
          err instanceof Error ? err.message : "Failed to delete document.";
        setError(message);
        console.error("Delete error", err);
      }
    },
    [selectedDocId, inspectedDoc, API_BASE, refreshLibrary]
  );

  const handleInspectChunks = useCallback(
    async (doc: DocumentSummary) => {
      setInspectedDoc(doc);
      setLoadingChunks(true);
      try {
        const res = await fetch(
          `${API_BASE}/api/documents/${doc.doc_id}/chunks?limit=50`
        );
        if (!res.ok) {
          throw new Error(`Failed to fetch chunks (HTTP ${res.status})`);
        }
        const data = await res.json();
        setInspectedChunks(data.chunks || []);
      } catch (err: unknown) {
        const message =
          err instanceof Error ? err.message : "Could not load document chunks.";
        setError(message);
      } finally {
        setLoadingChunks(false);
      }
    },
    [API_BASE]
  );

  const selectedDoc = documents.find((d) => d.doc_id === selectedDocId) || null;

  return (
    <main className="min-h-screen bg-slate-50 text-slate-900 p-8">
      <header className="max-w-6xl mx-auto mb-8 border-b pb-4 flex flex-wrap justify-between items-center gap-4">
        <div>
          <h1 className="text-3xl font-extrabold text-blue-600 tracking-tight">
            DocuQuery
          </h1>
          <p className="text-sm text-slate-500">
            AI-Powered Document Intelligence & Grounded RAG Platform
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          {stats && (
            <span className="px-3 py-1 bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs font-medium rounded-full flex items-center gap-1.5">
              <Database className="w-3.5 h-3.5" />
              ChromaDB ({stats.mode}): {stats.total_documents} docs ·{" "}
              {stats.total_chunks} chunks
            </span>
          )}
          {queryHistory.length > 0 && (
            <button
              onClick={() => setShowHistory(!showHistory)}
              className="px-3 py-1.5 text-xs font-medium text-slate-600 hover:text-slate-800 border border-slate-300 rounded-lg flex items-center gap-1 transition"
            >
              <History className="w-3.5 h-3.5" />
              History ({queryHistory.length})
            </button>
          )}
          <span className="px-3 py-1 bg-blue-100 text-blue-800 text-xs font-semibold rounded-full">
            FastAPI + ChromaDB + Next.js
          </span>
        </div>
      </header>

      {/* Error Banner */}
      {error && (
        <div className="max-w-6xl mx-auto mb-6 p-4 bg-red-50 border border-red-200 rounded-lg flex items-start gap-3">
          <AlertCircle className="w-5 h-5 text-red-500 shrink-0 mt-0.5" />
          <div>
            <p className="text-sm font-medium text-red-800">Error</p>
            <p className="text-sm text-red-600">{error}</p>
          </div>
          <button
            onClick={() => setError(null)}
            className="ml-auto text-red-400 hover:text-red-600 text-lg leading-none"
          >
            ×
          </button>
        </div>
      )}

      <div className="max-w-6xl mx-auto grid grid-cols-1 md:grid-cols-3 gap-8">
        {/* Document Ingestion & ChromaDB Library Sidebar */}
        <section className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm space-y-6">
          <div>
            <h2 className="text-lg font-semibold flex items-center gap-2 mb-4">
              <UploadCloud className="w-5 h-5 text-blue-500" />
              Ingest Document
            </h2>
            <form onSubmit={handleUpload} className="space-y-3">
              <input
                type="file"
                accept=".pdf,.txt,.md,.markdown"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
                className="text-xs file:mr-3 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-xs file:font-semibold file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100 cursor-pointer w-full"
              />
              <p className="text-[11px] text-slate-400">
                Supports PDF, TXT, and section-tracked Markdown (.md)
              </p>
              <label className="flex items-center gap-2 text-xs text-slate-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={deduplicate}
                  onChange={(e) => setDeduplicate(e.target.checked)}
                  className="rounded border-slate-300"
                />
                Skip duplicates already in ChromaDB
              </label>
              <button
                type="submit"
                disabled={!file || uploading}
                className="w-full py-2 bg-blue-600 hover:bg-blue-700 text-white font-medium text-xs rounded-lg transition disabled:opacity-50"
              >
                {uploading ? "Extracting & Embedding..." : "Upload & Index Document"}
              </button>
            </form>
          </div>

          <div className="border-t pt-5">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-indigo-500" />
                Indexed Library ({documents.length})
              </h3>
              <button
                type="button"
                onClick={() => setSelectedDocId(null)}
                className={`text-[11px] px-2 py-0.5 rounded font-medium transition ${
                  selectedDocId === null
                    ? "bg-indigo-100 text-indigo-700"
                    : "text-slate-500 hover:text-slate-700"
                }`}
              >
                Search All
              </button>
            </div>

            {documents.length === 0 ? (
              <p className="text-xs text-slate-400 italic">
                No documents indexed in ChromaDB yet.
              </p>
            ) : (
              <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
                {documents.map((doc) => {
                  const isSelected = selectedDocId === doc.doc_id;
                  return (
                    <div
                      key={doc.doc_id}
                      onClick={() => setSelectedDocId(doc.doc_id)}
                      className={`p-3 rounded-lg border text-xs cursor-pointer transition ${
                        isSelected
                          ? "bg-emerald-50 border-emerald-300"
                          : "bg-slate-50 hover:bg-slate-100 border-slate-200"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-slate-800 flex items-center gap-1.5 truncate">
                          {isSelected ? (
                            <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                          ) : (
                            <FileText className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                          )}
                          <span className="truncate">{doc.filename}</span>
                        </span>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleInspectChunks(doc);
                            }}
                            className="text-slate-400 hover:text-indigo-600 transition"
                            title="Inspect ChromaDB chunks"
                          >
                            <Eye className="w-3.5 h-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDelete(doc.doc_id);
                            }}
                            className="text-slate-400 hover:text-red-600 transition"
                            title="Delete document from ChromaDB"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      </div>
                      <p className="text-slate-500 mt-1">
                        {doc.pages} {doc.pages === 1 ? "page" : "pages"} ·{" "}
                        {doc.chunks} chunks ·{" "}
                        <span className="font-mono text-[10px]">
                          {doc.doc_id}
                        </span>
                      </p>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </section>

        {/* Q&A and Citation Grounding Engine */}
        <section className="md:col-span-2 bg-white p-6 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
              <h2 className="text-lg font-semibold flex items-center gap-2">
                <BookOpen className="w-5 h-5 text-indigo-500" />
                Grounded Document Q&A
              </h2>
              <span className="text-xs px-2.5 py-1 bg-slate-100 text-slate-600 rounded-md">
                Scope:{" "}
                <span className="font-semibold text-slate-800">
                  {selectedDoc ? selectedDoc.filename : "All Indexed Documents"}
                </span>
              </span>
            </div>

            <form onSubmit={handleQuery} className="space-y-3 mb-6">
              <div className="flex gap-2">
                <input
                  type="text"
                  placeholder="Ask questions (e.g. What are the key contract liabilities?)"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  className="flex-1 px-4 py-2 border rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
                />
                <button
                  type="submit"
                  disabled={loading || !query.trim()}
                  className="px-5 py-2 bg-indigo-600 hover:bg-indigo-700 text-white font-medium text-sm rounded-lg transition disabled:opacity-50 flex items-center gap-1"
                >
                  <Search className="w-4 h-4" />{" "}
                  {loading ? "Analyzing..." : "Query"}
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
                <label className="flex items-center gap-1.5">
                  Retrieval:
                  <select
                    value={retrievalMode}
                    onChange={(e) =>
                      setRetrievalMode(e.target.value as "hybrid" | "dense")
                    }
                    className="border rounded px-2 py-1 bg-white text-slate-700"
                  >
                    <option value="hybrid">Hybrid (ChromaDB + BM25 RRF)</option>
                    <option value="dense">Dense Vector Only</option>
                  </select>
                </label>
                <label className="flex items-center gap-1.5">
                  Top-K:
                  <select
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="border rounded px-2 py-1 bg-white text-slate-700"
                  >
                    {[2, 4, 6, 8, 10].map((k) => (
                      <option key={k} value={k}>
                        {k}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex items-center gap-1.5">
                  Page from:
                  <input
                    type="number"
                    min={1}
                    placeholder="Any"
                    value={pageMin}
                    onChange={(e) => setPageMin(e.target.value)}
                    className="w-16 border rounded px-2 py-1 text-slate-700"
                  />
                </label>
                <label className="flex items-center gap-1.5">
                  to:
                  <input
                    type="number"
                    min={1}
                    placeholder="Any"
                    value={pageMax}
                    onChange={(e) => setPageMax(e.target.value)}
                    className="w-16 border rounded px-2 py-1 text-slate-700"
                  />
                </label>
              </div>
            </form>

            {/* Loading Skeleton */}
            {loading && (
              <div className="space-y-3 animate-pulse">
                <div className="h-4 bg-slate-200 rounded w-3/4"></div>
                <div className="h-4 bg-slate-200 rounded w-1/2"></div>
                <div className="h-4 bg-slate-200 rounded w-5/6"></div>
              </div>
            )}

            {response && !loading && (
              <div className="space-y-4">
                <div className="p-4 bg-slate-50 border border-slate-200 rounded-lg">
                  <div className="flex items-center justify-between gap-2 mb-2">
                    <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
                      Synthesized Answer
                    </h3>
                    {response.retrieval_mode && (
                      <span className="text-[10px] px-2 py-0.5 bg-indigo-50 text-indigo-700 border border-indigo-200 rounded-full font-medium uppercase">
                        {response.retrieval_mode}
                      </span>
                    )}
                  </div>
                  <p className="text-slate-800 text-sm leading-relaxed whitespace-pre-wrap">
                    {response.answer}
                  </p>
                  <div className="mt-3 flex items-center gap-2 text-xs text-slate-400">
                    <Clock className="w-3.5 h-3.5" /> Latency:{" "}
                    {response.query_latency_ms.toFixed(1)} ms
                  </div>
                </div>

                {response.citations.length > 0 && (
                  <div>
                    <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
                      Source Page Citations
                    </h3>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                      {response.citations.map((cite, i) => (
                        <div
                          key={i}
                          className="p-3 bg-blue-50/60 border border-blue-200 rounded-md text-xs"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-bold text-blue-700 truncate">
                              {cite.source_document} · Page {cite.page_number}
                              {cite.section_title
                                ? ` · ${cite.section_title}`
                                : ""}
                            </span>
                            <span className="text-slate-500 text-[10px] shrink-0">
                              {(cite.relevance_score * 100).toFixed(1)}% match
                            </span>
                          </div>
                          <p className="text-slate-600 mt-1 italic line-clamp-3">
                            &quot;{cite.snippet}&quot;
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* ChromaDB Chunk Inspector */}
            {inspectedDoc && (
              <div className="mt-6 border-t pt-4">
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-xs font-semibold text-slate-500 uppercase tracking-wider flex items-center gap-1.5">
                    <Database className="w-3.5 h-3.5 text-emerald-600" />
                    ChromaDB Chunks: {inspectedDoc.filename}
                  </h3>
                  <button
                    type="button"
                    onClick={() => {
                      setInspectedDoc(null);
                      setInspectedChunks([]);
                    }}
                    className="text-slate-400 hover:text-slate-600"
                    title="Close chunk inspector"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                {loadingChunks ? (
                  <p className="text-xs text-slate-400">Loading chunks...</p>
                ) : (
                  <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
                    {inspectedChunks.map((chunk) => (
                      <div
                        key={chunk.chunk_id}
                        className="p-3 bg-slate-50 border border-slate-200 rounded-md text-xs"
                      >
                        <div className="flex justify-between text-[10px] text-slate-500 mb-1">
                          <span className="font-semibold text-indigo-700">
                            Page {chunk.page} · Chunk #{chunk.chunk_index}
                            {chunk.section_title
                              ? ` · ${chunk.section_title}`
                              : ""}
                          </span>
                          <span>{chunk.word_count} words</span>
                        </div>
                        <p className="text-slate-700 leading-relaxed">
                          {chunk.text}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Query History Panel */}
            {showHistory && queryHistory.length > 0 && (
              <div className="mt-6 border-t pt-4">
                <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3 flex items-center gap-1">
                  <History className="w-3.5 h-3.5" /> Query History
                </h3>
                <div className="space-y-2 max-h-60 overflow-y-auto">
                  {queryHistory.map((entry, i) => (
                    <button
                      key={i}
                      onClick={() => {
                        setQuery(entry.question);
                        setResponse(entry.response);
                      }}
                      className="w-full text-left p-3 bg-slate-50 hover:bg-slate-100 border border-slate-200 rounded-md text-xs transition"
                    >
                      <p className="font-medium text-slate-700 truncate">
                        {entry.question}
                      </p>
                      <p className="text-slate-400 text-[10px] mt-1">
                        {entry.scopeLabel} • {entry.timestamp.toLocaleTimeString()} •{" "}
                        {entry.response.query_latency_ms.toFixed(0)}ms •{" "}
                        {entry.response.citations.length} citations
                      </p>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      </div>
    </main>
  );
}
