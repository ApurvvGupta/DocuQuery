"use client";

import React, { useState, useCallback } from "react";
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
} from "lucide-react";

interface Citation {
  page_number: number;
  source_document: string;
  snippet: string;
  relevance_score: number;
}

interface QueryResponse {
  answer: string;
  citations: Citation[];
  query_latency_ms: number;
}

interface QueryHistoryEntry {
  question: string;
  response: QueryResponse;
  timestamp: Date;
}

export default function DocuQueryHome() {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadedDoc, setUploadedDoc] = useState<any>(null);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [queryHistory, setQueryHistory] = useState<QueryHistoryEntry[]>([]);
  const [showHistory, setShowHistory] = useState(false);

  const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

  const handleUpload = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      if (!file) return;

      setUploading(true);
      setError(null);
      const formData = new FormData();
      formData.append("file", file);

      try {
        const res = await fetch(`${API_BASE}/api/documents/upload`, {
          method: "POST",
          body: formData,
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || `Upload failed (HTTP ${res.status})`);
        }

        const data = await res.json();
        setUploadedDoc(data);
        setResponse(null);
        setQueryHistory([]);
      } catch (err: any) {
        setError(err.message || "Upload failed. Please try again.");
        console.error("Upload error", err);
      } finally {
        setUploading(false);
      }
    },
    [file, API_BASE]
  );

  const handleQuery = useCallback(
    async (e: React.FormEvent) => {
      e.preventDefault();
      if (!query.trim()) return;

      setLoading(true);
      setError(null);
      try {
        const res = await fetch(`${API_BASE}/api/documents/query`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: query,
            doc_id: uploadedDoc?.doc_id,
          }),
        });

        if (!res.ok) {
          const errData = await res.json().catch(() => ({}));
          throw new Error(errData.detail || `Query failed (HTTP ${res.status})`);
        }

        const data: QueryResponse = await res.json();
        setResponse(data);
        setQueryHistory((prev) => [
          { question: query, response: data, timestamp: new Date() },
          ...prev,
        ]);
      } catch (err: any) {
        setError(err.message || "Query failed. Please try again.");
        console.error("Query error", err);
      } finally {
        setLoading(false);
      }
    },
    [query, uploadedDoc, API_BASE]
  );

  const handleDelete = useCallback(async () => {
    if (!uploadedDoc?.doc_id) return;

    try {
      const res = await fetch(
        `${API_BASE}/api/documents/${uploadedDoc.doc_id}`,
        { method: "DELETE" }
      );
      if (res.ok) {
        setUploadedDoc(null);
        setResponse(null);
        setFile(null);
        setQueryHistory([]);
      }
    } catch (err) {
      console.error("Delete error", err);
    }
  }, [uploadedDoc, API_BASE]);

  return (
    <main className="min-h-screen bg-slate-50 text-slate-900 p-8">
      <header className="max-w-6xl mx-auto mb-8 border-b pb-4 flex justify-between items-center">
        <div>
          <h1 className="text-3xl font-extrabold text-blue-600 tracking-tight">
            DocuQuery
          </h1>
          <p className="text-sm text-slate-500">
            AI-Powered Document Intelligence & Grounded RAG Platform
          </p>
        </div>
        <div className="flex items-center gap-3">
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
        {/* Document Ingestion Sidebar */}
        <section className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
          <h2 className="text-lg font-semibold flex items-center gap-2 mb-4">
            <UploadCloud className="w-5 h-5 text-blue-500" />
            Ingest Document
          </h2>
          <form onSubmit={handleUpload} className="space-y-4">
            <input
              type="file"
              accept=".pdf,.txt"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="text-xs file:mr-3 file:py-2 file:px-4 file:rounded-md file:border-0 file:text-xs file:font-semibold file:bg-blue-50 file:text-blue-700 hover:file:bg-blue-100 cursor-pointer w-full"
            />
            <button
              type="submit"
              disabled={!file || uploading}
              className="w-full py-2 bg-blue-600 hover:bg-blue-700 text-white font-medium text-xs rounded-lg transition disabled:opacity-50"
            >
              {uploading ? "Extracting & Embedding..." : "Upload & Index Document"}
            </button>
          </form>

          {uploadedDoc && (
            <div className="mt-6 p-4 bg-emerald-50 border border-emerald-200 rounded-lg text-xs space-y-1">
              <div className="font-semibold text-emerald-800 flex items-center justify-between">
                <span className="flex items-center gap-1">
                  <CheckCircle2 className="w-4 h-4" />
                  Indexed: {uploadedDoc.filename}
                </span>
                <button
                  onClick={handleDelete}
                  className="text-red-400 hover:text-red-600 transition"
                  title="Delete document"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <p className="text-slate-600">
                Total Pages:{" "}
                <span className="font-medium">{uploadedDoc.total_pages}</span>
              </p>
              <p className="text-slate-600">
                Semantic Chunks:{" "}
                <span className="font-medium">{uploadedDoc.total_chunks}</span>
              </p>
              <p className="text-slate-500 text-[10px]">
                ID: {uploadedDoc.doc_id}
              </p>
            </div>
          )}
        </section>

        {/* Q&A and Citation Grounding Engine */}
        <section className="md:col-span-2 bg-white p-6 rounded-xl border border-slate-200 shadow-sm flex flex-col justify-between">
          <div>
            <h2 className="text-lg font-semibold flex items-center gap-2 mb-4">
              <BookOpen className="w-5 h-5 text-indigo-500" />
              Grounded Document Q&A
            </h2>

            <form onSubmit={handleQuery} className="flex gap-2 mb-6">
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
                  <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
                    Synthesized Answer
                  </h3>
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
                          <span className="font-bold text-blue-700">
                            Page {cite.page_number}
                          </span>
                          <span className="text-slate-500 text-[10px] ml-2">
                            ({(cite.relevance_score * 100).toFixed(1)}% match)
                          </span>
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
                        {entry.timestamp.toLocaleTimeString()} •{" "}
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
