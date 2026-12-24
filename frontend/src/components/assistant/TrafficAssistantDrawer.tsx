import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { Bot, RotateCcw, Send, Sparkles, Square, X } from 'lucide-react';
import { API_BASE_URL, AUTH_TOKEN_KEY, apiClient } from '../../services/api';

interface TrafficAssistantDrawerProps {
  open: boolean;
  onClose: () => void;
  cameraId?: number;
  intersectionId?: number;
}

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  statusText?: string;
  sql?: string;
  rows?: Record<string, unknown>[];
  followups?: string[];
  streaming?: boolean;
}

export function TrafficAssistantDrawer({
  open,
  onClose,
  cameraId,
  intersectionId,
}: TrafficAssistantDrawerProps) {
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [input, setInput] = useState('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    if (open && suggestions.length === 0) {
      apiClient.getAssistantSuggestions().then(setSuggestions).catch(() => {});
    }
    if (open) {
      setTimeout(() => inputRef.current?.focus(), 60);
    }
  }, [open, suggestions.length]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  if (!open) return null;

  const stopStreaming = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setMessages((prev) =>
      prev.map((m) => (m.streaming ? { ...m, streaming: false, statusText: undefined } : m))
    );
  };

  const resetChat = () => {
    stopStreaming();
    setMessages([]);
    setInput('');
    setTimeout(() => inputRef.current?.focus(), 50);
  };

  const sendMessage = async (text: string) => {
    const msg = text.trim();
    if (!msg || isStreaming) return;

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: msg,
    };
    const assistantId = `a-${Date.now() + 1}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      streaming: true,
    };

    const historyPayload = messages
      .filter((m) => m.content.trim().length > 0)
      .slice(-8)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setInput('');
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const token = localStorage.getItem(AUTH_TOKEN_KEY);
      const resp = await fetch(`${API_BASE_URL}/assistant/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          message: msg,
          history: historyPayload,
          filters: {
            camera_id: cameraId ?? null,
            intersection_id: intersectionId ?? null,
          },
        }),
        signal: controller.signal,
      });

      if (!resp.ok || !resp.body) {
        throw new Error(`Assistant error (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\n\n');
        buffer = parts.pop() || '';

        for (const part of parts) {
          const line = part.trim();
          if (!line.startsWith('data:')) continue;
          const jsonStr = line.slice(5).trim();
          if (!jsonStr) continue;
          try {
            const evt = JSON.parse(jsonStr);
            if (evt.type === 'status') {
              setMessages((prev) =>
                prev.map((m) => (m.id === assistantId ? { ...m, statusText: evt.text } : m))
              );
            } else if (evt.type === 'meta') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? { ...m, sql: evt.sql, rows: evt.rows || [] }
                    : m
                )
              );
            } else if (evt.type === 'token') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? { ...m, statusText: undefined, content: m.content + (evt.text || '') }
                    : m
                )
              );
            } else if (evt.type === 'followups') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, followups: evt.items || [] } : m
                )
              );
            } else if (evt.type === 'done') {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId ? { ...m, streaming: false, statusText: undefined } : m
                )
              );
            }
          } catch {
            // ignore malformed SSE chunk
          }
        }
      }
    } catch (err) {
      if ((err as Error).name !== 'AbortError') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? {
                  ...m,
                  streaming: false,
                  statusText: undefined,
                  content:
                    m.content ||
                    'Could not reach the assistant right now. Make sure the backend and Ollama are running.',
                }
              : m
          )
        );
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? { ...m, streaming: false, statusText: undefined } : m))
      );
      setTimeout(() => inputRef.current?.focus(), 40);
    }
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage(input);
    }
  };

  return (
    <div className="fixed inset-0 z-50 bg-black/40 flex justify-end" onClick={onClose}>
      <div
        className="w-full max-w-lg bg-white h-full border-l border-slate-200 shadow-xl flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="h-14 px-4 border-b border-slate-200 flex items-center justify-between shrink-0">
          <div className="flex items-center gap-2">
            <div className="h-7 w-7 rounded bg-blue-600 text-white flex items-center justify-center">
              <Bot className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-semibold text-slate-900">TrafficMind AI Assistant</div>
              <div className="text-[11px] text-slate-500">
                Conversational copilot • Grounded PostgreSQL telemetry
              </div>
            </div>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={resetChat}
              title="New chat"
              className="p-1.5 rounded hover:bg-slate-100 text-slate-500"
            >
              <RotateCcw className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={onClose}
              title="Close"
              className="p-1.5 rounded hover:bg-slate-100 text-slate-500"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {messages.length === 0 && (
            <div className="space-y-2">
              <div className="flex items-center gap-1 text-[11px] font-semibold text-slate-500 uppercase">
                <Sparkles className="h-3 w-3 text-blue-600" />
                <span>Suggested Queries</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {suggestions.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => sendMessage(s)}
                    className="text-left text-xs px-2.5 py-1.5 rounded border border-slate-200 bg-slate-50 hover:bg-blue-50 hover:border-blue-200 text-slate-700 transition-colors"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) => (
            <div
              key={m.id}
              className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}
            >
              {m.role === 'user' ? (
                <div className="max-w-[85%] rounded-lg bg-blue-600 text-white px-3 py-2 text-xs leading-relaxed">
                  {m.content}
                </div>
              ) : (
                <div className="w-full space-y-2">
                  {m.statusText && (
                    <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-blue-50 border border-blue-200 text-[11px] text-blue-700 animate-pulse">
                      {m.statusText}
                    </div>
                  )}

                  {(m.content || m.streaming) && (
                    <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2.5 text-xs text-slate-800 leading-relaxed whitespace-pre-wrap">
                      {m.content}
                      {m.streaming && (
                        <span className="inline-block w-1.5 h-3.5 bg-blue-600 ml-1 align-middle animate-pulse" />
                      )}
                    </div>
                  )}

                  {m.sql && (
                    <details className="rounded border border-slate-200 bg-white text-[11px]">
                      <summary className="cursor-pointer px-2.5 py-1.5 font-medium text-slate-600 hover:text-slate-900">
                        View SQL &amp; Data ({m.rows?.length ?? 0} rows)
                      </summary>
                      <div className="px-2.5 pb-2.5 space-y-2 border-t border-slate-100 pt-2">
                        <pre className="bg-slate-900 text-slate-100 p-2 rounded overflow-x-auto text-[10px]">
                          {m.sql}
                        </pre>
                        {m.rows && m.rows.length > 0 && (
                          <div className="overflow-x-auto max-h-40">
                            <table className="w-full text-left border-collapse text-[10px]">
                              <thead>
                                <tr className="border-b border-slate-200 text-slate-500">
                                  {Object.keys(m.rows[0]).map((col) => (
                                    <th key={col} className="py-1 pr-2 font-medium">
                                      {col}
                                    </th>
                                  ))}
                                </tr>
                              </thead>
                              <tbody>
                                {m.rows.slice(0, 10).map((row, idx) => (
                                  <tr key={idx} className="border-b border-slate-100">
                                    {Object.keys(m.rows![0]).map((col) => (
                                      <td key={col} className="py-1 pr-2 font-mono text-slate-700">
                                        {String(row[col] ?? '—')}
                                      </td>
                                    ))}
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    </details>
                  )}

                  {m.followups && m.followups.length > 0 && !m.streaming && (
                    <div className="flex flex-wrap gap-1.5 pt-0.5">
                      {m.followups.map((f) => (
                        <button
                          key={f}
                          type="button"
                          onClick={() => sendMessage(f)}
                          className="text-[11px] px-2 py-1 rounded border border-slate-200 bg-white hover:bg-blue-50 hover:border-blue-200 text-slate-600 transition-colors"
                        >
                          {f}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          ))}
          <div ref={bottomRef} />
        </div>

        <div className="p-3 border-t border-slate-200 bg-white flex items-end gap-2 shrink-0">
          <textarea
            ref={inputRef}
            rows={1}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about violations, compliance, plates, or cameras..."
            className="flex-1 resize-none border border-slate-200 rounded px-3 py-2 text-xs text-slate-900 focus:outline-none focus:border-blue-500"
          />
          {isStreaming ? (
            <button
              type="button"
              onClick={stopStreaming}
              title="Stop streaming"
              className="px-3 py-2 rounded bg-red-600 hover:bg-red-700 text-white text-xs font-medium flex items-center gap-1"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
            </button>
          ) : (
            <button
              type="button"
              onClick={() => sendMessage(input)}
              disabled={!input.trim()}
              className="px-3 py-2 rounded bg-blue-600 hover:bg-blue-700 disabled:opacity-50 text-white text-xs font-medium flex items-center gap-1"
            >
              <Send className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
