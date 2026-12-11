export const API_URL = (import.meta as any).env?.VITE_API_URL ?? "http://localhost:8000";

export type Source = { n: number; title: string; heading: string | null; snippet: string; score: number };
export type Done = { latency_ms: number; tokens_in: number; tokens_out: number; cost_usd: number };
export type Doc = { id: string; title: string; chunks: number };

const headers = (key: string) => ({ "X-API-Key": key, "Content-Type": "application/json" });

export async function listDocs(key: string): Promise<Doc[]> {
  const r = await fetch(`${API_URL}/documents`, { headers: headers(key) });
  if (!r.ok) throw new Error(`List failed: ${r.status}`);
  return r.json();
}

export async function uploadDoc(key: string, file: File): Promise<void> {
  const form = new FormData();
  form.append("file", file);
  const r = await fetch(`${API_URL}/documents/upload`, { method: "POST", headers: { "X-API-Key": key }, body: form });
  if (!r.ok) throw new Error(`Upload failed: ${r.status} ${await r.text()}`);
}

/** POST /ask/stream and parse server-sent events from the response body. */
export async function askStream(
  key: string,
  question: string,
  on: { sources: (s: Source[]) => void; token: (t: string) => void; done: (d: Done) => void },
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(`${API_URL}/ask/stream`, {
    method: "POST",
    headers: headers(key),
    body: JSON.stringify({ question }),
    signal,
  });
  if (!r.ok || !r.body) throw new Error(`Ask failed: ${r.status}`);
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const raw = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const event = /^event: (.*)$/m.exec(raw)?.[1];
      const data = JSON.parse(/^data: (.*)$/m.exec(raw)?.[1] ?? "{}");
      if (event === "sources") on.sources(data.sources);
      else if (event === "token") on.token(data.text);
      else if (event === "done") on.done(data);
    }
  }
}
