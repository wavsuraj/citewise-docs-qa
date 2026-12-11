import { useEffect, useRef, useState } from "react";
import { askStream, Doc, Done, listDocs, Source, uploadDoc } from "./api";

type Turn = { question: string; answer: string; sources: Source[]; stats?: Done; error?: string };

export default function App() {
  const [apiKey, setApiKey] = useState(() => {
    try { return localStorage.getItem("gr_key") ?? ""; } catch { return ""; }
  });
  const [docs, setDocs] = useState<Doc[]>([]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    try { localStorage.setItem("gr_key", apiKey); } catch { /* storage unavailable */ }
    if (apiKey) listDocs(apiKey).then(setDocs).catch((e) => setStatus(String(e)));
  }, [apiKey]);

  const update = (i: number, f: (t: Turn) => Turn) => setTurns((ts) => ts.map((t, j) => (j === i ? f(t) : t)));

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    if (!question.trim() || busy) return;
    const i = turns.length;
    setTurns((ts) => [...ts, { question, answer: "", sources: [] }]);
    setQuestion("");
    setBusy(true);
    abort.current = new AbortController();
    try {
      await askStream(apiKey, question, {
        sources: (s) => update(i, (t) => ({ ...t, sources: s })),
        token: (tok) => update(i, (t) => ({ ...t, answer: t.answer + tok })),
        done: (d) => update(i, (t) => ({ ...t, stats: d })),
      }, abort.current.signal);
    } catch (err) {
      update(i, (t) => ({ ...t, error: String(err) }));
    } finally {
      setBusy(false);
    }
  }

  async function onUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setStatus(`Uploading ${file.name}…`);
    try {
      await uploadDoc(apiKey, file);
      setDocs(await listDocs(apiKey));
      setStatus(`Added ${file.name}`);
    } catch (err) {
      setStatus(String(err));
    }
    e.target.value = "";
  }

  return (
    <div className="layout">
      <aside>
        <h1>GroundedRAG</h1>
        <label>
          API key
          <input type="password" value={apiKey} onChange={(e) => setApiKey(e.target.value)} placeholder="gr_…" />
        </label>
        <label className="upload">
          Add document (.md, .txt, .pdf)
          <input type="file" accept=".md,.txt,.pdf" onChange={onUpload} disabled={!apiKey} />
        </label>
        <p className="status">{status}</p>
        <h2>Documents</h2>
        <ul>
          {docs.map((d) => (
            <li key={d.id}>{d.title} <span className="muted">{d.chunks} chunks</span></li>
          ))}
          {!docs.length && <li className="muted">None yet</li>}
        </ul>
      </aside>
      <main>
        <div className="turns">
          {turns.map((t, i) => (
            <section key={i} className="turn">
              <p className="q">{t.question}</p>
              <p className="a">{t.answer || (busy && i === turns.length - 1 ? "…" : "")}</p>
              {t.error && <p className="error">{t.error}</p>}
              {t.sources.length > 0 && (
                <ol className="sources">
                  {t.sources.map((s) => (
                    <li key={s.n} title={s.snippet}>
                      <strong>[{s.n}]</strong> {s.title}{s.heading ? ` › ${s.heading}` : ""}
                    </li>
                  ))}
                </ol>
              )}
              {t.stats && (
                <p className="muted">
                  {t.stats.latency_ms} ms · {t.stats.tokens_in + t.stats.tokens_out} tokens · ${t.stats.cost_usd.toFixed(5)}
                </p>
              )}
            </section>
          ))}
        </div>
        <form onSubmit={ask}>
          <input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Ask about your documents" disabled={!apiKey} />
          {busy ? (
            <button type="button" onClick={() => abort.current?.abort()}>Stop</button>
          ) : (
            <button type="submit" disabled={!apiKey || !question.trim()}>Ask</button>
          )}
        </form>
      </main>
    </div>
  );
}
