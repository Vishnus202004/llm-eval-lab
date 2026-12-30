import { useEffect, useState } from "react";
import { type Run, useApi } from "./api";
import { ErrorBox, Loading } from "./ui";
import { Cases } from "./views/Cases";
import { Compare } from "./views/Compare";
import { NewRun } from "./views/NewRun";
import { Overview } from "./views/Overview";

const VIEWS = ["Overview", "Cases", "Compare", "New run"] as const;
type View = (typeof VIEWS)[number];

export function App() {
  const [view, setView] = useState<View>("Overview");
  const [selected, setSelected] = useState<string | null>(null);
  const { data: runs, error, reload } = useApi<Run[]>("/api/runs");
  const running = runs?.some((run) => run.status === "running") ?? false;

  useEffect(() => {
    if (!running) return;
    const timer = setInterval(reload, 2000);
    return () => clearInterval(timer);
  }, [running, reload]);

  const run = runs?.find((r) => r.id === selected) ?? runs?.[0] ?? null;

  function openRun(id: string) {
    setSelected(id);
    setView("Overview");
    reload();
  }

  return (
    <>
      <header>
        <h1>LLM Eval Lab</h1>
        <nav aria-label="Views">
          {VIEWS.map((name) => (
            <button key={name} aria-current={name === view ? "page" : undefined} onClick={() => setView(name)}>
              {name}
            </button>
          ))}
        </nav>
      </header>
      <main>
        {error && <ErrorBox message={error} retry={reload} />}
        {!error && !runs && <Loading />}
        {runs && view === "New run" && <NewRun onStarted={openRun} />}
        {runs && view !== "New run" && !run && (
          <section className="card empty">
            <h2>No runs yet</h2>
            <p>Start one here, or with <code>evallab run</code> in a terminal.</p>
            <button className="primary" onClick={() => setView("New run")}>Start a run</button>
          </section>
        )}
        {runs && run && view === "Compare" && <Compare runs={runs} current={run} />}
        {runs && run && (view === "Overview" || view === "Cases") && (
          <>
            <RunPicker runs={runs} run={run} onChange={setSelected} />
            {view === "Overview" ? <Overview run={run} /> : <Cases run={run} />}
          </>
        )}
      </main>
    </>
  );
}

function RunPicker({ runs, run, onChange }: { runs: Run[]; run: Run; onChange: (id: string) => void }) {
  return (
    <section className="toolbar">
      <label>
        Run
        <select value={run.id} onChange={(e) => onChange(e.target.value)}>
          {runs.map((r) => <option key={r.id} value={r.id}>{runLabel(r)}</option>)}
        </select>
      </label>
      <p className="muted">
        {new Date(run.created_at).toLocaleString()} · judge {run.judge_id} · {run.status}
      </p>
      {run.is_demo && (
        <p className="notice"><strong>Demo data.</strong> Mock models made these numbers. They say nothing about real models.</p>
      )}
      {run.status === "running" && <p className="notice">This run is still going. The page updates by itself.</p>}
      {run.status === "incomplete" && (
        <p className="notice">Some calls failed. Start the same run again to continue: finished calls are cached.</p>
      )}
      {run.status === "failed" && <p className="notice">This run was stopped before it finished.</p>}
    </section>
  );
}

export function runLabel(run: Run): string {
  const extra = run.is_baseline ? " (baseline)" : "";
  return `${run.id} · ${run.dataset} · ${run.prompt} · ${Object.keys(run.models).join(", ")}${extra}`;
}
