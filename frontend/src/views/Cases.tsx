import { useEffect, useState } from "react";
import { type Case, METRICS, type Run, type Score, useApi } from "../api";
import { ErrorBox, fixed, Loading, Status } from "../ui";

function isGood(score: Score): boolean {
  if (score.value === null) return false;
  return METRICS[score.metric].higherIsBetter ? score.value >= 0.5 : score.value < 0.5;
}

function isFailure(item: Case): boolean {
  return item.error !== null || item.scores.some((score) => !isGood(score));
}

export function Cases({ run }: { run: Run }) {
  const { data, error, reload } = useApi<{ cases: Case[] }>(`/api/runs/${run.id}`);
  const [model, setModel] = useState("");
  const [onlyFailures, setOnlyFailures] = useState(false);

  useEffect(() => reload(), [run.status, reload]);

  if (error) return <ErrorBox message={error} retry={reload} />;
  if (!data) return <Loading />;

  const models = Object.keys(run.models);
  const chosen = models.includes(model) ? model : ""; // the other run may not have this model
  const cases = data.cases.filter(
    (item) => (!chosen || item.model === chosen) && (!onlyFailures || isFailure(item)),
  );

  return (
    <>
      <section className="toolbar">
        <label>
          Model
          <select value={chosen} onChange={(e) => setModel(e.target.value)}>
            <option value="">All models</option>
            {models.map((name) => <option key={name}>{name}</option>)}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={onlyFailures} onChange={(e) => setOnlyFailures(e.target.checked)} />
          Only failures
        </label>
        <p className="muted">
          {cases.length} of {data.cases.length} answers. A failure is an error, or any score on the wrong side of 0.5.
        </p>
      </section>
      {cases.length === 0 && <p className="card empty">No answers match.</p>}
      {cases.map((item) => <CaseCard key={`${item.model}/${item.question_id}`} item={item} />)}
    </>
  );
}

function CaseCard({ item }: { item: Case }) {
  return (
    <article className="card">
      <p className="muted">
        {item.question_id} · {item.model} · {item.latency_s === null ? "no answer" : `${fixed(item.latency_s)} s`}
        {item.cached && " · cached"}
      </p>
      <h3>{item.question}</h3>
      {item.error
        ? <p><Status good={false}>Call failed (not scored)</Status> {item.error}</p>
        : <p className="answer">{item.answer}</p>}
      <p><span className="muted">Expected:</span> {item.reference}</p>
      <ul className="scores">
        {item.scores.map((score) => (
          <li key={score.metric}>
            <Status good={isGood(score)}>
              {METRICS[score.metric].label} {score.error ? "error" : fixed(score.value)}
            </Status>
            {(score.error ?? score.reason) && <small className="muted"> {score.error ?? score.reason}</small>}
          </li>
        ))}
      </ul>
      {item.contexts.length > 0 && (
        <details>
          <summary>Retrieved context ({item.contexts.length} chunks)</summary>
          {item.contexts.map((chunk) => (
            <div key={chunk.id} className="chunk">
              <strong>{chunk.id}</strong>
              {item.gold_chunks.includes(chunk.id) && <Status good>holds the answer</Status>}
              <p>{chunk.text}</p>
            </div>
          ))}
          {item.gold_chunks.filter((id) => !item.contexts.some((c) => c.id === id)).map((id) => (
            <p key={id}><Status good={false}>Not retrieved: {id}</Status></p>
          ))}
        </details>
      )}
    </article>
  );
}
