import { useState } from "react";
import { runLabel } from "../App";
import { type CompareResult, type CompareRow, METRICS, type Run, useApi } from "../api";
import { ErrorBox, fixed, Loading, Status } from "../ui";

function change(row: CompareRow): string {
  if (row.worsening === null) return "–";
  const size = Math.abs(row.worsening) * 100;
  if (size < 0.05) return "no change";
  const unit = row.kind === "absolute" ? " points" : "%";
  return `${row.worsening > 0 ? "worse" : "better"} by ${size.toFixed(1)}${unit}`;
}

export function Compare({ runs, current }: { runs: Run[]; current: Run }) {
  const [runId, setRunId] = useState(current.id);
  const run = runs.find((r) => r.id === runId) ?? current;
  const others = runs.filter((r) => r.id !== run.id && r.dataset === run.dataset);
  const [chosen, setChosen] = useState("");
  const baseline = others.find((r) => r.id === chosen) ?? others.find((r) => r.is_baseline) ?? others[0];
  const { data, error, reload } = useApi<CompareResult>(
    baseline ? `/api/compare?run=${run.id}&baseline=${baseline.id}` : null,
  );

  return (
    <>
      <section className="toolbar">
        <label>
          Run
          <select value={run.id} onChange={(e) => setRunId(e.target.value)}>
            {runs.map((r) => <option key={r.id} value={r.id}>{runLabel(r)}</option>)}
          </select>
        </label>
        <label>
          Compare with
          <select value={baseline?.id ?? ""} onChange={(e) => setChosen(e.target.value)} disabled={!baseline}>
            {others.map((r) => <option key={r.id} value={r.id}>{runLabel(r)}</option>)}
          </select>
        </label>
        {(run.is_demo || baseline?.is_demo) && <p className="notice"><strong>Demo data</strong> from mock models.</p>}
      </section>

      {!baseline && <p className="card empty">There is no other {run.dataset} run to compare with yet.</p>}
      {baseline && error && <ErrorBox message={error} retry={reload} />}
      {baseline && !error && !data && <Loading />}
      {baseline && data && (
        <>
          <section className="card">
            <h2><Status good={data.passed}>{data.passed ? "No regression" : "Regression found"}</Status></h2>
            <p className="muted">Both runs are compared on the questions they both answered. Limits are in config/thresholds.yaml.</p>
          </section>
          {data.models.map((m) => (
            <section key={m.model}>
              <h2>{m.model}</h2>
              {m.baseline_id !== m.current_id && <p className="muted">{m.baseline_id} → {m.current_id}</p>}
              <div className="card scroll">
                <table>
                  <thead>
                    <tr><th>Metric</th><th>Before</th><th>Now</th><th>Change</th><th>Limit</th><th>Questions</th><th>Result</th></tr>
                  </thead>
                  <tbody>
                    {m.metrics.map((row) => (
                      <tr key={row.metric}>
                        <th>{METRICS[row.metric].label}</th>
                        <td>{fixed(row.baseline, 3)}</td>
                        <td>{fixed(row.current, 3)}</td>
                        <td>{change(row)}</td>
                        <td>{(row.limit * 100).toFixed(0)}{row.kind === "absolute" ? " points" : "%"}</td>
                        <td>{row.n}</td>
                        <td>
                          <Status good={row.status === "ok"}>
                            {{ ok: "OK", worse: "Worse", "too few": "Too few answers" }[row.status]}
                          </Status>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ))}
        </>
      )}
    </>
  );
}
