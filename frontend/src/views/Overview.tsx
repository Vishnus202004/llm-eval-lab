import { useEffect } from "react";
import { METRICS, type Report, type Run, useApi } from "../api";
import { BarChart, ErrorBox, fixed, Loading } from "../ui";

export function Overview({ run }: { run: Run }) {
  const { data, error, reload } = useApi<Report>(`/api/runs/${run.id}/report`);

  useEffect(() => {
    if (run.status !== "running") return reload();
    const timer = setInterval(reload, 2000);
    return () => clearInterval(timer);
  }, [run.status, reload]);

  if (error) return <ErrorBox message={error} retry={reload} />;
  if (!data) return <Loading />;

  const { recommendation, summaries } = data;
  const metrics = Object.keys(METRICS).filter((name) => summaries.some((s) => s.metrics[name]));

  return (
    <>
      <section className="card">
        <p className="muted">{run.status === "running" ? "Recommendation so far" : "Recommendation"}</p>
        <h2 className="hero">{recommendation.model ?? "No recommendation yet"}</h2>
        <p>{recommendation.reason}</p>
        <ul>
          {recommendation.comparisons.map((c) => (
            <li key={c.other}>
              {c.leader} against {c.other}: accuracy difference {fixed(c.mean)} ({fixed(c.low)} to {fixed(c.high)}).{" "}
              <strong>{c.too_close ? "Too close to call." : "A clear difference."}</strong>
            </li>
          ))}
          {recommendation.excluded.map((name) => <li key={name}>{name} is left out: too few scored answers.</li>)}
        </ul>
      </section>

      {metrics.length > 0 && (
        <section>
          <h2>Quality</h2>
          <p className="muted">The line on each bar is the 95% bootstrap interval. Failed calls are left out.</p>
          <div className="grid">
            {metrics.map((name) => (
              <BarChart
                key={name}
                title={METRICS[name].label}
                note={METRICS[name].higherIsBetter ? "Higher is better" : "Lower is better"}
                bars={summaries.flatMap((s) => (s.metrics[name] ? [{ name: s.model, ...s.metrics[name] }] : []))}
              />
            ))}
          </div>
          <details className="card">
            <summary>Quality as a table</summary>
            <div className="scroll">
              <table>
                <thead>
                  <tr><th>Model</th>{metrics.map((name) => <th key={name}>{METRICS[name].label}</th>)}</tr>
                </thead>
                <tbody>
                  {summaries.map((s) => (
                    <tr key={s.model}>
                      <th>{s.model}</th>
                      {metrics.map((name) => {
                        const m = s.metrics[name];
                        return <td key={name}>{m ? `${fixed(m.mean)} (${fixed(m.low)} to ${fixed(m.high)})` : "–"}</td>;
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </section>
      )}

      <section>
        <h2>Speed and cost</h2>
        <p className="muted">Latency leaves out rate-limit waiting and retries. Cost is the list price, even on a free tier.</p>
        <div className="card scroll">
          <table>
            <thead>
              <tr>
                <th>Model</th><th>p50 (s)</th><th>p95 (s)</th><th>Tokens/s</th>
                <th>USD per 1,000</th><th>Answered</th><th>Failed scores</th>
              </tr>
            </thead>
            <tbody>
              {summaries.map((s) => (
                <tr key={s.model}>
                  <th>{s.model}<br /><small className="muted">{s.model_id}</small></th>
                  <td>{fixed(s.latency_p50_s)}</td>
                  <td>{fixed(s.latency_p95_s)}</td>
                  <td>{fixed(s.tokens_per_s, 0)}</td>
                  <td>{fixed(s.cost_per_1k_usd, 3)}</td>
                  <td>{s.answered}/{s.questions}</td>
                  <td>{s.score_errors}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
