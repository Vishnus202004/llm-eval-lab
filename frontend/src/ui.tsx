// Small shared pieces.
import { type Interval } from "./api";

export function Loading() {
  return <p className="card muted" role="status">Loading…</p>;
}

export function ErrorBox({ message, retry }: { message: string; retry?: () => void }) {
  return (
    <div className="card error" role="alert">
      <p><strong>Something went wrong.</strong> {message}</p>
      {retry && <button onClick={retry}>Try again</button>}
    </div>
  );
}

export function Status({ good, children }: { good: boolean; children: React.ReactNode }) {
  return <span className={good ? "status good" : "status bad"}>{good ? "✓" : "✕"} {children}</span>;
}

export function fixed(value: number | null | undefined, digits = 2): string {
  return value === null || value === undefined ? "–" : value.toFixed(digits);
}

export interface Bar extends Interval {
  name: string;
}

/** Horizontal bars from 0 to 1. The thin line on each bar is the 95% interval. */
export function BarChart({ title, note, bars }: { title: string; note: string; bars: Bar[] }) {
  const percent = (value: number) => `${value * 100}%`;
  return (
    <figure className="card chart">
      <figcaption>
        <h3>{title}</h3>
        <span className="muted">{note}</span>
      </figcaption>
      {bars.map((bar) => (
        <div
          className="bar-row"
          key={bar.name}
          tabIndex={0}
          aria-label={`${bar.name}: ${fixed(bar.mean)}, 95% interval ${fixed(bar.low)} to ${fixed(bar.high)}, ${bar.n} questions`}
        >
          <span className="bar-name">{bar.name}</span>
          <span className="bar-track">
            <span className="bar" style={{ width: percent(bar.mean) }} />
            <span className="whisker" style={{ left: percent(bar.low), width: percent(bar.high - bar.low) }} />
          </span>
          <span className="bar-value">{fixed(bar.mean)}</span>
          <span className="tooltip" role="presentation">
            {bar.name}: {fixed(bar.mean)}<br />
            95% interval {fixed(bar.low)} to {fixed(bar.high)}<br />
            {bar.n} questions
          </span>
        </div>
      ))}
      <div className="bar-row axis" aria-hidden="true">
        <span />
        <span className="ticks"><span>0</span><span>0.5</span><span>1</span></span>
        <span />
      </div>
    </figure>
  );
}
