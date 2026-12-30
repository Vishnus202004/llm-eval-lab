import { type FormEvent, useState } from "react";
import { type AppConfig, request, useApi } from "../api";
import { ErrorBox, Loading } from "../ui";

export function NewRun({ onStarted }: { onStarted: (id: string) => void }) {
  const { data: config, error, reload } = useApi<AppConfig>("/api/config");
  if (error) return <ErrorBox message={error} retry={reload} />;
  if (!config) return <Loading />;
  return <Form config={config} onStarted={onStarted} />;
}

function Form({ config, onStarted }: { config: AppConfig; onStarted: (id: string) => void }) {
  const ready = (name: string) => config.models.find((m) => m.name === name)?.ready ?? false;
  const [dataset, setDataset] = useState(config.datasets[0].name);
  const [prompt, setPrompt] = useState(config.datasets[0].prompts[0]);
  const [models, setModels] = useState(config.default_models.filter(ready));
  const [judge, setJudge] = useState(ready(config.default_judge) ? config.default_judge : "mock-judge");
  const [fresh, setFresh] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const prompts = config.datasets.find((d) => d.name === dataset)!.prompts;
  const judges = config.models.filter((m) => !m.is_mock || m.is_judge_only);
  const candidates = config.models.filter((m) => !m.is_judge_only);
  const usesMock = [...models, judge].some((name) => config.models.find((m) => m.name === name)?.is_mock);

  function toggle(name: string) {
    setModels((now) => (now.includes(name) ? now.filter((m) => m !== name) : [...now, name]));
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      onStarted((await request<{ id: string }>("/api/runs", { dataset, prompt, models, judge, fresh })).id);
    } catch (problem) {
      setError((problem as Error).message);
      setBusy(false);
    }
  }

  return (
    <form className="card" onSubmit={submit}>
      <h2>New run</h2>
      <label>
        Dataset
        <select
          value={dataset}
          onChange={(e) => {
            setDataset(e.target.value);
            setPrompt(config.datasets.find((d) => d.name === e.target.value)!.prompts[0]);
          }}
        >
          {config.datasets.map((d) => <option key={d.name}>{d.name}</option>)}
        </select>
      </label>
      <label>
        Prompt version
        <select value={prompt} onChange={(e) => setPrompt(e.target.value)}>
          {prompts.map((p) => <option key={p}>{p}</option>)}
        </select>
      </label>
      <fieldset>
        <legend>Models</legend>
        {candidates.map((m) => (
          <label key={m.name} className="check">
            <input type="checkbox" checked={models.includes(m.name)} disabled={!m.ready} onChange={() => toggle(m.name)} />
            <span>
              {m.name} <small className="muted">
                {m.is_mock ? "demo data only" : m.model_id}{!m.ready && ` · needs ${m.key_name} in .env`}
              </small>
            </span>
          </label>
        ))}
      </fieldset>
      <label>
        Judge
        <select value={judge} onChange={(e) => setJudge(e.target.value)}>
          {judges.map((m) => (
            <option key={m.name} value={m.name} disabled={!m.ready}>
              {m.name}{m.ready ? "" : ` (needs ${m.key_name})`}
            </option>
          ))}
        </select>
      </label>
      <label className="check">
        <input type="checkbox" checked={fresh} onChange={(e) => setFresh(e.target.checked)} />
        <span>Call the models again <small className="muted">skips the cache and uses more of your free limit</small></span>
      </label>
      {usesMock && <p className="notice">This run uses a mock model, so it will be marked as demo data.</p>}
      {error && <ErrorBox message={error} />}
      <button className="primary" disabled={busy || models.length === 0}>{busy ? "Starting…" : "Start run"}</button>
      {models.length === 0 && <p className="muted">Choose at least one model.</p>}
    </form>
  );
}
