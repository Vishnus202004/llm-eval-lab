# LLM Eval Lab

Tests LLMs on the same questions and reports accuracy, speed and cost. It also checks whether a prompt or model change made the answers worse.

![Overview of a real general_qa run](docs/images/overview.png)

## Results

Real runs from 30 December 2026. Model: `gemini-3.5-flash-lite`. Judge: `gemini-3.1-flash-lite`.

**general_qa** (20 questions)

| Prompt | Accuracy | Relevance | p50 latency | p95 latency | USD per 1,000 answers |
|---|---|---|---|---|---|
| v1: answer the question | 20 of 20 | 1.00 | 0.88 s | 7.35 s | 0.075 |
| v2: final answer only | 20 of 20 | 1.00 | 0.77 s | 1.73 s | 0.017 |

Both prompts got every question right, so this dataset is too easy to separate them on quality. v2 costs 77% less because its answers are shorter. With 20 calls, one or two slow ones decide the p95, so the latency gap may be chance.

**rag_support** (30 questions): in progress.

Cost is the list price, even when a call is on a free tier.

![Comparison of prompt v2 with v1](docs/images/compare.png)

## What it measures

| Dataset | Questions | Scoring |
|---|---|---|
| `general_qa` | 20 general questions | Regex for accuracy, LLM judge for relevance |
| `rag_support` | 30 questions about a made-up company, 7 of them not answered in its documents | LLM judge for accuracy, relevance, faithfulness and hallucination rate. Recall@3 and MRR for retrieval |

- Every average has a 95% bootstrap interval.
- A failed call is recorded as an error, not as a score of zero.
- `evallab check` compares a run with a saved baseline and exits with code 1 if a metric is worse than the limits in `config/thresholds.yaml`.
- Supported: Gemini, GPT (Groq and OpenAI), Claude, Mistral, and Llama through Ollama. Only Gemini has been used for real runs so far. The others are tested with fake responses.

## How it works

```mermaid
flowchart LR
  CLI --> Runner
  Dashboard --> API[FastAPI] --> Runner
  Runner --> BM25[BM25 retrieval]
  Runner --> Gen["generate(): cache, rate limit, retry"]
  Runner --> Judge[DeepEval judge] --> Gen
  Promptfoo --> Gen
  Gen --> Models[Model APIs or mocks]
  Runner --> DB[(SQLite)] --> Report[Statistics, check, report]
```

The reasons behind the design are in [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

## Setup

Needs Python 3.11+ and Node 22.12+.

Mac:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
cd frontend && npm ci && npm run build && cd ..
```

Windows (PowerShell, not tested yet):

```powershell
py -m venv venv; venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
cd frontend; npm ci; npm run build; cd ..
```

Add the API keys you have to `.env`. A key set in your shell is used first.

On a Mac, name the folder `venv` and not `.venv`. iCloud can hide dot-folders on the Desktop, and Python then cannot find the package.

## Use

Without any key, using mock models (demo data, not results):

```bash
evallab run --dataset rag_support --models mock-good,mock-weak --judge mock-judge
```

With a Gemini key:

```bash
evallab models                                     # models and missing keys
evallab run --dataset general_qa --prompt v1
evallab baseline                                   # save the latest run as the baseline
evallab run --dataset general_qa --prompt v2
evallab check                                      # compare with the baseline
evallab report                                     # Markdown report
evallab serve                                      # dashboard on http://localhost:8000
pytest                                             # tests, no network or keys needed
```

If a daily limit stops a run, start the same command again later. Finished calls are cached. `--fresh` skips the cache.

A `rag_support` run makes 30 model calls and 168 judge calls per model.

**Promptfoo** shows the prompt versions side by side:

```bash
export PROMPTFOO_PYTHON="$PWD/venv/bin/python"
npx promptfoo@0.128.0 eval -c promptfoo/rag.yaml
```

**Weights & Biases and LangSmith** turn on when `WANDB_API_KEY` or `LANGSMITH_API_KEY` is set. They have not been tested with real accounts.

## Limits

- The datasets are small, so only large differences are clear.
- When every answer is right, the interval is 1.00 to 1.00. That looks more certain than it is.
- The judge is an LLM and makes mistakes. Model and judge are both Gemini, which may favour the model.
- Faithfulness and hallucination rate only catch contradictions. An invented fact that the documents do not mention shows up in accuracy instead.
- BM25 matches words, not meaning, so it misses some paraphrased questions.
- The API has no login and only listens on localhost.
- Google shuts down `gemini-3.1-flash-lite` on 7 May 2027. A new judge needs a new baseline.
