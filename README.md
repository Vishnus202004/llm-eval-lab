# LLM Evaluation & Benchmarking Lab

Benchmarks LLMs on quality, speed and cost, catches regressions when a prompt or model changes, and recommends a model.

- **One runner for every model:** Gemini, GPT (Groq and OpenAI), Claude, Mistral, and Llama through Ollama.
- **Two datasets:** 20 general questions checked by regex, and 20 support questions about a made-up company, answered from retrieved documents (RAG).
- **Quality metrics:** accuracy, relevance, faithfulness, hallucination rate, retrieval recall and MRR, each with a 95% bootstrap interval.
- **Speed and cost:** p50 and p95 latency, tokens per second, and list-price cost per 1,000 answers.
- **Regression check:** `evallab check` exits with code 1 when a run is worse than its baseline.
- **Works without any API key:** mock models run the whole pipeline offline. Their output is always marked as demo data.

## Architecture

```mermaid
flowchart LR
  CLI[CLI] --> Runner
  UI[React dashboard] --> API[FastAPI] --> Runner
  Data[Datasets, prompts, documents] --> Runner
  Runner --> BM25[BM25 retriever]
  Runner --> Gen["generate(): cache, rate limit, retry"]
  Runner --> Judge[DeepEval judge] --> Gen
  PF[Promptfoo] --> Gen
  Gen --> Providers[Model providers or mocks]
  Runner --> DB[(SQLite)]
  Runner -.optional.-> Track[W&B and LangSmith]
  DB --> Analysis[Statistics, check, report] --> CLI
  Analysis --> API
```

## Setup

You need Python 3.11 or newer, and Node 22.12 or newer for the dashboard.

**Mac**

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
cd frontend && npm ci && npm run build && cd ..
```

**Windows (PowerShell)**

```powershell
py -m venv venv
venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
cd frontend; npm ci; npm run build; cd ..
```

Call the folder `venv`, not `.venv`. On a Mac, a synced Desktop or Documents folder can mark dot-folders as hidden, and Python then ignores the installed package (`No module named 'evallab'`).

Put the keys you have in `.env`. It is in `.gitignore`. A key already set in your shell is used too, and wins over `.env`.

| Model name | Key | Cost |
|---|---|---|
| `gemini` (default), `gemini-3.1` (default judge) | `GEMINI_API_KEY` | free tier |
| `gpt-oss` | `GROQ_API_KEY` | free tier |
| `mistral` | `MISTRAL_API_KEY` | free tier |
| `llama` | none: install [Ollama](https://ollama.com), then `ollama pull llama3.2:3b` | free, local |
| `openai` | `OPENAI_API_KEY` | paid |
| `claude` | `ANTHROPIC_API_KEY` | paid |
| `mock-good`, `mock-weak`, `mock-judge` | none | demo data only |

Model IDs, prices and request limits are in `config/models.yaml`.

## Commands

Try everything offline first:

```bash
evallab run --dataset rag_support --prompt v1 --models mock-good,mock-weak --judge mock-judge
evallab report
evallab serve        # open http://localhost:8000
```

| Command | What it does |
|---|---|
| `evallab models` | List the models, and which keys are missing |
| `evallab run --dataset rag_support --prompt v2 --models gemini,mistral` | Run a benchmark. Add `--fresh` to skip the cache |
| `evallab report [RUN]` | Print the model selection report in Markdown |
| `evallab baseline [RUN]` | Save a run as the baseline for its dataset |
| `evallab check [RUN]` | Compare a run with the baseline |
| `evallab serve` | Start the API and dashboard on localhost |
| `pytest` | Run the tests. They never use the network |

`RUN` is optional and defaults to the latest run. Exit codes: 0 is fine, 1 is a regression or an incomplete run, 2 means the command could not run (for example, no baseline or different judges).

If a daily limit stops a run, start the same command again the next day. Finished calls come from the cache.

### Judge calls

The judge uses more of your limit than the models do. For each model tested:

| Dataset | Answers | Judge calls |
|---|---|---|
| `general_qa` | 20 | 40 |
| `rag_support` | 20 | 116 |

At 10 requests a minute, one `rag_support` run takes about 12 minutes per model.

### Promptfoo

Shows every prompt version side by side, using the same runner and cache. It needs Node, and runs from the project folder:

```bash
# Mac
export PROMPTFOO_PYTHON="$PWD/venv/bin/python"
npx promptfoo@0.128.0 eval -c promptfoo/qa.yaml     # or promptfoo/rag.yaml
npx promptfoo@0.128.0 view
```

```powershell
# Windows
$env:PROMPTFOO_PYTHON = "$PWD\venv\Scripts\python.exe"
npx promptfoo@0.128.0 eval -c promptfoo/qa.yaml
```

To run it offline, also set `EVALLAB_MODEL=mock-good` and `EVALLAB_JUDGE=mock-judge`. Promptfoo exits with code 100 when any test case fails.

### Tracking

Set `WANDB_API_KEY` or `LANGSMITH_API_KEY` to turn on Weights & Biases or LangSmith. They then receive scores, and LangSmith also receives prompts and answers. If tracking fails, the run continues.

## Results

**To be added.** There are no real benchmark results yet. Numbers from mock models are demo data and do not belong here.

## Known limits

- **Small datasets.** With 20 questions, intervals are wide and only large differences are clear. If every answer is right, the bootstrap interval is 1.00 to 1.00, which looks more certain than it is.
- **The judge is an LLM.** It makes mistakes, and may prefer answers from its own model family. The default judge and default model are both Gemini. Read the Cases view before trusting a score.
- **Faithfulness and hallucination only catch contradictions.** An invented fact that the documents do not mention is caught by accuracy, not by these two.
- **Easy general questions.** Models may have seen them in training, so `general_qa` is closer to a sanity check.
- **BM25 matches words, not meaning.** Some questions are phrased so that it fails, to show this.
- **Latency depends on your network, the time of day and the provider's load.** With 20 calls, p95 is close to the slowest call. Cached answers keep their original latency.
- **Free limits change.** The `rpm` values are our own settings. Google does not publish its per-model limits, so check AI Studio. Groq allows 100 `gpt-oss-20b` requests a day.
- **Google shuts down `gemini-3.1-flash-lite` on 7 May 2027.** A new judge needs a new baseline.
- **Free tiers may use your prompts for training.** Do not put private data in the datasets.
- **One user, one run at a time.** The API has no login, so it only listens on localhost.
