# Walkthrough

## What happens in one run

1. `runner.create_run` checks the inputs and saves the run with a hash of the prompt and the dataset.
2. For each model and question, BM25 finds 3 chunks (RAG only) and the prompt template is filled in.
3. `LLMClient.generate` checks the cache, waits for the rate limit, sends the request and retries if needed.
4. The answer is saved. Then each metric is calculated and saved, one at a time.
5. `analysis.py` turns the saved scores into averages, intervals and a recommendation. Nothing calculated is stored, so changing the statistics never needs a new run.

## Where to look

| File | Job |
|---|---|
| `providers/client.py` | `generate()`: cache, retries, latency |
| `providers/http.py` | The request and response format of each provider |
| `providers/errors.py` | Which errors to retry, and which mean "stop using this model" |
| `retrieval.py` | BM25 in about 30 lines |
| `metrics.py` | Metrics without an LLM |
| `judge.py` | DeepEval metrics, using our own client as the judge |
| `runner.py` | The main loop |
| `analysis.py` | Bootstrap, percentiles, recommendation |
| `compare.py` | Regression check |

## Design decisions

**Plain HTTP instead of six SDKs.** Each provider needs one request builder and one parser. Everything else (timing, retries, errors) is shared, so models are measured the same way.

**Latency covers only the successful request.** The timer is inside `_send`. Rate-limit waiting is a property of the free plan, not of the model.

**The cache key is a hash of everything that can change the answer:** provider, model ID, parameters, token limit and prompt. Price is not in the key, so cost is worked out again when a price changes. Errors are never cached.

**A daily limit is different from a per-minute limit.** Both return HTTP 429. Retrying helps with the second and wastes time on the first, so the error text decides.

**An error is not a zero.** A zero says the model was wrong. An error says we do not know. Errors are left out of averages and counted separately, and a model needs 90% of its answers scored to be recommended.

**Hallucination rate is 1 minus DeepEval's score.** DeepEval 4.3 changed the direction so that 1 means clean. A test checks the installed version, so an upgrade cannot silently flip the metric.

**Faithfulness and hallucination use different context.** Faithfulness compares the answer with the chunks the model *received*. Hallucination compares it with the labelled chunk that holds the *true* answer. If retrieval brings the wrong chunk, an answer can be faithful to it and still be wrong.

**Questions without an answer are scored on accuracy only.** The right response is a refusal. It makes no claims, so the other metrics would give it full marks for nothing.

**Fewer judge calls.** G-Eval gets fixed steps (otherwise it spends a call writing them), and DeepEval's extra "reason" call is off. That makes 7 calls for an answerable RAG question.

**The check refuses unfair comparisons.** A different dataset or judge changes the score without the model changing. It also fails a run that answered too few of the baseline's questions, so a broken run cannot pass.

**Model names are stable, model IDs are not.** The check matches on the name in `models.yaml`. Changing `model_id` under the same name is how you test a model upgrade.

**The recommendation is accuracy first, then price.** Models whose accuracy difference could be chance count as tied, and the cheapest of them wins.

## Statistics in plain words

**Bootstrap interval.** Take 20 scores. Draw 20 of them at random with replacement and take the mean, 2,000 times. The middle 95% of those means is the interval. It needs no assumption about the shape of the data, which suits 0/1 scores.

**Paired difference.** Both models answer the same questions, so the report takes the difference per question and bootstraps that. This removes the effect of some questions being harder. If the interval includes 0, it is too close to call. That means "not enough evidence", not "equal".

**p95 latency.** 95% of calls were faster than this. It shows the slow cases that an average hides.

**Recall@3 and MRR.** Recall: is the right chunk in the top 3? MRR: 1 divided by its position, so first place gives 1 and third gives 0.33.
