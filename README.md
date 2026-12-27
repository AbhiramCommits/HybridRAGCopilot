# HybridRAG Copilot

I built this to answer questions over documents and database rows together, with a quote behind every answer.
It searches in three ways (embeddings, BM25 keywords, SQL), merges the results, reranks them, and lets a language model answer from the top five passages.
If the passages do not hold the answer, it says so.

**Setup:** retrieval ran on my M3 MacBook Air with PostgreSQL. Answers came from DeepSeek (`deepseek-flash`).

## Data

- 221 pages of the [TTS handbook](https://github.com/GSA-TTS/handbook) from the US General Services Administration (CC0).
- 642 federal travel rates for fiscal year 2027, a public CSV loaded into PostgreSQL.
- 40 questions: 20 on the handbook, 10 on the rates, 4 that need both, and 6 with no answer in the data. An AI model wrote them and no person has checked them.

## Results

### Finding the right source

34 answerable questions, 3,094 passages ([results/real.json](results/real.json)).

| Search | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|
| Embeddings | 0.971 | 0.985 | 0.833 |
| BM25 | 0.838 | 0.868 | 0.764 |
| SQL (rates only) | 0.338 | 0.338 | 0.382 |
| All three merged | 0.956 | 0.985 | 0.941 |
| Merged + reranker | **0.985** | **1.000** | **0.978** |

What each search adds, with one switched off and the reranker on ([results/ablation.json](results/ablation.json)):

| | Recall@5 | MRR |
|---|---:|---:|
| All three | 0.985 | 0.978 |
| Without embeddings | 0.926 | 0.919 |
| Without BM25 | 0.971 | 0.978 |
| Without SQL | 0.985 | 0.978 |

Embeddings do most of the work and BM25 adds a little. SQL adds nothing here: the rates are also indexed as text, and the reranker already finds them.

My first version scored 0.824 recall@5 on the same questions ([results/retrieval_before.json](results/retrieval_before.json)). It cut passages longer than the embedding model can read, left out page titles, kept punctuation in the keywords, and searched the rates by category instead of by place and month.

### Answers

| Passages from | Right answers | Handbook | Rates | Both | No answer |
|---|---:|---:|---:|---:|---:|
| Embeddings | 35 / 40 | 19 / 20 | 10 / 10 | 0 / 4 | 6 / 6 |
| BM25 | 32 / 40 | 17 / 20 | 9 / 10 | 0 / 4 | 6 / 6 |
| Merged + reranker | **38 / 40** | 20 / 20 | 10 / 10 | 2 / 4 | 6 / 6 |

With the full pipeline:

- **Citations:** all 51 quotes appear word for word in the cited passage, and all come from a page or rate that holds the answer. Any quote that is not in the passage is removed.
- **Faithfulness:** a second model (`deepseek-v4-pro`) found all 46 claims supported by the passages.
- **Time:** 0.33 s to search and 0.73 s to answer, at the median.
- **Misses:** both were questions that need a handbook page and a rate. The model had the rate and said it could not find the other half.

## What was and was not validated

Validated: retrieval, answers, quotes and abstention on the 40 questions above. CI downloads the handbook, rebuilds the index and fails if recall@5 drops below 0.95.

Not validated:
- The Claude and OpenAI generators. The code is there, but I only ran the OpenAI-compatible one, with DeepSeek.
- The LoRA fine-tuning of the embedding model. It has not been trained or scored on this data.
- The API under load.

## How to run

Needs Python 3.11 and Docker for PostgreSQL.

```bash
pip install -r requirements.txt
make db-up
make fetch-real ingest-real eval-real      # retrieval only, no key needed
```

To generate answers, set these and run `make eval-real` again. `GENERATOR=anthropic` with `ANTHROPIC_API_KEY` uses Claude.

```bash
export GENERATOR=openai OPENAI_API_KEY=... OPENAI_MODEL=...
```

A missing key is an error. The template generator, which only copies sentences, runs when `GENERATOR=template` (the default).

To serve it:

```bash
CORPUS=real make serve
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"query": "What is the maximum lodging rate in Denver in December?"}'
```

`make seed ingest eval` runs a small synthetic corpus offline.

## Limitations

- 40 questions is a small set, and only 4 need both sources.
- The questions are clearly worded and most have one short answer. Real users ask messier ones.
- The model that checked the claims comes from the same company as the one that wrote the answers.
- `/ingest` and `/query` have no login.

## What I learned

- TODO
- TODO
- TODO
