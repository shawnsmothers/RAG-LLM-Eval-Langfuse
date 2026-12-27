# RAG, LLM Evaluation and Langfuse

A Streamlit assistant answers questions about a synthetic business dataset and shows the files behind its answers. A LangChain agent can also fetch weather or search the web. Langfuse records each turn so you can inspect which tool ran, what the model saw, and how the reply scored.

Try asking **Which accounts are active in North America?** Check the source footer for `datasets/crm_exports/accounts.csv`, then open the matching chat session in Langfuse to inspect retrieval, model calls and scores.

## How it works

- **Retrieval** loads six CSVs and five proposal PDFs covering CRM, projects, revenue and proposals. OpenAI embeddings and a persistent Chroma index support semantic search. The app reuses an existing index on startup.
- **Citations** show model-selected paths checked against retrieved files. If the model selects none, the footer lists files retrieved so you can distinguish retrieval from explicit attribution.
- **Tracing** groups chat turns by session and captures tool calls, retrieval, model usage and latency. The app masks common email, phone and key patterns. Treat traces as sensitive because they can include document text.
- **Online scoring** runs in the background. Each reply gets toxicity, bias/fairness and answer relevancy scores on both its trace and session. Session entries represent individual turns. The first two checks use simple keyword rules where 1 means no flagged term. DeepEval uses an LLM judge for relevancy.

## Run locally

Use Python 3.11 or 3.12, Docker Compose and an OpenAI API key. The commands below use PowerShell from the repository root.

```powershell
python -m venv .llmeval
.\.llmeval\Scripts\python.exe -m pip install -r req.txt
docker compose up -d
```

The Compose file includes development credentials marked `CHANGEME`. Use a trusted local environment and replace those defaults before exposing services to a network.

Open [local Langfuse](http://localhost:3000), create a project and generate a project API key pair. Save the full values in a local `.env` file at the repository root.

```dotenv
OPENAI_API_KEY=
LANGFUSE_BASE_URL=http://localhost:3000
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
```

Check the chat and embedding models in `src/config.py` against your account access. Ingestion, chat and LLM evaluation can incur API charges.

```powershell
.\.llmeval\Scripts\python.exe app.py
```

Open [the chatbot](http://localhost:8501). The root launcher handles ingestion and starts Streamlit. To stop, press Ctrl+C and run `docker compose stop`.

## Evaluate changes

| Command after activating the virtual environment | Purpose |
| --- | --- |
| `python -m unittest test_tracing` | Check trace nesting, usage and masking with a mocked model and in-memory exporter |
| `python langfusePractice.py` | Trace two demo questions in one session with online scoring disabled |
| `python eval/run_eval.py` | Run the 18 cases in `eval/data/golden_dataset.json` and write `eval/results/latest.json` |

Activate with `.\.llmeval\Scripts\Activate.ps1` or replace `python` with `.\.llmeval\Scripts\python.exe`.

The evaluation reports keyword coverage, tool accuracy, ROUGE, length penalty, context precision and recall, toxicity, correctness and relevance. A case passes with correctness of at least 0.8 and the expected tool selection. The runner exits with code 1 if fewer than 80% of cases pass. Generated results, local indexes and credentials stay out of Git.

## GitHub Actions

[CI runs](https://github.com/shawnsmothers/RAG-LLM-Eval-Langfuse/actions/workflows/ci.yml) start on pushes, pull requests and manual dispatch. Open a run and expand the **eval** job to inspect each step.

The tracing test uses a mocked model. To run the live evaluation as well, add `OPENAI_API_KEY` under **Settings → Secrets and variables → Actions**. Live runs incur API charges and disable Langfuse export. Without the secret, including on fork pull requests, CI reports a warning and skips the live step. A green offline check alone does not establish the 80% evaluation pass rate.
