# All AI models catalog

Snapshot tool for merging public AI model indexes into one CSV.

> Not literally every model ever invented. Private/enterprise models, deleted
> repos, and unpublished research checkpoints are missing.

## Script

```bash
# API/provider catalogs only (seconds)
python3 scripts/build-all-ai-models.py --api-only -o all-ai-models

# Full dump including Hugging Face Hub (~millions of rows; minutes)
python3 scripts/build-all-ai-models.py -o /opt/cursor/artifacts/all-ai-models

# Smoke-test HF pagination
python3 scripts/build-all-ai-models.py --hf-max-pages 2 -o /tmp/hf-smoke
```

Writes `PREFIX.csv`, `PREFIX.csv.gz`, and (full mode) `PREFIX-api.csv`.

Fail-fast: any required source fetch/parse failure exits non-zero.

## Columns

`model_id,display_name,provider,sources,modality,context_length,downloads,likes,created,notes`

## Sources

| Source | Endpoint / input |
|--------|------------------|
| cursor-docs | `cursor-models.csv` (optional with `--skip-cursor`) |
| openrouter | `https://openrouter.ai/api/v1/models` |
| litellm | LiteLLM `model_prices_and_context_window.json` |
| models.dev | `https://models.dev/api.json` |
| ollama-library / ollama-api | Ollama library HTML + tags API |
| huggingface | `https://huggingface.co/api/models` (paginated) |

API/curated rows are loaded first; Hugging Face fills the rest. Deduped by case-insensitive `model_id`.
