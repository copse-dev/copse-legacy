# All AI models catalog (2026-08-19 snapshot)

This is **not** literally every model ever invented (private/enterprise models, deleted repos, unpublished research checkpoints are missing). It is a merge of the largest public indexes available at fetch time.

## Deliverables

| File | Rows | Where |
|------|------|--------|
| `all-ai-models.csv.gz` | **3,011,297** | `/opt/cursor/artifacts/all-ai-models.csv.gz` |
| `all-ai-models-api.csv` | **6,074** | repo root (API/provider catalogs only) |
| `cursor-models.csv` | 80 | Cursor docs-only subset (earlier ask) |

## Columns

`model_id,display_name,provider,sources,modality,context_length,downloads,likes,created,notes`

## Sources (after dedupe by case-insensitive model_id)

| Source | Rows contributing |
|--------|-------------------|
| huggingface | 3,005,223 |
| litellm | 3,053 |
| models.dev | 3,045 |
| openrouter | 415 |
| ollama-library | 234 |
| cursor-docs | 76 |
| ollama-api | 19 |

API/curated rows are written first; Hugging Face Hub rows fill in the rest. Colliding IDs keep the curated metadata.

## How regenerated

Public fetches used:

- `https://huggingface.co/api/models` (full pagination)
- `https://openrouter.ai/api/v1/models`
- `https://models.dev/api.json`
- LiteLLM `model_prices_and_context_window.json`
- Ollama library HTML + local tags API
- Cursor models & pricing docs
