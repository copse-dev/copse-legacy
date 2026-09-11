#!/usr/bin/env python3
"""Build a merged CSV of public AI model catalogs.

Fetches OpenRouter, LiteLLM, models.dev, Ollama, optional Cursor CSV,
and (by default) the full Hugging Face Hub model index, then dedupes by
case-insensitive model_id.

Fail-fast: any required source fetch/parse error exits non-zero.

Examples:
  python3 scripts/build-all-ai-models.py --api-only -o out/all-ai-models
  python3 scripts/build-all-ai-models.py -o /opt/cursor/artifacts/all-ai-models
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

FIELDS = [
    "model_id",
    "display_name",
    "provider",
    "sources",
    "modality",
    "context_length",
    "downloads",
    "likes",
    "created",
    "notes",
]

UA = {"User-Agent": "build-all-ai-models/1.0 (+https://github.com/copse-dev/copse-legacy)"}

OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
LITELLM_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/"
    "model_prices_and_context_window.json"
)
MODELS_DEV_URL = "https://models.dev/api.json"
OLLAMA_LIBRARY_URL = "https://ollama.com/library"
OLLAMA_TAGS_URL = "https://ollama.com/api/tags"
HF_MODELS_URL = "https://huggingface.co/api/models?limit=1000"


class FetchError(RuntimeError):
    pass


def die(msg: str, code: int = 1) -> None:
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(code)


def http_get(url: str, *, timeout: int = 120, retries: int = 6) -> tuple[bytes, dict[str, str]]:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.read(), headers
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                wait = min(120, 10 * (attempt + 1))
                print(f"retry {attempt + 1}/{retries - 1} after HTTP {e.code}; sleep {wait}s: {url}", flush=True)
                time.sleep(wait)
                continue
            raise FetchError(f"GET {url} failed: HTTP {e.code} {e.reason}") from e
        except urllib.error.URLError as e:
            last_err = e
            if attempt + 1 < retries:
                wait = min(60, 5 * (attempt + 1))
                print(f"retry {attempt + 1}/{retries - 1} after URL error; sleep {wait}s: {url}", flush=True)
                time.sleep(wait)
                continue
            raise FetchError(f"GET {url} failed: {e}") from e
    raise FetchError(f"GET {url} failed: {last_err}")


def http_get_json(url: str, **kwargs: Any) -> Any:
    body, _ = http_get(url, **kwargs)
    try:
        return json.loads(body)
    except json.JSONDecodeError as e:
        raise FetchError(f"invalid JSON from {url}: {e}") from e


def provider_from_id(model_id: str) -> str:
    return model_id.split("/", 1)[0] if "/" in model_id else ""


def next_link(link_header: str | None) -> str | None:
    if not link_header:
        return None
    for part in link_header.split(","):
        if 'rel="next"' in part:
            m = re.search(r"<([^>]+)>", part)
            if m:
                return m.group(1)
    return None


class Catalog:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.source_counts: Counter[str] = Counter()

    def upsert(
        self,
        model_id: str | None,
        *,
        name: str | None = None,
        provider: str | None = None,
        source: str,
        modality: str | None = None,
        context: Any = None,
        created: Any = None,
        downloads: Any = None,
        likes: Any = None,
        notes: str | None = None,
        overwrite_empty_only: bool = True,
    ) -> None:
        if not model_id:
            die(f"empty model_id from source={source}")
        mid = str(model_id).strip()
        if not mid:
            die(f"blank model_id from source={source}")
        key = mid.lower()
        row = self.rows.get(key)
        if row is None:
            self.rows[key] = {
                "model_id": mid,
                "display_name": name or mid,
                "provider": provider or provider_from_id(mid),
                "sources": {source},
                "modality": modality or "",
                "context_length": "" if context is None else str(context),
                "downloads": "" if downloads is None else str(downloads),
                "likes": "" if likes is None else str(likes),
                "created": "" if created is None else str(created),
                "notes": notes or "",
            }
            self.source_counts[source] += 1
            return

        row["sources"].add(source)
        # First writer wins on collisions for non-empty curated fields.
        if name and (row["display_name"] == row["model_id"] or len(name) > len(row["display_name"])):
            row["display_name"] = name
        if provider and (not row["provider"] or not overwrite_empty_only):
            row["provider"] = provider
        if modality and (not row["modality"] or not overwrite_empty_only):
            row["modality"] = modality
        if context is not None and (not row["context_length"] or not overwrite_empty_only):
            row["context_length"] = str(context)
        if created is not None and (not row["created"] or not overwrite_empty_only):
            row["created"] = str(created)
        if downloads is not None and (not row["downloads"] or not overwrite_empty_only):
            row["downloads"] = str(downloads)
        if likes is not None and (not row["likes"] or not overwrite_empty_only):
            row["likes"] = str(likes)
        if notes:
            if notes not in row["notes"]:
                row["notes"] = (row["notes"] + "; " + notes).strip("; ")
        self.source_counts[source] += 1


def load_cursor_csv(path: Path, cat: Catalog) -> None:
    if not path.is_file():
        die(f"cursor csv not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"model_id", "display_name", "provider"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            die(f"cursor csv missing columns {sorted(required)}: {path}")
        n = 0
        for row in reader:
            cat.upsert(
                row["model_id"],
                name=row.get("display_name"),
                provider=row.get("provider"),
                source="cursor-docs",
                notes=f"pool={row.get('pool', '')}" if row.get("pool") is not None else None,
            )
            n += 1
        if n == 0:
            die(f"cursor csv has no rows: {path}")
    print(f"cursor-docs: {n}", flush=True)


def load_openrouter(cat: Catalog) -> None:
    data = http_get_json(OPENROUTER_URL)
    models = data.get("data") if isinstance(data, dict) else None
    if not isinstance(models, list) or not models:
        die("openrouter returned no models")
    for m in models:
        arch = m.get("architecture") or {}
        modality = arch.get("modality") or ""
        if not modality and arch.get("input_modalities"):
            modality = ",".join(arch.get("input_modalities") or [])
        notes = f"hf={m['hugging_face_id']}" if m.get("hugging_face_id") else None
        mid = m.get("id")
        cat.upsert(
            mid,
            name=m.get("name"),
            provider=(mid.split("/")[0] if isinstance(mid, str) and "/" in mid else ""),
            source="openrouter",
            modality=modality,
            context=m.get("context_length"),
            created=m.get("created"),
            notes=notes,
        )
    print(f"openrouter: {len(models)}", flush=True)


def load_litellm(cat: Catalog) -> None:
    data = http_get_json(LITELLM_URL)
    if not isinstance(data, dict) or len(data) < 2:
        die("litellm prices JSON empty/invalid")
    n = 0
    for mid, meta in data.items():
        if mid == "sample_spec":
            continue
        if not isinstance(meta, dict):
            die(f"litellm entry not an object: {mid}")
        cat.upsert(
            mid,
            name=mid,
            provider=meta.get("litellm_provider"),
            source="litellm",
            modality=meta.get("mode"),
            context=meta.get("max_input_tokens") or meta.get("max_tokens"),
        )
        n += 1
    if n == 0:
        die("litellm had no model entries")
    print(f"litellm: {n}", flush=True)


def load_models_dev(cat: Catalog) -> None:
    data = http_get_json(MODELS_DEV_URL)
    if not isinstance(data, dict) or not data:
        die("models.dev returned empty payload")
    n = 0
    for pid, prov in data.items():
        if not isinstance(prov, dict):
            die(f"models.dev provider not an object: {pid}")
        pname = prov.get("name") or pid
        models = prov.get("models") or {}
        if isinstance(models, dict):
            items = list(models.items())
        elif isinstance(models, list):
            items = [(m.get("id"), m) for m in models]
        else:
            die(f"models.dev models unexpected type for {pid}: {type(models)}")
        for mid, m in items:
            if not isinstance(m, dict):
                die(f"models.dev model not an object under {pid}: {mid}")
            mods = m.get("modalities") or {}
            if isinstance(mods, dict):
                modality = (
                    "in:"
                    + ",".join(mods.get("input") or [])
                    + "|out:"
                    + ",".join(mods.get("output") or [])
                )
            else:
                modality = str(mods)
            lim = m.get("limit") or {}
            ctx = lim.get("context") if isinstance(lim, dict) else ""
            cat.upsert(
                mid,
                name=m.get("name") or mid,
                provider=pname,
                source="models.dev",
                modality=modality,
                context=ctx,
                created=m.get("release_date"),
            )
            n += 1
    if n == 0:
        die("models.dev had no models")
    print(f"models.dev: {n}", flush=True)


def load_ollama(cat: Catalog) -> None:
    body, _ = http_get(OLLAMA_LIBRARY_URL)
    html = body.decode("utf-8", errors="replace")
    names = sorted(set(re.findall(r'href="/library/([a-zA-Z0-9._-]+)"', html)))
    if not names:
        die("ollama library HTML contained no model links")
    for name in names:
        cat.upsert(f"ollama/{name}", name=name, provider="ollama", source="ollama-library")
    print(f"ollama-library: {len(names)}", flush=True)

    tags = http_get_json(OLLAMA_TAGS_URL)
    models = tags.get("models") if isinstance(tags, dict) else None
    if not isinstance(models, list):
        die("ollama tags API missing models list")
    for m in models:
        if not isinstance(m, dict) or not m.get("name"):
            die(f"ollama tags entry invalid: {m!r}")
        cat.upsert(
            f"ollama/{m['name']}",
            name=m["name"],
            provider="ollama",
            source="ollama-api",
        )
    print(f"ollama-api: {len(models)}", flush=True)


def load_huggingface(cat: Catalog, *, max_pages: int | None) -> None:
    url: str | None = HF_MODELS_URL
    pages = 0
    n = 0
    t0 = time.time()
    while url:
        body, headers = http_get(url, timeout=180)
        try:
            data = json.loads(body)
        except json.JSONDecodeError as e:
            raise FetchError(f"invalid JSON from huggingface page {pages + 1}: {e}") from e
        if not isinstance(data, list):
            die(f"huggingface page {pages + 1} did not return a list")
        if not data:
            die(f"huggingface page {pages + 1} returned empty list (unexpected)")
        for m in data:
            if not isinstance(m, dict):
                die("huggingface model entry not an object")
            mid = m.get("id") or m.get("modelId")
            cat.upsert(
                mid,
                name=mid,
                provider=provider_from_id(str(mid)),
                source="huggingface",
                modality=m.get("pipeline_tag") or "",
                downloads=m.get("downloads"),
                likes=m.get("likes"),
                created=m.get("createdAt"),
                notes=m.get("library_name") or "",
            )
            n += 1
        pages += 1
        if pages % 50 == 0:
            print(f"huggingface: pages={pages} models={n} elapsed={time.time() - t0:.0f}s", flush=True)
        if max_pages is not None and pages >= max_pages:
            print(f"huggingface: stopped early at max-pages={max_pages}", flush=True)
            break
        url = next_link(headers.get("link"))
    if n == 0:
        die("huggingface returned no models")
    print(f"huggingface: {n} from {pages} pages", flush=True)


def write_outputs(cat: Catalog, out_prefix: Path, *, api_only: bool) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_prefix.with_suffix(".csv")
    gz_path = Path(str(out_prefix) + ".csv.gz")
    api_path = Path(str(out_prefix) + "-api.csv") if not api_only else csv_path

    rows = sorted(cat.rows.values(), key=lambda r: r["model_id"].lower())
    if not rows:
        die("no rows to write")

    def serialize(row: dict[str, Any]) -> dict[str, str]:
        return {
            "model_id": row["model_id"],
            "display_name": row["display_name"],
            "provider": row["provider"],
            "sources": "|".join(sorted(row["sources"])),
            "modality": row["modality"],
            "context_length": row["context_length"],
            "downloads": row["downloads"],
            "likes": row["likes"],
            "created": row["created"],
            "notes": row["notes"],
        }

    # Always write the primary CSV for the selected mode.
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow(serialize(row))

    with gzip.open(gz_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow(serialize(row))

    if not api_only:
        # Convenience: API/curated-only slice beside the full dump.
        api_rows = [r for r in rows if any(s != "huggingface" for s in r["sources"])]
        with api_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for row in api_rows:
                w.writerow(serialize(row))
        print(f"wrote {api_path} ({len(api_rows)} rows)", flush=True)

    print(f"wrote {csv_path} ({len(rows)} rows)", flush=True)
    print(f"wrote {gz_path} ({len(rows)} rows)", flush=True)
    print("source contribution counts (pre-dedupe upserts):", dict(cat.source_counts), flush=True)
    print(f"unique model_ids: {len(rows)}", flush=True)


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "-o",
        "--output-prefix",
        type=Path,
        default=Path("all-ai-models"),
        help="output path prefix (writes PREFIX.csv and PREFIX.csv.gz)",
    )
    p.add_argument(
        "--cursor-csv",
        type=Path,
        default=Path("cursor-models.csv"),
        help="optional Cursor models CSV to include (required unless --skip-cursor)",
    )
    p.add_argument("--skip-cursor", action="store_true", help="do not load cursor-models.csv")
    p.add_argument(
        "--api-only",
        action="store_true",
        help="skip Hugging Face Hub dump (much faster; API/provider catalogs only)",
    )
    p.add_argument(
        "--hf-max-pages",
        type=int,
        default=None,
        help="stop HF pagination after N pages (for smoke tests)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    if args.hf_max_pages is not None and args.hf_max_pages < 1:
        die("--hf-max-pages must be >= 1")

    cat = Catalog()

    try:
        if not args.skip_cursor:
            load_cursor_csv(args.cursor_csv, cat)
        load_openrouter(cat)
        load_litellm(cat)
        load_models_dev(cat)
        load_ollama(cat)
        if not args.api_only:
            load_huggingface(cat, max_pages=args.hf_max_pages)
    except FetchError as e:
        die(str(e))

    write_outputs(cat, args.output_prefix, api_only=args.api_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
