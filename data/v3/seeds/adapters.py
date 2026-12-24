"""Seed adapters for public-knowledge and engineering sources (stdlib only).

Each adapter turns one public snapshot into seed records with structured facts
and provenance.  Network fetch is separated from parsing so tests run offline.
Only sources with an explicit permissive licence verdict are accepted.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Callable

from .schema import sha256_json

UA = "krino-v3-seeds/0.1 (public research data assembly)"
PERMISSIVE_SPDX = {"CC0-1.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "PSF-2.0"}


def fetch_text(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def fetch_json(url: str, timeout: float = 30.0) -> Any:
    return json.loads(fetch_text(url, timeout))


def _seed(**kw: Any) -> dict[str, Any]:
    seed = {
        "source_kind": "operational_record",
        "source_revision": "",
        "retrieved_at": kw.get("retrieved_at", "2026-12-24T00:00:00Z"),
        "license_verdict": "permissive",
        "semantic_complexity": "low",
        "template_id": kw.get("template_id", f"{kw['source_name']}/{kw['operation']}/v1"),
        "family": kw.get("family", kw["source_name"]),
    }
    seed.update(kw)
    if seed["license_id"] not in PERMISSIVE_SPDX:
        raise ValueError(f"licence {seed['license_id']!r} is not in the permissive set")
    seed["seed_id"] = sha256_json({k: seed[k] for k in ("source_name", "source_url", "label", "attrs")})[:24]
    seed["facts"] = {"label": seed["label"], "attrs": dict(seed["attrs"])}
    seed["record_sha256"] = sha256_json({k: v for k, v in seed.items() if k != "record_sha256"})
    return seed


# --------------------------------------------------------------------------- Wikidata
def wikidata_from_rows(rows: list[dict[str, Any]], source_url: str, retrieved_at: str) -> list[dict[str, Any]]:
    """Rows are SPARQL bindings with label/capital/continent/currency strings."""
    seeds = []
    for r in rows:
        attrs = {k: r[k] for k in ("capital", "continent", "currency") if r.get(k)}
        if len(attrs) < 2:
            continue
        seeds.append(_seed(
            source_name="wikidata", source_kind="verified_label_set",
            source_url=source_url, source_revision="wikidata-2026-12-24",
            retrieved_at=retrieved_at, license_id="CC0-1.0",
            license_evidence_url="https://www.wikidata.org/wiki/Wikidata:Licensing",
            domain="public_knowledge", operation="filter", label=r["label"], attrs=attrs,
            template_id=f"wikidata/filter/{'+'.join(sorted(attrs))}/v1", family="wikidata_country_facts",
        ))
    return seeds


def fetch_wikidata(limit: int = 60, query: str | None = None) -> list[dict[str, Any]]:
    sparql = query or (
        "SELECT ?item ?itemLabel ?capitalLabel ?continentLabel ?currencyLabel WHERE { "
        "?item wdt:P31 wd:Q3624078 . "
        "?item wdt:P30 ?continent . ?item wdt:P38 ?currency . "
        "OPTIONAL { ?item wdt:P36 ?capital . } "
        "SERVICE wikibase:label { bd:serviceParam wikibase:language \"en\". } } LIMIT 500"
    )
    url = "https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(sparql)
    data = fetch_json(url)
    rows: dict[str, dict[str, Any]] = {}
    for b in data.get("results", {}).get("bindings", []):
        item = b["item"]["value"]
        row = rows.setdefault(item, {"label": b["itemLabel"]["value"]})
        for key in ("capital", "continent", "currency"):
            if f"{key}Label" in b:
                row[key] = b[f"{key}Label"]["value"]
    out = wikidata_from_rows(list(rows.values())[:limit], url, "2026-12-24T00:00:00Z")
    # drop ambiguous duplicate labels
    seen: dict[str, int] = {}
    for s in out:
        seen[s["label"]] = seen.get(s["label"], 0) + 1
    return [s for s in out if seen[s["label"]] == 1]


# --------------------------------------------------------------------------- PyPI
def pypi_license_id(info: dict[str, Any]) -> str | None:
    text = " ".join([info.get("license") or ""] + [c for c in info.get("classifiers") or [] if c.startswith("License ::")])
    low = text.lower()
    for name, spdx in (("cc0", "CC0-1.0"), ("apache", "Apache-2.0"), ("mit", "MIT"), ("bsd", "BSD-3-Clause"),
                       ("isc", "ISC"), ("python software foundation", "PSF-2.0")):
        if name in low:
            return spdx
    return None


def pypi_from_payloads(payloads: list[dict[str, Any]], retrieved_at: str) -> list[dict[str, Any]]:
    seeds = []
    for payload in payloads:
        info = payload.get("info") or {}
        lic = pypi_license_id(info)
        if not lic:
            continue
        deps = []
        for req in info.get("requires_dist") or []:
            name = req.split("(")[0].split(";")[0].split("[")[0].strip().replace("_", "-").lower()
            if name and "extra ==" not in req:
                deps.append(name)
        py = (info.get("requires_python") or "").strip() or "unspecified"
        attrs = {"license": lic, "requires_python": py, "dependency": deps[0] if deps else "none"}
        seeds.append(_seed(
            source_name="pypi", source_kind="operational_record",
            source_url=f"https://pypi.org/pypi/{info.get('name', '')}/json",
            source_revision=str(info.get("version", "")), retrieved_at=retrieved_at, license_id=lic,
            license_evidence_url=f"https://pypi.org/project/{info.get('name', '')}/",
            domain="software_engineering", operation="dependency_check", label=str(info.get("name", "")),
            attrs=attrs, template_id="pypi/dependency_check/license+python+dependency/v1",
            family="pypi_package_metadata",
        ))
    return seeds


def fetch_pypi(names: list[str]) -> list[dict[str, Any]]:
    payloads = []
    for name in names:
        try:
            payloads.append(fetch_json(f"https://pypi.org/pypi/{name}/json"))
        except Exception:
            continue
    return pypi_from_payloads(payloads, "2026-12-24T00:00:00Z")


# --------------------------------------------------------------------------- OpenAPI
def openapi_operation_seeds(spec: dict[str, Any], *, source_name: str, source_url: str,
                            source_revision: str, license_id: str, license_evidence_url: str,
                            retrieved_at: str, limit: int = 400) -> list[dict[str, Any]]:
    """One seed per operation, with method / first path segment / required-param presence."""
    seeds = []
    for path, methods in sorted((spec.get("paths") or {}).items()):
        if not isinstance(methods, dict):
            continue
        for method, op in sorted(methods.items()):
            if method.lower() not in {"get", "post", "put", "patch", "delete"} or not isinstance(op, dict):
                continue
            params = op.get("parameters") or []
            required = sorted({p.get("name", "") for p in params if isinstance(p, dict) and p.get("required")})
            segment = [s for s in path.split("/") if s][:1]
            attrs = {
                "method": method.upper(),
                "path_segment": segment[0] if segment else "root",
                "required_param": required[0] if required else "none",
            }
            if len(set(attrs.values())) < 3:
                continue
            label = f"{method.upper()} {path}"
            seeds.append(_seed(
                source_name=source_name, source_kind="api_tool_spec", source_url=source_url,
                source_revision=source_revision, retrieved_at=retrieved_at, license_id=license_id,
                license_evidence_url=license_evidence_url, domain="api_schema", operation="schema_validate",
                label=label, attrs=attrs, template_id=f"{source_name}/schema_validate/method+segment+param/v1",
                family=f"{source_name}_operations",
            ))
            if len(seeds) >= limit:
                return seeds
    return seeds


def kubernetes_definition_seeds(spec: dict[str, Any], *, source_url: str, source_revision: str,
                                license_evidence_url: str, retrieved_at: str, limit: int = 400) -> list[dict[str, Any]]:
    """One seed per schema definition, using required list and property types as constraints."""
    seeds = []
    for name, schema in sorted((spec.get("definitions") or {}).items()):
        if not isinstance(schema, dict):
            continue
        required = schema.get("required") or []
        props = schema.get("properties") or {}
        if not required or not isinstance(props, dict):
            continue
        first = required[0]
        ptype = (props.get(first) or {}).get("type") or "object"
        parts = name.split(".")
        group = parts[3] if len(parts) > 4 else "core"
        attrs = {"api_group": group, "required_field": first, "field_type": ptype}
        seeds.append(_seed(
            source_name="k8s_openapi", source_kind="api_tool_spec", source_url=source_url,
            source_revision=source_revision, retrieved_at=retrieved_at, license_id="Apache-2.0",
            license_evidence_url=license_evidence_url, domain="api_schema", operation="schema_validate",
            label=name, attrs=attrs, template_id="k8s_openapi/schema_validate/group+required+type/v1",
            family="k8s_api_definitions",
        ))
        if len(seeds) >= limit:
            break
    return seeds
