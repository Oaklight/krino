"""Strict public-seed adapters.  Network fetch is separate from parsing."""

from __future__ import annotations

import json
from collections import Counter
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from .schema import PERMISSIVE_SPDX, sha256_json

UA = "krino-v3-seeds/0.1 (public research data assembly)"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch_text(url: str, timeout: float = 30.0) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8")


def fetch_json(url: str, timeout: float = 30.0) -> Any:
    return json.loads(fetch_text(url, timeout))


def _seed(**kw: Any) -> dict[str, Any]:
    required = ("source_name", "source_kind", "source_url", "source_revision", "retrieved_at",
                "license_id", "license_evidence_url", "domain", "operation", "label", "attrs")
    missing = [key for key in required if not kw.get(key)]
    if missing:
        raise ValueError(f"seed missing required provenance: {missing}")
    if kw["license_id"] not in PERMISSIVE_SPDX:
        raise ValueError(f"licence {kw['license_id']!r} is not allowlisted")
    seed = {"source_kind": "operational_record", "license_verdict": "permissive",
            "semantic_complexity": "low", "family": kw["source_name"]}
    seed.update(kw)
    seed.setdefault("template_id", f"{seed['source_name']}/{seed['operation']}/v1")
    seed["seed_id"] = sha256_json({k: seed[k] for k in ("source_name", "source_url", "source_revision", "label", "attrs")})[:24]
    seed["facts"] = {"label": seed["label"], "attrs": dict(seed["attrs"])}
    seed["record_sha256"] = sha256_json({k: v for k, v in seed.items() if k != "record_sha256"})
    return seed


# --------------------------------------------------------------------------- Wikidata
def wikidata_from_rows(rows: list[dict[str, Any]], source_url: str, source_revision: str,
                       retrieved_at: str) -> list[dict[str, Any]]:
    seeds = []
    for row in rows:
        attrs = {key: row[key] for key in ("capital", "continent", "currency") if row.get(key)}
        if len(attrs) < 2:
            continue
        seeds.append(_seed(
            source_name="wikidata", source_kind="verified_label_set", source_url=source_url,
            source_revision=source_revision, retrieved_at=retrieved_at, license_id="CC0-1.0",
            license_evidence_url="https://www.wikidata.org/wiki/Wikidata:Licensing",
            domain="public_knowledge", operation="filter", label=row["label"], attrs=attrs,
            template_id=f"wikidata/filter/{'+'.join(sorted(attrs))}/v1", family="wikidata_country_facts"))
    return seeds


def wikidata_from_payload(data: dict[str, Any], source_url: str, retrieved_at: str,
                          limit: int = 60, source_revision: str | None = None) -> list[dict[str, Any]]:
    collected: dict[str, dict[str, Any]] = {}
    for binding in data.get("results", {}).get("bindings", []):
        item = binding["item"]["value"]
        row = collected.setdefault(item, {"label": binding["itemLabel"]["value"], "values": {}})
        for key in ("capital", "continent", "currency"):
            if f"{key}Label" in binding:
                row["values"].setdefault(key, set()).add(binding[f"{key}Label"]["value"])
    rows = []
    for row in collected.values():
        # Multiple conflicting values are ambiguous, not an invitation to pick the last binding.
        if any(len(values) != 1 for values in row["values"].values()):
            continue
        rows.append({"label": row["label"], **{key: next(iter(values)) for key, values in row["values"].items()}})
    revision = source_revision or "sha256:" + sha256_json(data)
    seeds = wikidata_from_rows(rows[:limit], source_url, revision, retrieved_at)
    labels = {}
    for seed in seeds:
        labels[seed["label"]] = labels.get(seed["label"], 0) + 1
    return [seed for seed in seeds if labels[seed["label"]] == 1]


def fetch_wikidata(limit: int = 60, query: str | None = None) -> list[dict[str, Any]]:
    sparql = query or (
        "SELECT ?item ?itemLabel ?capitalLabel ?continentLabel ?currencyLabel WHERE { "
        "?item wdt:P31 wd:Q3624078 . ?item wdt:P30 ?continent . ?item wdt:P38 ?currency . "
        "OPTIONAL { ?item wdt:P36 ?capital . } "
        "SERVICE wikibase:label { bd:serviceParam wikibase:language \"en\". } } LIMIT 500")
    url = "https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(sparql)
    return wikidata_from_payload(fetch_json(url), url, utcnow(), limit)


# --------------------------------------------------------------------------- PyPI
_CLASSIFIER_LICENCES = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
    "License :: CC0 1.0 Universal (CC0 1.0) Public Domain Dedication": "CC0-1.0",
}
_EXACT_LICENCES = {
    "mit": "MIT", "mit license": "MIT", "apache-2.0": "Apache-2.0", "apache 2.0": "Apache-2.0",
    "apache license 2.0": "Apache-2.0", "apache license, version 2.0": "Apache-2.0",
    "bsd-3-clause": "BSD-3-Clause", "bsd 3-clause": "BSD-3-Clause",
    "bsd-2-clause": "BSD-2-Clause", "bsd 2-clause": "BSD-2-Clause",
    "isc": "ISC", "isc license": "ISC", "cc0-1.0": "CC0-1.0", "cc0": "CC0-1.0",
    "psf-2.0": "PSF-2.0", "python-2.0": "PSF-2.0",
}


def pypi_license_id(info: dict[str, Any]) -> str | None:
    for classifier in info.get("classifiers") or []:
        if classifier in _CLASSIFIER_LICENCES:
            return _CLASSIFIER_LICENCES[classifier]
    text = (info.get("license") or "").strip()
    if not text or len(text) > 80:
        return None
    low = re.sub(r"\s+", " ", text.lower()).strip()
    if any(phrase in low for phrase in ("proprietary", "all rights reserved", "limitations apply", "commercial")):
        return None
    return _EXACT_LICENCES.get(low)


def requirement_name(requirement: str) -> str | None:
    if re.search(r"\bextra\s*==", requirement):
        return None
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    return match.group(1).replace("_", "-").lower() if match else None


def pypi_from_payloads(payloads: list[dict[str, Any]], retrieved_at: str) -> list[dict[str, Any]]:
    seeds = []
    for payload in payloads:
        info = payload.get("info") or {}
        licence = pypi_license_id(info)
        if not licence or not info.get("name") or not info.get("version"):
            continue
        dependencies = [name for name in (requirement_name(req) for req in info.get("requires_dist") or []) if name]
        attrs = {"license": licence, "requires_python": (info.get("requires_python") or "unspecified").strip(),
                 "dependency": dependencies[0] if dependencies else "none"}
        seeds.append(_seed(
            source_name="pypi", source_kind="operational_record",
            source_url=f"https://pypi.org/pypi/{info['name']}/json", source_revision=str(info["version"]),
            retrieved_at=retrieved_at, license_id=licence,
            license_evidence_url=f"https://pypi.org/project/{info['name']}/{info['version']}/",
            domain="software_engineering", operation="dependency_check", label=str(info["name"]), attrs=attrs,
            template_id="pypi/dependency_check/license+python+dependency/v1", family="pypi_package_metadata"))
    return seeds


def fetch_pypi(names: list[str]) -> list[dict[str, Any]]:
    payloads = []
    for name in names:
        try:
            payloads.append(fetch_json(f"https://pypi.org/pypi/{name}/json"))
        except Exception:
            continue
    return pypi_from_payloads(payloads, utcnow())


# --------------------------------------------------------------------------- OpenAPI
def _resolve_ref(spec: dict[str, Any], value: Any) -> Any:
    seen = set()
    while isinstance(value, dict) and "$ref" in value:
        ref = value["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/") or ref in seen:
            return {}
        seen.add(ref)
        target: Any = spec
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return {}
            target = target[part]
        value = target
    return value if isinstance(value, dict) else {}


def operation_parameters(spec: dict[str, Any], path_item: dict[str, Any], operation: dict[str, Any]) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for source in (path_item.get("parameters") or [], operation.get("parameters") or []):
        if not isinstance(source, list):
            continue
        for raw in source:
            param = _resolve_ref(spec, raw)
            name, location = param.get("name"), param.get("in")
            if name and location:
                merged[(str(location), str(name))] = param  # operation-level overrides path-level
    return list(merged.values())


def openapi_operation_seeds(spec: dict[str, Any], *, source_name: str, source_url: str,
                            source_revision: str, license_id: str, license_evidence_url: str,
                            retrieved_at: str, limit: int = 400) -> list[dict[str, Any]]:
    seeds = []
    for path, path_item in sorted((spec.get("paths") or {}).items()):
        path_item = _resolve_ref(spec, path_item)
        if not isinstance(path_item, dict):
            continue
        for method, raw_operation in sorted(path_item.items()):
            if method.lower() not in {"get", "post", "put", "patch", "delete"}:
                continue
            operation = _resolve_ref(spec, raw_operation)
            if not operation:
                continue
            parameters = operation_parameters(spec, path_item, operation)
            required = sorted({str(p["name"]) for p in parameters if p.get("required") is True})
            segment = [part for part in path.split("/") if part][:1]
            attrs = {"method": method.upper(), "path_segment": segment[0] if segment else "root",
                     "required_param": required[0] if required else "none"}
            seeds.append(_seed(
                source_name=source_name, source_kind="api_tool_spec", source_url=source_url,
                source_revision=source_revision, retrieved_at=retrieved_at, license_id=license_id,
                license_evidence_url=license_evidence_url, domain="api_schema", operation="schema_validate",
                label=f"{method.upper()} {path}", attrs=attrs,
                template_id=f"{source_name}/schema_validate/method+segment+param/v1", family=f"{source_name}_operations"))
            if len(seeds) >= limit:
                return seeds
    return seeds


def verify_apache_license(text: str) -> str:
    if "Apache License" not in text or "Version 2.0" not in text[:4096]:
        raise ValueError("licence evidence is not Apache License 2.0")
    return "sha256:" + __import__("hashlib").sha256(text.encode()).hexdigest()


def kubernetes_definition_seeds(spec: dict[str, Any], *, source_url: str, source_revision: str,
                                license_evidence_url: str, license_text: str, retrieved_at: str,
                                limit: int = 400) -> list[dict[str, Any]]:
    licence_revision = verify_apache_license(license_text)
    seeds = []
    for name, schema in sorted((spec.get("definitions") or {}).items()):
        schema = _resolve_ref(spec, schema)
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        if not required or not isinstance(properties, dict):
            continue
        first = required[0]
        prop = _resolve_ref(spec, properties.get(first) or {})
        parts = name.split(".")
        attrs = {"api_group": parts[3] if len(parts) > 4 else "core", "required_field": first,
                 "field_type": prop.get("type") or "object"}
        seeds.append(_seed(
            source_name="k8s_openapi", source_kind="api_tool_spec", source_url=source_url,
            source_revision=source_revision + ";license=" + licence_revision, retrieved_at=retrieved_at,
            license_id="Apache-2.0", license_evidence_url=license_evidence_url,
            domain="api_schema", operation="schema_validate", label=name, attrs=attrs,
            template_id="k8s_openapi/schema_validate/group+required+type/v1", family="k8s_api_definitions"))
        if len(seeds) >= limit:
            break
    return seeds


# --------------------------------------------------------------------------- Google Discovery
def discovery_method_seeds(document: dict[str, Any], *, source_name: str, source_url: str,
                           source_revision: str, retrieved_at: str, limit: int = 5000) -> list[dict[str, Any]]:
    """One seed per Discovery method with resource/method/required-parameter constraints."""
    seeds = []
    resources = document.get("resources") or {}
    for resource_name, resource in sorted(resources.items()):
        for method_name, method in sorted((resource.get("methods") or {}).items()):
            parameters = method.get("parameters") or {}
            required = sorted(name for name, spec in parameters.items()
                              if isinstance(spec, dict) and spec.get("required") is True)
            attrs = {"resource": resource_name, "method": method_name,
                     "http_method": str(method.get("httpMethod") or "UNKNOWN").upper(),
                     "required_param": required[0] if required else "none"}
            path = str(method.get("path") or "")
            seeds.append(_seed(
                source_name=source_name, source_kind="api_tool_spec", source_url=source_url,
                source_revision=source_revision, retrieved_at=retrieved_at, license_id="Apache-2.0",
                license_evidence_url="https://github.com/googleapis/google-api-python-client/blob/main/LICENSE",
                domain="api_schema", operation="schema_validate",
                label=f"{resource_name}.{method_name} {attrs['http_method']} {path}", attrs=attrs,
                template_id=f"{source_name}/schema_validate/resource+method+param/v1",
                family=f"{source_name}_methods"))
            if len(seeds) >= limit:
                return seeds
    return seeds


def discovery_schema_seeds(document: dict[str, Any], *, source_name: str, source_url: str,
                           source_revision: str, retrieved_at: str, limit: int = 5000) -> list[dict[str, Any]]:
    """One seed per Discovery schema with type/required-field/property-type constraints."""
    seeds = []
    for name, schema in sorted((document.get("schemas") or {}).items()):
        if not isinstance(schema, dict):
            continue
        required = schema.get("required") or []
        properties = schema.get("properties") or {}
        if not required or not isinstance(properties, dict):
            continue
        first = required[0]
        prop = properties.get(first) or {}
        attrs = {"schema_type": str(schema.get("type") or "object"),
                 "required_field": first,
                 "field_type": str(prop.get("type") or "object"),
                 "field_format": str(prop.get("format") or "none")}
        seeds.append(_seed(
            source_name=source_name, source_kind="api_tool_spec", source_url=source_url,
            source_revision=source_revision, retrieved_at=retrieved_at, license_id="Apache-2.0",
            license_evidence_url="https://github.com/googleapis/google-api-python-client/blob/main/LICENSE",
            domain="api_schema", operation="schema_validate", label=name, attrs=attrs,
            template_id=f"{source_name}/schema_validate/type+required+format/v1",
            family=f"{source_name}_schemas"))
        if len(seeds) >= limit:
            break
    return seeds


# --------------------------------------------------------------------------- Generic Wikidata entities
def wikidata_entity_seeds(data: dict[str, Any], *, source_name: str, source_url: str,
                          source_revision: str, retrieved_at: str, label_key: str,
                          attribute_keys: dict[str, str], family: str,
                          domain: str = "public_knowledge", operation: str = "filter",
                          limit: int = 5000) -> list[dict[str, Any]]:
    """Build seeds from arbitrary Wikidata bindings while rejecting conflicting values.

    ``attribute_keys`` maps output attribute names to binding keys such as
    ``symbolLabel`` or ``directorLabel``.  Every attribute must have exactly one
    distinct value per entity; ambiguous entities are excluded rather than guessed.
    """
    collected: dict[str, dict[str, Any]] = {}
    for binding in data.get("results", {}).get("bindings", []):
        item = binding.get("item", {}).get("value")
        label = binding.get(label_key, {}).get("value")
        if not item or not label:
            continue
        row = collected.setdefault(item, {"label": label, "values": {}})
        for attr, binding_key in attribute_keys.items():
            value = binding.get(binding_key, {}).get("value")
            if value is not None:
                row["values"].setdefault(attr, set()).add(str(value))
    rows = []
    for row in collected.values():
        if any(len(values) != 1 for values in row["values"].values()):
            continue
        attrs = {attr: next(iter(values)) for attr, values in row["values"].items()}
        if len(attrs) < 2:
            continue
        rows.append({"label": row["label"], "attrs": attrs})
    labels = Counter(row["label"] for row in rows)
    seeds = []
    for row in rows[:limit]:
        if labels[row["label"]] != 1:
            continue
        attrs = row["attrs"]
        seeds.append(_seed(
            source_name=source_name, source_kind="verified_label_set", source_url=source_url,
            source_revision=source_revision, retrieved_at=retrieved_at, license_id="CC0-1.0",
            license_evidence_url="https://www.wikidata.org/wiki/Wikidata:Licensing",
            domain=domain, operation=operation, label=row["label"], attrs=attrs,
            template_id=f"{source_name}/{operation}/{'+'.join(sorted(attrs))}/v1", family=family))
    return seeds
