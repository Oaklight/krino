"""Real-world, non-benchmark source material with machine-checkable facts.

Three public-data domains, each rendered to prose from structured records so the
text and the records agree by construction:

``pkg``      Linux distribution package metadata (name, repo, sizes, dependency
             count, licence) from the public repository database.
``zone``     IANA time zones: UTC offsets in January and July of one year, and
             whether the zone observes daylight saving time.
``unicode``  Unicode characters: code point, name, general category, numeric
             value, mirroring.

No benchmark corpus, benchmark family or benchmark derivative is read here.  The
pools are sampled once with a fixed seed and frozen into ``prompts.jsonl`` so the
bake-off does not depend on the machine that runs it.
"""

from __future__ import annotations

import datetime as dt
import random
import subprocess
import unicodedata
import zoneinfo
from pathlib import Path
from typing import Any

DOMAINS = ("pkg", "zone", "unicode")
YEAR = 2026

_ZONE_TAB = Path("/usr/share/zoneinfo/zone1970.tab")


def _parse_pacman(text: str) -> list[dict[str, Any]]:
    out = []
    for block in text.strip().split("\n\n"):
        rec: dict[str, str] = {}
        for line in block.splitlines():
            if " : " in line:
                key, _, value = line.partition(" : ")
                rec[key.strip()] = value.strip()
        out.append(rec)
    return out


def _kib(value: str) -> float:
    number, unit = value.split()
    scale = {"B": 1 / 1024, "KiB": 1, "MiB": 1024, "GiB": 1024 * 1024}[unit]
    return float(number) * scale


def load_pkg_pool(rng: random.Random, n: int = 160) -> list[dict[str, Any]]:
    """Sample package records from the local copy of the public repository DB."""
    names = subprocess.run(
        ["pacman", "-Sl", "core", "extra"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    pkgs = sorted({line.split()[1] for line in names if len(line.split()) >= 3})
    rng.shuffle(pkgs)
    pool: list[dict[str, Any]] = []
    for batch_start in range(0, len(pkgs), 40):
        info = subprocess.run(
            ["pacman", "-Si", *pkgs[batch_start : batch_start + 40]],
            capture_output=True, text=True,
        ).stdout
        for rec in _parse_pacman(info):
            if not rec.get("Name") or "Installed Size" not in rec:
                continue
            deps = rec.get("Depends On", "None")
            licence = rec.get("Licenses", "None").split()[0]
            if licence == "None" or len(rec.get("Description", "")) < 12:
                continue
            pool.append({
                "name": rec["Name"],
                "version": rec["Version"],
                "repo": rec["Repository"],
                "description": rec["Description"].rstrip("."),
                "license": licence,
                "installed_mib": round(_kib(rec["Installed Size"]) / 1024, 2),
                "download_mib": round(_kib(rec["Download Size"]) / 1024, 2),
                "dependencies": 0 if deps == "None" else len(deps.split()),
            })
        if len(pool) >= n:
            break
    return pool[:n]


def load_zone_pool(rng: random.Random, n: int = 120) -> list[dict[str, Any]]:
    """Time zones with offsets computed from the tz database for one fixed year."""
    jan = dt.datetime(YEAR, 1, 15, 12)
    jul = dt.datetime(YEAR, 7, 15, 12)
    pool = []
    for line in _ZONE_TAB.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        codes, name = cols[0], cols[2]
        try:
            tz = zoneinfo.ZoneInfo(name)
        except zoneinfo.ZoneInfoNotFoundError:
            continue
        off_jan = tz.utcoffset(jan).total_seconds() / 3600
        off_jul = tz.utcoffset(jul).total_seconds() / 3600
        pool.append({
            "zone": name,
            "countries": codes.split(","),
            "january_offset_h": off_jan,
            "july_offset_h": off_jul,
            "observes_dst": off_jan != off_jul,
        })
    rng.shuffle(pool)
    return pool[:n]


_UNICODE_RANGES = ((0x00A1, 0x024F), (0x0370, 0x03FF), (0x0400, 0x04FF), (0x2010, 0x2BFF), (0x0660, 0x0669), (0x00B2, 0x00BE))


def load_unicode_pool(rng: random.Random, n: int = 140) -> list[dict[str, Any]]:
    """Printable, named, non-combining characters from several scripts and blocks."""
    cps = [cp for lo, hi in _UNICODE_RANGES for cp in range(lo, hi + 1)]
    rng.shuffle(cps)
    pool = []
    for cp in cps:
        ch = chr(cp)
        cat = unicodedata.category(ch)
        name = unicodedata.name(ch, "")
        if not name or cat[0] not in "LNSP" or unicodedata.combining(ch):
            continue
        num = unicodedata.numeric(ch, None)
        pool.append({
            "codepoint": f"U+{cp:04X}",
            "char": ch,
            "name": name,
            "category": cat,
            "numeric_value": num,
            "mirrored": bool(unicodedata.mirrored(ch)),
        })
        if len(pool) >= n:
            break
    return pool


def _fmt_off(h: float) -> str:
    sign = "+" if h >= 0 else "-"
    total = round(abs(h) * 60)
    return f"UTC{sign}{total // 60:02d}:{total % 60:02d}"


def render_record(domain: str, rec: dict[str, Any], style: int) -> str:
    """Render one record as prose.  ``style`` varies the phrasing between records."""
    if domain == "pkg":
        deps = f"{rec['dependencies']} runtime dependenc{'y' if rec['dependencies'] == 1 else 'ies'}"
        forms = (
            f"{rec['name']} {rec['version']} ({rec['repo']} repository) - {rec['description']}. "
            f"Installed size {rec['installed_mib']} MiB, download {rec['download_mib']} MiB, "
            f"{deps}, licence {rec['license']}.",
            f"Package {rec['name']}, version {rec['version']}, from {rec['repo']}: {rec['description']}. "
            f"It needs {rec['download_mib']} MiB to download and {rec['installed_mib']} MiB on disk; "
            f"{deps}; licensed {rec['license']}.",
        )
        return forms[style % 2]
    if domain == "zone":
        dst = "observes daylight saving time" if rec["observes_dst"] else "does not observe daylight saving time"
        where = "/".join(rec["countries"])
        forms = (
            f"{rec['zone']} ({where}): {_fmt_off(rec['january_offset_h'])} in January, "
            f"{_fmt_off(rec['july_offset_h'])} in July; {dst}.",
            f"Zone {rec['zone']} covers {where}. Its offset is {_fmt_off(rec['january_offset_h'])} "
            f"on 15 January {YEAR} and {_fmt_off(rec['july_offset_h'])} on 15 July {YEAR}, and it {dst}.",
        )
        return forms[style % 2]
    if domain == "unicode":
        num = "no numeric value" if rec["numeric_value"] is None else f"numeric value {rec['numeric_value']:g}"
        mir = "mirrored in right-to-left text" if rec["mirrored"] else "not mirrored"
        forms = (
            f"{rec['codepoint']} '{rec['char']}' {rec['name']}: general category {rec['category']}, {num}, {mir}.",
            f"Character {rec['char']} ({rec['codepoint']}) is named {rec['name']}. "
            f"Its general category is {rec['category']}; it has {num} and is {mir}.",
        )
        return forms[style % 2]
    raise ValueError(domain)


def render_state(domain: str, records: list[dict[str, Any]], size: str, rng: random.Random) -> str:
    """Render a source passage.  ``long`` adds a heading and a closing note."""
    style = rng.randrange(2)
    lines = [render_record(domain, r, style if size == "short" else style + i) for i, r in enumerate(records)]
    if size == "short":
        return " ".join(lines)
    heading = {
        "pkg": "Excerpt from a package repository listing.",
        "zone": "Excerpt from a time-zone reference table.",
        "unicode": "Excerpt from a character reference sheet.",
    }[domain]
    note = "Entries are listed in no particular order; figures are as published."
    return heading + "\n" + "\n".join(f"- {line}" for line in lines) + "\n" + note
