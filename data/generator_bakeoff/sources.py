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


def load_zone_pool(rng: random.Random, n: int = 120, year: int = YEAR) -> list[dict[str, Any]]:
    """Time zones with offsets computed from the tz database for one fixed year."""
    jan = dt.datetime(year, 1, 15, 12)
    jul = dt.datetime(year, 7, 15, 12)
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
            "year": year,
        })
    rng.shuffle(pool)
    return pool[:n]


_LEGACY_UNICODE_RANGES = ((0x00A1, 0x024F), (0x0250, 0x02AF), (0x0370, 0x03FF), (0x0400, 0x052F), (0x1E00, 0x1EFF), (0x2010, 0x2BFF), (0x2C00, 0x2DFF), (0xA720, 0xA7FF), (0xAB30, 0xAB6F), (0x0660, 0x0669), (0x06F0, 0x06F9), (0x07C0, 0x07C9), (0x0966, 0x096F), (0x09E6, 0x09EF), (0x0A66, 0x0A6F), (0x0AE6, 0x0AEF), (0x0B66, 0x0B6F), (0x0BE6, 0x0BEF), (0x0C66, 0x0C6F), (0x0CE6, 0x0CEF), (0x0D66, 0x0D6F), (0x0DE6, 0x0DEF), (0x0E50, 0x0E59), (0x0ED0, 0x0ED9), (0x0F20, 0x0F29), (0x1040, 0x1049), (0x17E0, 0x17E9), (0x1810, 0x1819), (0x1946, 0x194F), (0x19D0, 0x19D9), (0x1A80, 0x1A89), (0x1A90, 0x1A99), (0x1B50, 0x1B59), (0x1BB0, 0x1BB9), (0x1C40, 0x1C49), (0x1C50, 0x1C59), (0xA620, 0xA629), (0xA8D0, 0xA8D9), (0xA900, 0xA909), (0xA9D0, 0xA9D9), (0xA9F0, 0xA9F9), (0xAA50, 0xAA59), (0xABF0, 0xABF9), (0xFF10, 0xFF19), (0x00B2, 0x00BE))

# Additional assigned blocks are appended after the legacy pool so existing seeds
# retain their exact records. New work must still exclude every prior prompt.
_ADDITIONAL_UNICODE_RANGES = (
    (0x0021, 0x0040), (0x005B, 0x0060), (0x007B, 0x00A0),
    (0x0591, 0x05F4), (0x0600, 0x0670), (0x0671, 0x06D5), (0x06D6, 0x06FF),
    (0x0700, 0x074F), (0x0750, 0x077F), (0x0780, 0x07BF), (0x07C0, 0x07FF),
    (0x0800, 0x083F), (0x0840, 0x085F), (0x0860, 0x086F), (0x0870, 0x089F),
    (0x08A0, 0x08FF), (0x0900, 0x097F), (0x0980, 0x09FF), (0x0A00, 0x0A7F),
    (0x0A80, 0x0AFF), (0x0B00, 0x0B7F), (0x0B80, 0x0BFF), (0x0C00, 0x0C7F),
    (0x0C80, 0x0CFF), (0x0D00, 0x0D7F), (0x0D80, 0x0DFF), (0x0E00, 0x0E7F),
    (0x0E80, 0x0EFF), (0x0F00, 0x0FFF), (0x1000, 0x109F), (0x10A0, 0x10FF),
    (0x1100, 0x11FF), (0x1200, 0x137F), (0x1380, 0x139F), (0x13A0, 0x13FF),
    (0x1400, 0x167F), (0x1680, 0x169F), (0x16A0, 0x16FF), (0x1700, 0x171F),
    (0x1720, 0x173F), (0x1740, 0x175F), (0x1760, 0x177F), (0x1780, 0x17FF),
    (0x1800, 0x18AF), (0x18B0, 0x18FF), (0x1900, 0x194F), (0x1950, 0x197F),
    (0x1980, 0x19DF), (0x19E0, 0x19FF), (0x1A00, 0x1A1F), (0x1A20, 0x1AAF),
    (0x1AB0, 0x1AFF), (0x1B00, 0x1B7F), (0x1B80, 0x1BBF), (0x1BC0, 0x1BFF),
    (0x1C00, 0x1C4F), (0x1C50, 0x1C7F), (0x1C80, 0x1C8F), (0x1C90, 0x1CBF),
    (0x1CC0, 0x1CCF), (0x1CD0, 0x1CFF), (0x1D00, 0x1D7F), (0x1D80, 0x1DBF),
    (0x1DC0, 0x1DFF), (0x1F00, 0x1FFF), (0x2000, 0x206F), (0x2070, 0x209F),
    (0x20A0, 0x20CF), (0x20D0, 0x20FF), (0x2100, 0x214F), (0x2150, 0x218F),
    (0x2190, 0x21FF), (0x2200, 0x22FF), (0x2300, 0x23FF), (0x2400, 0x243F),
    (0x2440, 0x245F), (0x2460, 0x24FF), (0x2500, 0x257F), (0x2580, 0x259F),
    (0x25A0, 0x25FF), (0x2600, 0x26FF), (0x2700, 0x27BF), (0x27C0, 0x27EF),
    (0x27F0, 0x27FF), (0x2800, 0x28FF), (0x2900, 0x297F), (0x2980, 0x29FF),
    (0x2A00, 0x2AFF), (0x2B00, 0x2BFF), (0x2C60, 0x2C7F), (0x2C80, 0x2CFF),
    (0x2D00, 0x2D2F), (0x2D30, 0x2D7F), (0x2D80, 0x2DDF), (0x2DE0, 0x2DFF),
    (0x2E00, 0x2E7F), (0x2E80, 0x2EFF), (0x2F00, 0x2FDF), (0x2FE0, 0x2FEF),
    (0x2FF0, 0x2FFF), (0x3000, 0x303F), (0x3040, 0x309F), (0x30A0, 0x30FF),
    (0x3100, 0x312F), (0x3130, 0x318F), (0x3190, 0x319F), (0x31A0, 0x31BF),
    (0x31C0, 0x31EF), (0x31F0, 0x31FF), (0x3200, 0x32FF), (0x3300, 0x33FF),
    (0x3400, 0x4DBF), (0x4DC0, 0x4DFF), (0x4E00, 0x9FFF), (0xA000, 0xA48F),
    (0xA490, 0xA4CF), (0xA4D0, 0xA4FF), (0xA500, 0xA63F), (0xA640, 0xA69F),
    (0xA6A0, 0xA6FF), (0xA700, 0xA71F), (0xA800, 0xA82F), (0xA830, 0xA83F),
    (0xA840, 0xA87F), (0xA880, 0xA8DF), (0xA8E0, 0xA8FF), (0xA930, 0xA95F),
    (0xA960, 0xA97F), (0xA980, 0xA9DF), (0xA9E0, 0xA9FF), (0xAA00, 0xAA2F),
    (0xAA30, 0xAA3F), (0xAA40, 0xAA4F), (0xAA60, 0xAA7F), (0xAA80, 0xAADF),
    (0xAAE0, 0xAAFF), (0xAB00, 0xAB2F), (0xAB70, 0xABBF), (0xABC0, 0xABFF),
    (0xAC00, 0xD7AF), (0xD7B0, 0xD7FF), (0xF900, 0xFAFF), (0xFB00, 0xFB4F),
    (0xFB50, 0xFDFF), (0xFE00, 0xFE0F), (0xFE10, 0xFE1F), (0xFE30, 0xFE4F),
    (0xFE50, 0xFE6F), (0xFE70, 0xFEFF), (0xFF00, 0xFFEF), (0xFFF0, 0xFFFF),
    (0x10000, 0x1007F), (0x10080, 0x100FF), (0x10100, 0x1013F), (0x10140, 0x1018F),
    (0x10190, 0x101CF), (0x101D0, 0x101FF), (0x10280, 0x1029F), (0x102A0, 0x102DF),
    (0x102E0, 0x102FF), (0x10300, 0x1032F), (0x10330, 0x1034F), (0x10350, 0x1037F),
    (0x10380, 0x1039F), (0x103A0, 0x103DF), (0x10400, 0x1044F), (0x10450, 0x1047F),
    (0x10480, 0x104AF), (0x104B0, 0x104FF), (0x10500, 0x1052F), (0x10530, 0x1056F),
    (0x10600, 0x1077F), (0x10780, 0x107BF), (0x107C0, 0x107FF), (0x10800, 0x1083F),
    (0x10840, 0x1085F), (0x10860, 0x1087F), (0x10880, 0x108AF), (0x108E0, 0x108FF),
    (0x10900, 0x1091F), (0x10920, 0x1093F), (0x10980, 0x1099F), (0x109A0, 0x109FF),
    (0x10A00, 0x10A5F), (0x10A60, 0x10A7F), (0x10A80, 0x10A9F), (0x10AC0, 0x10AFF),
    (0x10B00, 0x10B3F), (0x10B40, 0x10B5F), (0x10B60, 0x10B7F), (0x10B80, 0x10BAF),
    (0x10C00, 0x10C4F), (0x10C80, 0x10CFF), (0x10D00, 0x10D3F), (0x10E60, 0x10E7F),
    (0x10E80, 0x10EBF), (0x10EC0, 0x10EFF), (0x10F00, 0x10F2F), (0x10F30, 0x10F6F),
    (0x10F70, 0x10FAF), (0x10FB0, 0x10FDF), (0x10FE0, 0x10FFF), (0x11000, 0x1107F),
    (0x11080, 0x110CF), (0x110D0, 0x110FF), (0x11100, 0x1114F), (0x11150, 0x1117F),
    (0x11180, 0x111DF), (0x111E0, 0x111FF), (0x11200, 0x1124F), (0x11280, 0x1128F),
    (0x112A0, 0x112DF), (0x112E0, 0x112FF), (0x11300, 0x1137F), (0x11400, 0x1147F),
    (0x11480, 0x114DF), (0x11580, 0x115FF), (0x11600, 0x1163F), (0x11640, 0x1167F),
    (0x11680, 0x116CF), (0x11700, 0x1173F), (0x11800, 0x1184F), (0x11A00, 0x11A4F),
    (0x11A50, 0x11AAF), (0x11AB0, 0x11ABF), (0x11AC0, 0x11AFF), (0x11B00, 0x11B5F),
    (0x11C00, 0x11C6F), (0x11C70, 0x11CBF), (0x11D00, 0x11D5F), (0x11D60, 0x11DFF),
    (0x11EE0, 0x11EFF), (0x11F00, 0x11F5F), (0x11FB0, 0x11FBF), (0x11FC0, 0x11FFF),
    (0x12000, 0x123FF), (0x12400, 0x1247F), (0x12480, 0x1254F), (0x12530, 0x1257F),
    (0x12580, 0x125FF), (0x12600, 0x1267F), (0x12680, 0x126FF), (0x12700, 0x1274F),
    (0x12750, 0x1277F), (0x12780, 0x127BF), (0x127C0, 0x127FF), (0x12800, 0x1283F),
    (0x12880, 0x128FF), (0x12900, 0x1293F), (0x12940, 0x1295F), (0x12960, 0x129FF),
    (0x12A00, 0x12AFF), (0x12B00, 0x12BFF), (0x12C00, 0x12CFF), (0x12D00, 0x12DFF),
    (0x12E00, 0x12EFF), (0x12F00, 0x12FFF), (0x13000, 0x1342F), (0x13430, 0x1343F),
    (0x13440, 0x1345F), (0x14400, 0x1467F), (0x14680, 0x146FF), (0x16800, 0x16A3F),
    (0x16A40, 0x16A6F), (0x16A70, 0x16ACF), (0x16AD0, 0x16AFF), (0x16B00, 0x16B8F),
    (0x16E40, 0x16E7F), (0x16F00, 0x16F9F), (0x16FE0, 0x16FFF), (0x17000, 0x187FF),
    (0x18800, 0x18AFF), (0x18B00, 0x18CFF), (0x18D00, 0x18D7F), (0x1AFF0, 0x1AFFF),
    (0x1B000, 0x1B0FF), (0x1B100, 0x1B12F), (0x1B130, 0x1B16F), (0x1B170, 0x1B2FF),
    (0x1BC00, 0x1BC9F), (0x1BCA0, 0x1BCAF), (0x1CF00, 0x1CFCF), (0x1D000, 0x1D0FF),
    (0x1D100, 0x1D1FF), (0x1D200, 0x1D24F), (0x1D2C0, 0x1D2DF), (0x1D2E0, 0x1D2FF),
    (0x1D300, 0x1D35F), (0x1D360, 0x1D37F), (0x1D400, 0x1D7FF), (0x1D800, 0x1DAAF),
    (0x1DF00, 0x1DFFF), (0x1E000, 0x1E02F), (0x1E030, 0x1E08F), (0x1E100, 0x1E14F),
    (0x1E290, 0x1E2BF), (0x1E2C0, 0x1E2FF), (0x1E4D0, 0x1E4FF), (0x1E5D0, 0x1E5FF),
    (0x1E7E0, 0x1E7FF), (0x1E800, 0x1E8DF), (0x1E8E0, 0x1E8FF), (0x1E900, 0x1E95F),
    (0x1EE00, 0x1EEFF), (0x1F000, 0x1F02F), (0x1F030, 0x1F09F), (0x1F0A0, 0x1F0FF),
    (0x1F100, 0x1F1FF), (0x1F200, 0x1F2FF), (0x1F300, 0x1F5FF), (0x1F600, 0x1F64F),
    (0x1F680, 0x1F6FF), (0x1F700, 0x1F77F), (0x1F780, 0x1F7FF), (0x1F800, 0x1F8FF),
    (0x1F900, 0x1F9FF), (0x1FA00, 0x1FA6F), (0x1FA70, 0x1FAFF), (0x1FB00, 0x1FBFF),
    (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF),
    (0x2CEB0, 0x2EBEF), (0x2EBF0, 0x2EE5F), (0x2F800, 0x2FA1F), (0x30000, 0x3134F),
    (0x31350, 0x323AF), (0xE0000, 0xE007F), (0xE0100, 0xE01EF),
)

_UNICODE_RANGES = _LEGACY_UNICODE_RANGES + _ADDITIONAL_UNICODE_RANGES


def load_unicode_pool(rng: random.Random, n: int = 140) -> list[dict[str, Any]]:
    """Printable, named, non-combining characters from several scripts and blocks."""
    legacy_cps = list({cp for lo, hi in _LEGACY_UNICODE_RANGES for cp in range(lo, hi + 1)})
    rng.shuffle(legacy_cps)
    pool = []
    for cp in legacy_cps:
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
            return pool
    # Only requests beyond the legacy eligible pool consume additional RNG.
    # This preserves records, rendered prompts, and caller RNG for legacy calls.
    additional_cps = list({cp for lo, hi in _ADDITIONAL_UNICODE_RANGES for cp in range(lo, hi + 1)} - set(legacy_cps))
    rng.shuffle(additional_cps)
    for cp in additional_cps:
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
        year = rec.get("year", YEAR)
        forms = (
            f"{rec['zone']} ({where}): {_fmt_off(rec['january_offset_h'])} in January, "
            f"{_fmt_off(rec['july_offset_h'])} in July; {dst}.",
            f"Zone {rec['zone']} covers {where}. Its offset is {_fmt_off(rec['january_offset_h'])} "
            f"on 15 January {year} and {_fmt_off(rec['july_offset_h'])} on 15 July {year}, and it {dst}.",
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
