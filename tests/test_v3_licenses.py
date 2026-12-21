import json

import pytest

from data.v3 import migrate_v2 as M


def r(i, src="synthetic"):
    return {"id": i, "source": src, "question": {"type": "choice"}}


def test_key_is_seed_domain_for_synthetic_only():
    assert M.license_key(r("synthetic-medical_triage-0040-choice-1")) == "synthetic:medical_triage"
    assert M.license_key(r("synthetic-code_review-0001-para-state-choice-0")) == "synthetic:code_review"
    assert M.license_key(r("x1", "mednli")) == "mednli"


@pytest.mark.parametrize("seed,gen,expect", [
    ("permissive", "permissive", "permissive"),
    ("permissive", "unresolved", "unresolved"),   # generator terms unknown keep the row pending
    ("permissive", None, "unresolved"),           # missing generator verdict is unresolved, never permissive
    ("restrictive", "permissive", "restrictive"),
    ("conditional", "permissive", "conditional"),
    ("permissive", "restrictive", "restrictive"),
])
def test_synthetic_takes_worst_of_seed_and_generator(seed, gen, expect):
    lic = {"synthetic:medical_triage": seed}
    if gen:
        lic["_generator_terms"] = gen
    assert M.resolve_license(r("synthetic-medical_triage-1-choice-0"), lic)[0] == expect


def test_missing_or_unknown_verdict_is_never_admitted():
    assert M.resolve_license(r("a", "mednli"), {})[0] == "unresolved"
    assert M.resolve_license(r("a", "mednli"), {"mednli": "yes please"})[0] == "unresolved"


def test_restrictive_rejects_instead_of_admitting():
    assert M.resolve_license(r("a", "mednli"), {"mednli": "restrictive"})[0] == "restrictive"
    assert M.resolve_license(r("a", "mednli"), {"mednli": "permissive"})[0] == "permissive"


def test_generator_terms_do_not_apply_to_human_sources():
    assert M.resolve_license(r("a", "tabfact"), {"tabfact": "permissive"})[0] == "permissive"


def test_seeded_synthetic_rows_resolve_their_benchmark_seed():
    assert M.seed_source(r("synthetic-financial_analysis-3-choice-0")) == "tabfact"
    assert M.seed_source(r("synthetic-game_strategy-3-choice-0")) is None
    assert M.seed_source(r("x", "mednli")) is None


WORDS = [
    "Alpha zebra quartz maple harbor violin cobalt meadow lantern orchid pepper glacier tunnel marble ember falcon river saddle.",
    "Brisk copper walnut thistle compass nectar plateau saffron dragon willow anchor biscuit canyon pebble velvet monsoon topaz.",
    "Calm indigo ferret oyster ladder summit tapestry rooster nutmeg harvest lagoon cinder paddle mustard cypress ribbon quiver.",
    "Dusty jasmine kettle thunder orchard pigeon marlin clover bonfire spruce tavern walrus gadget saucer meteor fiddle hollow.",
    "Eager lotus magnet cricket window blossom parsley granite voyage turnip lantern foxglove castle bramble mirror pillar dune.",
    "Frosty garnet ladder meadow pocket sorrel tinder umbrella horizon mosaic pelican whistle cobble thimble raven chalk velvet.",
    "Gentle hickory mantle noodle rapids saddle tunic walnut zephyr acorn buckle cargo dimple ember flint gravel hammock iris.",
    "Hasty juniper kiln lemon marble nectar oasis puddle quill rustic sundial tarnish upland vessel wicker yarrow zinc anvil.",
    "Icy jigsaw kayak lilac mango nickel opal prism quartz ripple scarlet tulip umber vortex willow xylophone yonder zircon.",
    "Jolly kernel lumen mosaic nugget onyx plume quiver relic sprout topaz unity velour wander yeoman zenith abbey bobbin.",
    "Keen lagoon mellow nimbus orbit parcel quaint ranger shimmer talon uproar valley whisper yearn zealot amber bishop cedar.",
    "Lively mirage nestle opulent pinnacle quarry ridgeline sentinel timber utopia verdant wharf yonder zodiac atlas beacon cipher.",
]


def _mini_corpus(tmp_path, last_id):
    base = "Package {n}, version 1.0, from extra: tool number {n} for build systems. It needs {n} MiB to download and 9 MiB on disk; 2 runtime dependencies; licensed MIT."
    rows = [{"id": f"p{n}", "source": "pkgsrc", "split": "train", "group": f"g{n}", "provenance": "gold",
             "state": WORDS[n], "question": {"type": "noul", "instructions": f"Is item {n} licensed MIT today?"}, "label": True}
            for n in range(12)]
    rows.append({"id": last_id, "source": "synthetic", "split": "train", "group": "gl", "provenance": "gold",
                 "state": "Completely different last row about zone offsets and daylight saving in Oslo for this regression test only.",
                 "question": {"type": "noul", "instructions": "Does the zone observe daylight saving time?"}, "label": False})
    c = tmp_path / ("corpus_%s.jsonl" % last_id)
    c.write_text("".join(json.dumps(r) + "\n" for r in rows))
    prot = tmp_path / "prot.jsonl"
    prot.write_text(json.dumps({"id": "ref1", "state": "Unrelated protected state about astronomy and star catalogues in the north.",
                                "question": {"type": "noul", "instructions": "Is the star visible?"}, "label": True}) + "\n")
    return c, {"ref": prot}


def test_screen_uses_the_recipe_seed_not_the_last_rows_seed_source(tmp_path):
    from data.v3 import gates as G
    lic = {"pkgsrc": "permissive", "synthetic:code_review": "permissive", "synthetic:game_strategy": "permissive", "_generator_terms": "permissive"}
    out = {}
    for last in ("synthetic-code_review-1-choice-0", "synthetic-game_strategy-1-choice-0"):  # different seed_source for the last row
        c, prot = _mini_corpus(tmp_path, last)
        res = M.screen(c, prot, None, lic, {}, "recipe-seed", 0.5, log=lambda *_: None)
        for r in res["rows"]:
            assert r["split"] == G.global_split(r["cluster_id"], "recipe-seed", 0.5)  # fails if `seed` was rebound
        out[last] = {r["old_id"]: r["split"] for r in res["rows"] if r["old_id"].startswith("p")}
    a, b = out.values()
    assert a == b and a  # the same early rows get the same split whatever the last corpus row is
