from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from model.evaluation.candidate_encoding import (
    TEMPLATE_ID,
    TEMPLATE_REVISION,
    encode_candidate_texts,
)
from model.src import candidate_token_cache as cache_mod


class CharTokenizer:
    def __init__(self, merges=("ab", "cd"), normalizer="NFC"):
        self.merges = list(merges)
        self.normalizer = normalizer

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [2 + (byte % 251) for byte in str(text).encode("utf-8")]

    def save_pretrained(self, root):
        root = Path(root)
        (root / "tokenizer.json").write_text(json.dumps({
            "merges": self.merges,
            "normalizer": self.normalizer,
            "model": {"vocab": {"a": 2, "b": 3}},
        }, sort_keys=True))
        (root / "special_tokens.json").write_text('{"pad": 0}\n')


class BoundaryTokenizer(CharTokenizer):
    def encode(self, text, add_special_tokens=False):
        tokens = super().encode(text, add_special_tokens)
        if "Candidates:" in text and "C001." in text:
            return tokens + [999]
        return tokens


def _item(item_id="item-a", k=3, state="State café 雪"):
    return {
        "id": item_id,
        "state": state,
        "instr": "Choose exactly one",
        "texts": [f"candidate {index} α" for index in range(k)],
        "gold": 1,
        "q_type": "choice",
    }


def _binding(tokenizer, items, **overrides):
    values = {
        "tokenizer_id": "fixture/tokenizer",
        "tokenizer_revision": "rev-1",
        "tokenizer_fingerprint_sha256": cache_mod.tokenizer_fingerprint(
            tokenizer, "fixture/tokenizer", "rev-1"
        ),
        "scope_sha256": cache_mod.candidate_scope_sha256(items),
    }
    values.update(overrides)
    return cache_mod.CacheBinding(**values)


def test_ragged_mmap_matches_direct_encoding_and_natural_order_parity(tmp_path: Path):
    tokenizer = CharTokenizer()
    items = [_item("a", 3), _item("b", 1, "a much longer second state"), _item("c", 4)]
    binding = _binding(tokenizer, items)
    manifest = cache_mod.build_cache(tmp_path, binding, items, tokenizer)
    assert manifest["items"] == 3
    assert manifest["sequences"] == 1 + 3 + 1 + 1 + 1 + 4
    assert manifest["verification"]["status"] == "verified"
    assert manifest["verification"]["full"] is True
    directory = cache_mod.cache_directory(tmp_path, binding)
    assert binding.tokenizer_fingerprint_sha256 in directory.parts
    assert binding.scope_sha256 in directory.parts
    assert TEMPLATE_ID in directory.parts
    assert cache_mod._slug(TEMPLATE_REVISION) in directory.parts

    with cache_mod.MMapTokenCache.open(tmp_path, binding) as cache:
        assert len(cache) == 3
        for item in items:
            expected = encode_candidate_texts(tokenizer, item)
            assert cache.get_encoded(item) == expected
            order = list(reversed(range(len(item["texts"]))))
            head, suffixes = cache.get_encoded(item, order)
            assert head == expected[0]
            assert suffixes == [expected[1][index] for index in order]
            direct_head, direct_suffixes = encode_candidate_texts(tokenizer, item)
            assert head == direct_head
            assert suffixes == [direct_suffixes[index] for index in order]
        assert [item.item_id for item in cache.iter_items()] == ["a", "b", "c"]
    assert cache_mod.verify_cache(tmp_path, binding)["sequence_hashes_checked"] is True


def test_open_is_lazy_but_item_and_sequence_hashes_are_checked(tmp_path: Path, monkeypatch):
    tokenizer = CharTokenizer()
    items = [_item("a", 2), _item("b", 3)]
    binding = _binding(tokenizer, items)
    cache_mod.build_cache(tmp_path, binding, items, tokenizer)
    real_hash = cache_mod.sha256_file

    def guarded_hash(path):
        if Path(path).name != cache_mod.INDEX_NAME:
            raise AssertionError(f"unexpected payload hash during open: {path}")
        return real_hash(path)

    monkeypatch.setattr(cache_mod, "sha256_file", guarded_hash)
    cache = cache_mod.MMapTokenCache.open(tmp_path, binding)
    try:
        assert cache.read_item("a").head
        shallow = cache_mod.verify_cache(tmp_path, binding, full=False)
        assert shallow["file_hashes_checked"] is False
        assert shallow["sequence_hashes_checked"] is False
    finally:
        cache.close()
    monkeypatch.setattr(cache_mod, "sha256_file", real_hash)

    directory = cache_mod.cache_directory(tmp_path, binding)
    tokens_path = directory / cache_mod.TOKENS_NAME
    changed = bytearray(tokens_path.read_bytes())
    changed[0] ^= 1
    tokens_path.write_bytes(changed)
    with cache_mod.MMapTokenCache.open(tmp_path, binding) as cache, pytest.raises(
        cache_mod.CacheError, match="sequence hash mismatch"
    ):
        cache.read_item("a")
    with pytest.raises(cache_mod.CacheError, match="file SHA-256 mismatch"):
        cache_mod.verify_cache(tmp_path, binding)


def test_binding_covers_tokenizer_revision_template_and_exact_scope(tmp_path: Path):
    tokenizer = CharTokenizer()
    items = [_item("a", 2)]
    binding = _binding(tokenizer, items)
    cache_mod.build_cache(tmp_path, binding, items, tokenizer)
    base = cache_mod.cache_directory(tmp_path, binding)
    variations = [
        dict(binding.to_dict(), tokenizer_revision="rev-2"),
        dict(binding.to_dict(), template_revision="candidate-v2"),
        dict(binding.to_dict(), tokenizer_fingerprint_sha256="0" * 64),
        dict(binding.to_dict(), scope_sha256="0" * 64),
    ]
    for values in variations:
        other = cache_mod.CacheBinding(**values)
        assert cache_mod.cache_directory(tmp_path, other) != base
        other_directory = cache_mod.cache_directory(tmp_path, other)
        other_directory.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(base, other_directory)
        with pytest.raises(cache_mod.CacheError, match="binding mismatch"):
            cache_mod.MMapTokenCache.open(tmp_path, other)

    changed_items = [_item("a", 2), _item("b", 1)]
    with pytest.raises(cache_mod.CacheError, match="bound scope"):
        cache_mod.build_cache(tmp_path / "wrong-scope", binding, changed_items, tokenizer)
    with pytest.raises(FileExistsError):
        cache_mod.build_cache(tmp_path, binding, items, tokenizer)


def test_tokenizer_fingerprint_hashes_serialization_not_just_name(tmp_path: Path):
    first = CharTokenizer(merges=("ab",), normalizer="NFC")
    second = CharTokenizer(merges=("ab", "cd"), normalizer="NFC")
    third = CharTokenizer(merges=("ab",), normalizer="NFKC")
    fingerprints = {
        cache_mod.tokenizer_fingerprint(tokenizer, "same/id", "same-revision")
        for tokenizer in (first, second, third)
    }
    assert len(fingerprints) == 3
    assert cache_mod.tokenizer_fingerprint(first, "same/id", "other-revision") != cache_mod.tokenizer_fingerprint(
        first, "same/id", "same-revision"
    )

    class Backend:
        def __init__(self, value):
            self.value = value

        def to_str(self):
            return self.value

    class BackendTokenizer:
        def __init__(self, value):
            self.backend_tokenizer = Backend(value)

    assert cache_mod.tokenizer_fingerprint(BackendTokenizer("one"), "id", "rev") != cache_mod.tokenizer_fingerprint(
        BackendTokenizer("two"), "id", "rev"
    )
    with pytest.raises(cache_mod.CacheError, match="not sufficient"):
        cache_mod.tokenizer_fingerprint(object(), "id", "rev")


def test_item_content_and_permutation_validation(tmp_path: Path):
    tokenizer = CharTokenizer()
    item = _item("a", 3)
    binding = _binding(tokenizer, [item])
    cache_mod.build_cache(tmp_path, binding, [item], tokenizer)
    changed = dict(item, texts=["candidate 0 α", "CHANGED", "candidate 2 α"])
    with cache_mod.MMapTokenCache.open(tmp_path, binding) as cache:
        with pytest.raises(cache_mod.CacheError, match="content hash mismatch"):
            cache.get_encoded(changed)
        for order in ([0, 0, 1], [0.0, 1.0, 2.0], [True, 1, 2]):
            with pytest.raises(cache_mod.CacheError, match="permutation"):
                cache.get_encoded(item, order)
        with pytest.raises(KeyError):
            cache.read_item("missing")
    assert cache_mod.candidate_item_sha256(item) != cache_mod.candidate_item_sha256(changed)
    with pytest.raises(cache_mod.CacheError, match="must be a string"):
        cache_mod.candidate_item_identity(dict(item, state=1))
    with pytest.raises(cache_mod.CacheError, match="sequence of strings"):
        cache_mod.candidate_item_identity(dict(item, texts=["a", 1]))
    assert cache_mod.candidate_scope_sha256([item]) != cache_mod.candidate_scope_sha256([changed])


def test_boundary_mismatch_is_never_cached(tmp_path: Path):
    tokenizer = BoundaryTokenizer()
    item = _item("a", 2)
    binding = _binding(tokenizer, [item])
    with pytest.raises(ValueError, match="boundary mismatch"):
        cache_mod.build_cache(tmp_path, binding, [item], tokenizer)
    assert not cache_mod.cache_directory(tmp_path, binding).exists()


def test_index_tampering_and_noncanonical_records_fail_closed(tmp_path: Path):
    tokenizer = CharTokenizer()
    item = _item("a", 2)
    binding = _binding(tokenizer, [item])
    cache_mod.build_cache(tmp_path, binding, [item], tokenizer)
    directory = cache_mod.cache_directory(tmp_path, binding)
    index_path = directory / cache_mod.INDEX_NAME
    original = index_path.read_bytes()
    index_path.write_bytes(original.replace(b'"a"', b'"b"'))
    with pytest.raises(cache_mod.CacheError, match="index.*SHA-256|file SHA-256"):
        cache_mod.MMapTokenCache.open(tmp_path, binding)
    index_path.write_bytes(original)

    items_path = directory / cache_mod.ITEMS_NAME
    items_original = items_path.read_bytes()
    record = json.loads(items_original)
    original_state = record["identity"]["state"]
    record["identity"]["state"] = ("X" * len(original_state.encode("utf-8")))
    changed = (json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    assert len(changed) == len(items_original)
    items_path.write_bytes(changed)
    with cache_mod.MMapTokenCache.open(tmp_path, binding) as cache, pytest.raises(
        cache_mod.CacheError, match="record hash mismatch"
    ):
        cache.read_item("a")
    items_path.write_bytes(items_original)
