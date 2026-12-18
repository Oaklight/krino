"""The panel-2 trainer's plan reader: options, gold, and the split field."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from model.scripts.train_panel2_lora import (  # noqa: E402
    agree_plan,
    batch_indices,
    cap_rows,
    check_shared_non_negative,
    build_rows,
    load_plan_rows,
    parse_prompt_text,
    read_plan,
    reduce_gradients,
    shard_and_steps,
    split_by_token_budget,
    step_plan,
)

PREFIX = "State: A situation.\nQuestion: Is it true?\n"
CHOICE_PREFIX = "State: A situation.\nQuestion: Which one?\n"


def _write(tmp_path, records, name="plan.jsonl"):
    path = tmp_path / name
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


def _bytes(tmp_path, records, name="plan.jsonl"):
    """The plan's bytes, which is what the reader takes."""
    return _write(tmp_path, records, name).read_bytes()


def _record(row_id, option_index, label, q_type, prefix, option, n_options,
            split="train", field="internal_split", polarity=None):
    payload = {
        "row_id": row_id, "option_index": option_index, "label": label,
        "q_type": q_type, "n_options": n_options, "prefix": prefix,
        "suffix": f"Option: {option}\nDoes this option correctly answer the "
                  "question? Answer:",
        "answerable": True, "source": "corpus", "split": split,
        "state_key": "k", "group": None, "text": prefix,
    }
    if field == "internal_split":
        payload["internal_split"] = split
    if polarity is not None:
        payload["polarity"] = polarity
    return payload


def test_parse_prompt_text_splits_state_and_instructions():
    state, instructions = parse_prompt_text(PREFIX)
    assert state == "A situation."
    assert instructions == "Is it true?"


def test_choice_row_keeps_option_order_and_the_gold_index(tmp_path):
    records = [
        _record("corpus:a", 0, 0, "choice", CHOICE_PREFIX, "First.", 3),
        _record("corpus:a", 1, 1, "choice", CHOICE_PREFIX, "Second.", 3),
        _record("corpus:a", 2, 0, "choice", CHOICE_PREFIX, "Third.", 3),
    ]
    rows, split_field, _ = build_rows(_bytes(tmp_path, records),
                                      plan_unpermuted_noul=True)
    assert split_field == "internal_split"
    (row,) = rows
    assert row.texts == ["First.", "Second.", "Third."]
    assert row.gold == 1
    assert row.codes == ["A", "B", "C"]
    assert row.split == "train"


def test_noul_gold_reads_the_option_role_not_its_position(tmp_path):
    # The role marker survives a permutation; the plan position does not.
    permuted = [
        _record("corpus:b", 0, 0, "noul", PREFIX, "It does not.", 2,
                polarity="false"),
        _record("corpus:b", 1, 1, "noul", PREFIX, "It holds.", 2,
                polarity="true"),
    ]
    rows, _, _ = build_rows(_bytes(tmp_path, permuted), noul_gold="role")
    (row,) = rows
    assert row.texts == ["no", "yes"]
    assert row.gold == 1, "the gold option is the true wording, so 'yes' is gold"

    negated = [
        _record("corpus:c", 0, 1, "noul", PREFIX, "It does not.", 2,
                polarity="false"),
        _record("corpus:c", 1, 0, "noul", PREFIX, "It holds.", 2,
                polarity="true"),
    ]
    rows, _, _ = build_rows(_bytes(tmp_path, negated, "plan2.jsonl"),
                            noul_gold="role")
    assert rows[0].gold == 0


def test_the_default_reads_position_and_says_so(tmp_path):
    # The v3 plan keeps criteria-bearing noul rows unpermuted, so position is
    # the default; the payload records which mode produced the gold.
    records = [
        _record("corpus:d", 0, 1, "noul", PREFIX, "It holds.", 2),
        _record("corpus:d", 1, 0, "noul", PREFIX, "It does not.", 2),
    ]
    rows, _, _ = build_rows(_bytes(tmp_path, records),
                            plan_unpermuted_noul=True)
    assert rows[0].gold == 1


def test_noul_role_mode_refuses_a_plan_without_the_marker(tmp_path):
    records = [
        _record("corpus:e", 0, 1, "noul", PREFIX, "It holds.", 2),
        _record("corpus:e", 1, 0, "noul", PREFIX, "It does not.", 2),
    ]
    with pytest.raises(ValueError, match="no polarity marker"):
        build_rows(_bytes(tmp_path, records), noul_gold="role")


def test_position_mode_requires_the_unpermuted_contract(tmp_path):
    # The assumption must be stated on the command line, not inherited from a
    # default: a permuted plan would invert every noul gold silently.
    records = [
        _record("corpus:p", 0, 1, "noul", PREFIX, "It holds.", 2),
        _record("corpus:p", 1, 0, "noul", PREFIX, "It does not.", 2),
    ]
    with pytest.raises(ValueError, match="left criteria-bearing noul rows unpermuted"):
        build_rows(_bytes(tmp_path, records))


def test_rows_the_plan_masks_are_excluded_and_counted(tmp_path):
    masked = _record("corpus:m", 0, 0, "choice", CHOICE_PREFIX, "Only.", 2)
    masked["answerable"] = False
    kept = [
        _record("corpus:k", 0, 1, "choice", CHOICE_PREFIX, "First.", 2),
        _record("corpus:k", 1, 0, "choice", CHOICE_PREFIX, "Second.", 2),
    ]
    rows, _, masked_count = build_rows(_bytes(tmp_path, [masked, *kept]),
                                       plan_unpermuted_noul=True)
    assert masked_count == 1
    assert [row.row_id for row in rows] == ["corpus:k"]


def test_criteria_less_noul_row_reads_its_polarity_from_the_single_prompt(tmp_path):
    text = "State: A situation.\nQuestion: Is it true?\nAnswer:"
    record = _record("corpus:f", 0, 1, "noul", "", "", 1)
    record["prefix"] = ""
    record["suffix"] = text
    rows, _, _ = build_rows(_bytes(tmp_path, [record]), plan_unpermuted_noul=True)
    (row,) = rows
    assert row.state == "A situation."
    assert row.instructions == "Is it true?"
    assert row.texts == ["no", "yes"]
    assert row.gold == 1


def test_a_v2_plan_without_internal_split_falls_back_to_its_split_field(tmp_path):
    record = _record("corpus:g", 0, 1, "choice", CHOICE_PREFIX, "Only.", 2,
                     field="split")
    rows, split_field, _ = build_rows(_bytes(tmp_path, [record]),
                                      plan_unpermuted_noul=True)
    assert split_field == "split"
    assert rows[0].split == "train"


def test_a_record_without_any_split_field_is_an_error(tmp_path):
    record = _record("corpus:h", 0, 1, "choice", CHOICE_PREFIX, "Only.", 2)
    del record["split"]
    del record["internal_split"]
    with pytest.raises(ValueError, match="neither split field"):
        build_rows(_bytes(tmp_path, [record]), plan_unpermuted_noul=True)


def test_a_plan_that_mixes_split_fields_is_an_error(tmp_path):
    first = _record("corpus:i", 0, 1, "choice", CHOICE_PREFIX, "Only.", 2)
    second = _record("corpus:j", 0, 1, "choice", CHOICE_PREFIX, "Only.", 2,
                     field="split")
    with pytest.raises(ValueError, match="mixes"):
        build_rows(_bytes(tmp_path, [first, second]),
                   plan_unpermuted_noul=True)


def test_every_rank_takes_the_same_number_of_steps_on_an_uneven_plan():
    """12,290 rows over 8 ranks: 1,537 and 1,536 rows must give one step count.

    A rank that runs one step fewer enters the epoch-end statistics
    all-reduce while its peers are still in a gradient all-reduce; the two
    pair, and the run hangs for ten minutes before the watchdog kills it.
    """
    n_rows, world, batch_rows = 12290, 8, 8
    steps, shard_rows = step_plan(n_rows, world, batch_rows)
    assert (steps, shard_rows) == (193, 1537)
    lengths = [len(range(rank, n_rows, world)) for rank in range(world)]
    assert sorted(set(lengths)) == [1536, 1537]
    # The shared step count must cover the longest shard, or the long ranks
    # would still need a step the short ranks never take.
    assert steps == max(math.ceil(length / batch_rows) for length in lengths)


def test_a_negative_cross_entropy_is_refused_with_rank_and_step():
    with pytest.raises(SystemExit, match=r"rank 3 step 7: mean loss is -0.0018"):
        check_shared_non_negative(-0.0018, "mean loss", 3, 1, "cpu", step=7)
    with pytest.raises(SystemExit, match="cannot be a cross-entropy mean"):
        check_shared_non_negative(float("nan"), "frozen sample CE", 0, 1, "cpu")


def test_a_zero_or_positive_cross_entropy_passes():
    assert check_shared_non_negative(0.0, "mean loss", 0, 1, "cpu") == 0.0
    assert check_shared_non_negative(2.5, "mean loss", 0, 1, "cpu") == 2.5


def test_another_ranks_failure_stops_this_rank_too(monkeypatch):
    """The verdict is reduced, so a rank with a healthy value still exits.

    One rank's pairing bug must not leave seven ranks training on into the
    next collective.
    """
    import torch.distributed as dist

    def all_reduce(tensor, op=None):
        tensor.add_(1.0)

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    with pytest.raises(SystemExit, match=r"1 rank\(s\) failed"):
        check_shared_non_negative(1.0, "mean loss", 0, 2, "cpu", step=7)


def test_fewer_rows_than_ranks_is_refused_before_the_loop():
    """4 rows over 8 ranks: some shards are empty, so every rank refuses.

    Both inputs are identical on every rank, so this check fails the same way
    everywhere instead of leaving one rank dividing by zero while the rest
    wait in a collective.
    """
    with pytest.raises(SystemExit, match="cannot be spread over 8 ranks"):
        shard_and_steps(list(range(4)), 0, 8, 2)


def test_a_healthy_rank_does_not_name_its_own_value_as_the_offender(monkeypatch):
    """The abort must not claim this rank's value is bad when it is not."""
    import torch.distributed as dist

    def all_reduce(tensor, op=None):
        tensor.add_(1.0)

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    with pytest.raises(SystemExit) as raised:
        check_shared_non_negative(1.25, "mean loss", 0, 2, "cpu", step=7)
    message = str(raised.value)
    assert "healthy here (1.2500)" in message
    assert "another rank" in message
    assert "1 rank(s) failed" in message


def _fake_training_modules(module, monkeypatch):
    """Patch every seam main touches so its own loop runs on CPU."""
    import torch

    class FakeTokenizer:
        def __call__(self, text, return_tensors=None, add_special_tokens=False,
                     padding=False):
            texts = [text] if isinstance(text, str) else list(text)
            # Width depends on the text, so a chunk of unequal rows pads; the
            # 8-token floor keeps the spread inside the chunker's 1.25 ratio
            # for rows two apart, which the payload test relies on.
            widths = [8 + len(item) % 3 for item in texts]
            width = max(widths)
            ids = torch.zeros(len(texts), width, dtype=torch.long)
            mask = torch.zeros(len(texts), width, dtype=torch.long)
            for index, item_width in enumerate(widths):
                ids[index, width - item_width:] = 1
                mask[index, width - item_width:] = 1
            if return_tensors is None:
                # The trainer counts a prompt with len(input_ids), so the
                # tensor-free call must return the id list, as a real
                # tokenizer does.
                single = isinstance(text, str)
                return {"input_ids": ids[0].tolist() if single else ids.tolist(),
                        "attention_mask": (mask[0].tolist() if single
                                           else mask.tolist())}
            return {"input_ids": ids, "attention_mask": mask}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.forwards = 0

        def forward(self, input_ids=None, attention_mask=None,
                    position_ids=None, **kwargs):
            self.forwards += 1
            # Must depend on a parameter or backward has nothing to do.
            batch, width = input_ids.shape
            logits = torch.zeros(batch, width, 200) + self.weight * 0.0
            return types.SimpleNamespace(logits=logits)

        def train(self, mode=True):
            return self

        def eval(self):
            return self

    fake = FakeModel()
    fake.tokenizer = FakeTokenizer()
    monkeypatch.setattr(module, "load_causal_lm",
                        lambda *a, **k: (fake, fake.tokenizer))
    monkeypatch.setattr(module, "inject_lora", lambda *a, **k: 0)
    monkeypatch.setattr(
        module, "code_token_ids",
        lambda tokenizer, codes, form: ({code: index for index, code in enumerate(codes)}, []))
    def fake_evaluate(model, tokenizer, rows, code_ids, device, limit=None):
        # The same shape as the real evaluate, without a forward: the bins and
        # their composition over the non-synthetic rows, so the payload wiring
        # is exercised. The filter itself is tested directly, on the real
        # evaluate, above.
        bins, bin_sources = {}, {"by_source": {}, "by_type": {}}
        for row in (rows[:limit] if limit else rows):
            if row.source == "synthetic":
                continue
            bins.setdefault(f"{row.q_type}|2", {}).setdefault(
                "5", [0, 0])[0] += 1
            by_source = bin_sources["by_source"]
            by_source[row.source] = by_source.get(row.source, 0) + 1
            by_type = bin_sources["by_type"]
            by_type[row.q_type] = by_type.get(row.q_type, 0) + 1
        return {"all": [0, 0]}, [], bins, bin_sources

    monkeypatch.setattr(module, "evaluate", fake_evaluate)
    monkeypatch.setattr(module, "evaluate_jevbench",
                        lambda *a, **k: {"items": [], "by_tier_natural": {}})
    monkeypatch.setattr(module.torch, "save", lambda *a, **k: None)
    monkeypatch.setattr(module.dist, "init_process_group", lambda *a, **k: None)
    monkeypatch.setattr(module.dist, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(module.dist, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(module.dist, "destroy_process_group", lambda *a, **k: None)
    monkeypatch.setattr(
        module.dist, "all_gather_object",
        lambda output, value: output.__setitem__(slice(None), [value] * len(output)))
    # One process standing in for the whole world. The slots differ by rank
    # index, so the spread a test sees is non-zero: a fake that agreed with
    # itself would let a derived value slip into the phase totals unnoticed.
    monkeypatch.setattr(
        module.dist, "all_gather",
        lambda output, tensor, *a, **k: [
            item.fill_(float(tensor.item()) + index)
            for index, item in enumerate(output)])
    return fake


def test_full_ft_main_adapts_nothing_and_still_steps(tmp_path, monkeypatch):
    """--full-ft must skip the adapter and train the model it loaded."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:f{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(6) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    adapted = []
    monkeypatch.setattr(module, "inject_lora",
                        lambda *a, **k: adapted.append(1) or 0)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2", "--full-ft",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
    ])
    assert module.main() == 0
    assert adapted == [], "full fine-tuning must not inject a LoRA adapter"
    # 2 per-row frozen-sample forwards under no_grad + 3 steps of 2 rows.
    assert fake.forwards == 8


def test_full_ft_low_precision_uses_fp32_master_and_records_state(tmp_path,
                                                                   monkeypatch):
    """Full-FT bf16 weights must step through fp32 masters, not bf16 AdamW."""
    import torch

    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:bf{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    fake.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0.01", "--epochs", "1", "--batch-rows", "2", "--full-ft",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    precision = payload["optimizer_precision"]
    assert precision["mode"] == "fp32-master"
    assert precision["optimizer_state_dtype"] == "float32"
    assert precision["master_parameter_count"] == 1
    assert payload["optimizer_state_dtypes"] == ["torch.float32"]
    assert fake.weight.dtype == torch.bfloat16


def test_main_takes_the_shared_step_count_from_its_own_loop(tmp_path, monkeypatch):
    """Runs main() itself at a rank whose shard is short.

    10 rows over 4 ranks: rank 2 holds 2 rows. The shared count is 2 steps;
    a count derived from ``len(shard)`` would be 1. The fake model counts
    forwards: rank 2's shard of the 2-row frozen sample is empty (rows are
    dealt ``sample[rank::world]``), so it issues 0 frozen forwards plus 2
    steps x 2 rows, and a reversion to replicated frozen forwards would add
    2 and change the number this test sees.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:r{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(10) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "4", "--rank", "2",
        "--device", "cpu", "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
    ])
    assert module.main() == 0
    assert fake.forwards == 4, (
        "rank 2 has no frozen-sample rows plus two steps of two rows")


def test_gradients_are_reduced_in_buckets_and_averaged(monkeypatch):
    """Two replicas, two parameters, one bucket: the mean, not the sum."""
    import torch
    import torch.distributed as dist

    calls = []

    def all_reduce(tensor, op=None):
        calls.append(tensor.numel())
        tensor.mul_(2)  # the other replica holds identical gradients

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    first = torch.nn.Parameter(torch.zeros(4))
    first.grad = torch.full((4,), 3.0)
    second = torch.nn.Parameter(torch.zeros(2))
    second.grad = torch.full((2,), -1.5)

    count = reduce_gradients([first, second], 2, bucket_bytes=1 << 20)

    assert count == 1, "both parameters fit one bucket"
    assert calls == [6], "one collective over the flat buffer"
    assert torch.equal(first.grad, torch.full((4,), 3.0))
    assert torch.equal(second.grad, torch.full((2,), -1.5))


def test_a_small_bucket_makes_one_collective_per_group_of_parameters(monkeypatch):
    import torch
    import torch.distributed as dist

    calls = []

    def all_reduce(tensor, op=None):
        calls.append(tensor.numel())

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    params = []
    for _ in range(3):
        param = torch.nn.Parameter(torch.zeros(8))
        param.grad = torch.ones(8)
        params.append(param)

    count = reduce_gradients(params, 2, bucket_bytes=1)
    assert count == len(calls) == 3
    assert calls == [8, 8, 8]


def test_a_rank_with_one_replica_reduces_nothing(monkeypatch):
    import torch
    import torch.distributed as dist

    calls = []
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **k: calls.append(1))
    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.ones(2)
    assert reduce_gradients([param], 1) == 0
    assert calls == []


def test_the_token_budget_splits_a_step_without_dropping_rows():
    rows = [object() for _ in range(4)]
    counts = {id(rows[0]): 300, id(rows[1]): 300, id(rows[2]): 100, id(rows[3]): 400}
    chunks = split_by_token_budget(rows, counts, 500)
    assert [len(chunk) for chunk in chunks] == [1, 2, 1]
    assert sum(len(chunk) for chunk in chunks) == 4
    assert split_by_token_budget(rows, counts, 0) == [rows]


def test_the_row_cap_skips_and_counts_the_long_rows():
    rows = [object() for _ in range(4)]
    counts = {id(rows[0]): 100, id(rows[1]): 5000, id(rows[2]): 4096, id(rows[3]): 8000}
    kept, skipped, longest = cap_rows(rows, counts, 4096)
    assert kept == [rows[0], rows[2]], "the cap is inclusive"
    assert skipped == 2
    assert longest == 8000, "the report names the longest row it dropped"


def test_evaluate_reports_calibration_bins_that_add_up(tmp_path):
    """Every scored row lands in exactly one (type, K, decile) bin."""
    import torch

    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:e{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(2) for option in (0, 1)
    ]
    rows, _, _ = build_rows(_bytes(tmp_path, records), plan_unpermuted_noul=True)

    class FakeTokenizer:
        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            return {"input_ids": torch.zeros(1, 2, dtype=torch.long)}

    class FakeModel(torch.nn.Module):
        def forward(self, input_ids=None, **kwargs):
            return types.SimpleNamespace(logits=torch.zeros(1, 1, 200))

        def train(self, mode=True):
            return self

        def eval(self):
            return self

    from model.scripts.train_panel2_lora import CODES

    code_ids = {code: index for index, code in enumerate(CODES)}
    counts, per_item, bins, bin_sources = module.evaluate(
        FakeModel(), FakeTokenizer(), rows, code_ids, "cpu")
    total = sum(slot[0] for cell in bins.values() for slot in cell.values())
    correct = sum(slot[1] for cell in bins.values() for slot in cell.values())
    assert total == len(rows) == 2
    assert correct == counts["all"][0]
    assert sum(bin_sources["by_source"].values()) == total


def test_only_benchmark_rows_enter_the_calibration_bins(tmp_path):
    """Benchmark rows from three families count; synthetic rows do not.

    The LoRA arms' ECE is scored later over the 9,923 benchmark val rows only;
    the eval plan's val split is 31,948 synthetic rows on top of that. A test
    with one benchmark family and one synthetic family would still pass if the
    filter dropped every family but the first, so the plan here carries two
    benchmark families and one synthetic one.
    This is the mutation check for the filter: with it removed the bin total
    becomes 6 and the test goes red.
    """
    import torch

    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = []
    for index in range(2):
        for option in (0, 1):
            records.append(_record(f"corpus:bench{index}", option,
                                   1 if option == 0 else 0, "choice",
                                   CHOICE_PREFIX, f"Option {option}.", 2))
    for index in range(2):
        for option in (0, 1):
            records.append(_record(f"corpus:typed_decisions-t{index}", option,
                                   1 if option == 0 else 0, "choice",
                                   CHOICE_PREFIX, f"Option {option}.", 2))
    for index in range(2):
        for option in (0, 1):
            records.append(_record(f"corpus:synthetic-s{index}", option,
                                   1 if option == 0 else 0, "choice",
                                   CHOICE_PREFIX, f"Option {option}.", 2))
    rows, _, _ = build_rows(_bytes(tmp_path, records), plan_unpermuted_noul=True)
    sources = sorted({row.source for row in rows})
    assert "synthetic" in sources and "typed_decisions" in sources
    assert len(sources) == 4

    class FakeTokenizer:
        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            return {"input_ids": torch.zeros(1, 2, dtype=torch.long)}

    class FakeModel(torch.nn.Module):
        def forward(self, input_ids=None, **kwargs):
            return types.SimpleNamespace(logits=torch.zeros(1, 1, 200))

        def train(self, mode=True):
            return self

        def eval(self):
            return self

    from model.scripts.train_panel2_lora import CODES

    code_ids = {code: index for index, code in enumerate(CODES)}
    counts, per_item, bins, bin_sources = module.evaluate(
        FakeModel(), FakeTokenizer(), rows, code_ids, "cpu")
    total = sum(slot[0] for cell in bins.values() for slot in cell.values())
    assert len(rows) == 6
    assert counts["all"][1] == 6, "accuracy still counts every row"
    assert total == 4, "both benchmark families may enter the bins, synthetic may not"
    # The composition is the evidence for that total: it names the families
    # that entered. bench0 and bench1 are two families under the row-id rule,
    # so each contributes its one row.
    assert bin_sources["by_source"] == {"bench0": 1, "bench1": 1,
                                        "typed_decisions": 2}
    assert bin_sources["by_type"] == {"choice": 4}
    assert "synthetic" not in bin_sources["by_source"]


def test_every_rank_gets_the_same_steps_from_its_own_shard():
    """The wiring, not just the helper: the count must not come from the shard.

    This is the mutation check for the hang. If the step count is taken from
    ``len(shard)`` the two long ranks get 193 steps and the six short ones
    192, and the collectives desynchronise.
    """
    rows = list(range(12290))
    counts = {shard_and_steps(rows, rank, 8, 8)[1] for rank in range(8)}
    assert counts == {193}


def test_step_plan_of_a_divisible_plan_matches_the_old_count():
    assert step_plan(19392, 8, 8) == (303, 2424)
    assert step_plan(19392, 1, 8) == (2424, 19392)


def test_a_short_shard_wraps_its_last_batch_instead_of_dropping_it():
    # The 193rd batch starts at position 1,536 in a 1,536-row shard, so it
    # wraps to the first eight rows rather than being empty.
    indices = batch_indices(193, 8, 1536)
    assert indices == list(range(8))
    assert all(index < 1536 for index in indices), "every index must address the shard"
    assert batch_indices(1, 8, 1536) == list(range(8))


def _choice_plan(tmp_path, name="plan.jsonl"):
    return _write(tmp_path, [_record("corpus:n", 0, 1, "choice", CHOICE_PREFIX,
                                     "Only.", 2)])


def test_the_plan_reads_to_its_own_bytes_and_digest(tmp_path):
    path = _choice_plan(tmp_path)
    data, digest, error = read_plan(path, None, "plan")
    assert error is None
    assert data == path.read_bytes()
    assert len(digest) == 64


def test_the_pinned_digest_accepts_the_real_file(tmp_path):
    path = _choice_plan(tmp_path)
    digest = read_plan(path, None, "plan")[1]
    # The run logs print the first 16 characters; that form must also match.
    for pinned in (digest[:16], digest):
        rows, split_field, masked, seen = load_plan_rows(
            path, pinned, "plan", plan_unpermuted_noul=True
        )
        assert seen == digest
        assert len(rows) == 1 and split_field == "internal_split" and masked == 0


def test_a_different_digest_stops_before_any_row_is_read(tmp_path):
    path = _choice_plan(tmp_path)
    with pytest.raises(SystemExit, match="does not match the expected"):
        load_plan_rows(path, "0" * 64, "plan", plan_unpermuted_noul=True)


def test_a_fragment_too_short_is_refused_before_the_file_is_read(tmp_path, monkeypatch):
    path = _choice_plan(tmp_path)
    reads = []
    real_read_bytes = pathlib.Path.read_bytes

    def counting_read_bytes(self):
        reads.append(self)
        return real_read_bytes(self)

    monkeypatch.setattr(pathlib.Path, "read_bytes", counting_read_bytes)
    with pytest.raises(SystemExit, match="shorter than 16"):
        load_plan_rows(path, "abc", "plan", plan_unpermuted_noul=True)
    assert reads == [], "the fragment must be rejected without opening the file"


def test_the_pin_fails_before_the_bytes_are_parsed(tmp_path):
    """A wrong pin on unparseable bytes must report the pin, not the parse.

    This is the mutation check for the ordering: if the parse is moved above
    the check, the file below raises JSONDecodeError and this test goes red.
    """
    path = tmp_path / "garbage.jsonl"
    path.write_bytes(b"{not json\n")
    with pytest.raises(SystemExit, match="does not match the expected"):
        load_plan_rows(path, "0" * 64, "plan", plan_unpermuted_noul=True)


def test_the_plan_is_read_once_and_parsed_from_the_hashed_bytes(tmp_path, monkeypatch):
    """No second open: the bytes hashed are the bytes parsed.

    Counting reads and opens catches a reader that takes a path and reopens
    it, which would let the two see different files.
    """
    path = _choice_plan(tmp_path)
    digest = read_plan(path, None, "plan")[1]
    reads = []
    opens = []

    real_read_bytes = pathlib.Path.read_bytes
    real_open = pathlib.Path.open

    def counting_read_bytes(self):
        reads.append(self)
        return real_read_bytes(self)

    def counting_open(self, *args, **kwargs):
        opens.append(self)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_bytes", counting_read_bytes)
    monkeypatch.setattr(pathlib.Path, "open", counting_open)
    rows, split_field, masked, seen = load_plan_rows(
        path, digest, "plan", plan_unpermuted_noul=True
    )
    assert seen == digest
    assert len(rows) == 1 and split_field == "internal_split" and masked == 0
    assert len(reads) == 1, "the plan must be read exactly once"
    # One open: the one read_bytes performs. A reader that takes a path and
    # reopens it would make this two.
    assert len(opens) == 1, "the plan path must be opened once, by the read"


def test_a_read_failure_reaches_the_collective_instead_of_exiting_alone(
    tmp_path, monkeypatch
):
    """An unreadable file must be carried to the gather, not raised locally.

    A rank that exits before the collective leaves the other ranks blocked in
    it; the failure has to travel through the gather so every rank raises.
    """
    import torch.distributed as dist

    path = _choice_plan(tmp_path)

    def unreadable(self):
        raise OSError("disk gone")

    seen = []

    def gather(output, value):
        seen.append(value)
        output[:] = [value] * len(output)

    monkeypatch.setattr(pathlib.Path, "read_bytes", unreadable)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    with pytest.raises(SystemExit, match="cannot read the plan"):
        load_plan_rows(path, None, "plan", world=2, rank=1,
                       plan_unpermuted_noul=True)
    assert seen, "the gather must run before the failure is raised"
    digest, error = seen[0]
    assert digest is None and "cannot read the plan" in error


def test_ranks_that_hash_different_bytes_stop_the_run(tmp_path, monkeypatch):
    import torch.distributed as dist

    path = _choice_plan(tmp_path)

    def disagree(output, value):
        output[:] = [("a" * 64, None), ("b" * 64, None)]

    monkeypatch.setattr(dist, "all_gather_object", disagree)
    with pytest.raises(SystemExit, match="ranks disagree on the plan digest"):
        load_plan_rows(path, None, "plan", world=2, rank=0,
                       plan_unpermuted_noul=True)


def test_a_pin_mismatch_is_judged_after_the_gather(tmp_path, monkeypatch):
    """A mismatched pin must not exit one rank before the collective.

    Every rank reaches the gather whatever its pin says; only then does the
    comparison run, on a digest all ranks share. The patched gather records
    its call, so a comparison moved above ``agree_plan`` leaves the record
    empty and this test goes red.
    """
    import torch.distributed as dist

    path = _choice_plan(tmp_path)
    calls = []

    def gather(output, value):
        calls.append(value)
        output[:] = [value] * len(output)

    monkeypatch.setattr(dist, "all_gather_object", gather)
    with pytest.raises(SystemExit, match="does not match the expected"):
        load_plan_rows(path, "0" * 64, "plan", world=2, rank=0,
                       plan_unpermuted_noul=True)
    assert len(calls) == 1, "the gather must run before the pin is judged"


def test_eval_every_writes_a_checkpoint_before_the_last_step(tmp_path, monkeypatch):
    """A long run must produce a curve, not one number at the end.

    Six rows at two per step is three steps; --eval-every 1 records steps 1
    and 2 and leaves step 3 to the regular final payload, which scores the
    same rows. Removing the call leaves no checkpoint file and this fails.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:c{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(6) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--eval-every", "1",
    ])
    assert module.main() == 0
    out = tmp_path / "out"
    assert (out / "checkpoint_1_shard_0.json").exists()
    assert (out / "checkpoint_2_shard_0.json").exists()
    assert not (out / "checkpoint_3_shard_0.json").exists(), (
        "the last step is scored by the final payload, not a checkpoint")
    record = json.loads((out / "checkpoint_1_shard_0.json").read_text())
    assert record["step"] == 1
    assert record["ece_bins_population"] == "non_synthetic"
    assert "jevbench" in record
    # The final payload carries two counts that can disagree: the rows binned
    # and the non-synthetic rows handed to evaluate. Six rows, none synthetic,
    # so a filter that admitted synthetic rows or dropped a family separates
    # them.
    final = json.loads((out / "shard_0.json").read_text())
    assert final["ece_bins_population_rule"] == 'source != "synthetic"'
    assert final["ece_bins_rows_this_rank"] == \
        final["val_rows_non_synthetic_this_rank"] == 6
    assert sum(final["ece_bins_sources"]["by_source"].values()) == 6
    assert final["ece_bins_sources"]["by_type"] == {"choice": 6}


def test_the_one_hot_target_is_the_shipped_cross_entropy():
    import torch
    import torch.nn.functional as F

    from model.scripts.train_panel2_lora import target_loss

    values = torch.tensor([0.0, 2.0, -1.0])
    assert torch.isclose(target_loss(values, 1, "onehot"),
                         F.cross_entropy(values.unsqueeze(0),
                                         torch.tensor([1])))


def test_the_soft_target_charges_less_for_an_adjacent_miss():
    """The soft target must reward a near miss and still prefer the gold.

    With logits [0, 4, 0] and gold 0, one-hot charges the whole margin to the
    wrong level. Soft charges 0.37 of it to that level, so its loss is lower;
    and between two rows, the one whose mass sits on the gold must still be
    the cheaper. If the decay is removed the two losses coincide.
    """
    import torch

    from model.scripts.train_panel2_lora import target_loss

    near_miss = torch.tensor([0.0, 4.0, 0.0])
    on_gold = torch.tensor([4.0, 0.0, 0.0])
    onehot_near = float(target_loss(near_miss, 0, "onehot"))
    soft_near = float(target_loss(near_miss, 0, "soft"))
    assert soft_near < onehot_near, "a near miss must be cheaper under soft"
    assert float(target_loss(on_gold, 0, "soft")) < soft_near, (
        "the gold level must still be cheaper than its neighbour")


def test_the_expected_target_charges_a_far_miss_more_than_a_near_one():
    """Linear in level distance: the property the soft target lacks."""
    import torch

    from model.scripts.train_panel2_lora import target_loss

    # Gold 0 on K=4: mass on level 1 costs ~1, mass on level 3 costs ~3.
    near = torch.tensor([0.0, 6.0, 0.0, 0.0])
    far = torch.tensor([0.0, 0.0, 0.0, 6.0])
    near_loss = float(target_loss(near, 0, "expected"))
    far_loss = float(target_loss(far, 0, "expected"))
    assert 0.9 < near_loss < 1.1
    assert 2.9 < far_loss < 3.1
    assert far_loss > 2 * near_loss


def test_choice_rows_keep_the_one_hot_target_when_a_score_target_is_set(
    tmp_path, monkeypatch
):
    """--score-target must reach score rows and only score rows.

    Two choice rows and two score rows, one step each; the patched target
    function records the mode each row was charged under.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = []
    for index in range(2):
        for option in (0, 1):
            records.append(_record(f"corpus:ch{index}", option,
                                   1 if option == 0 else 0, "choice",
                                   CHOICE_PREFIX, f"Option {option}.", 2))
    for index in range(2):
        for option in range(3):
            records.append(_record(f"corpus:sc{index}", option,
                                   1 if option == 1 else 0, "score",
                                   CHOICE_PREFIX, f"Level {option}.", 3))
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    seen = []
    real = module.target_loss

    def recording(values, gold, mode, tau=1.0):
        seen.append(mode)
        return real(values, gold, mode, tau)

    monkeypatch.setattr(module, "target_loss", recording)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--score-target", "soft", "--no-stop-on-loss-rise",
    ])
    assert module.main() == 0
    assert "soft" in seen, "the score rows must take the flagged target"
    assert "onehot" in seen, "the choice rows must keep the shipped target"
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    assert payload["score_target"] == "soft"
    assert payload["score_target_tau"] == 1.0


def test_score_loss_ce_is_the_shipped_target():
    import torch

    from model.scripts.train_panel2_lora import score_loss, target_loss

    values = torch.tensor([0.5, 2.0, -1.0])
    assert torch.isclose(score_loss(values, 1, "ce", None),
                         target_loss(values, 1, "onehot"))


def test_the_ranked_score_orders_its_mistakes_by_distance():
    """RPS must charge a near miss less than a wrong-side miss.

    With the gold on level 0, mass on level 1 is one level away and mass on
    level 2 is two; the ordered score must price them in that order, which
    cross-entropy cannot do. If the CDF sum is replaced by a plain squared
    error over levels the second inequality still holds, but the first would
    not: the test pins the ordering, not only the total.
    """
    import torch

    from model.scripts.train_panel2_lora import score_loss

    on_gold = float(score_loss(torch.tensor([4.0, 0.0, 0.0]), 0, "rps", None))
    adjacent = float(score_loss(torch.tensor([0.0, 4.0, 0.0]), 0, "rps", None))
    far = float(score_loss(torch.tensor([0.0, 0.0, 4.0]), 0, "rps", None))
    assert on_gold < adjacent < far
    assert far <= 1.0, "RPS is normalised to at most 1"


def test_mix_is_the_cross_entropy_plus_the_weighted_ranked_score():
    import pytest
    import torch

    from model.scripts.train_panel2_lora import score_loss

    values = torch.tensor([0.3, 1.2, -0.4])
    ce = float(score_loss(values, 2, "ce", None))
    rps = float(score_loss(values, 2, "rps", None))
    assert float(score_loss(values, 2, "mix", 0.7)) == pytest.approx(
        ce + 0.7 * rps, rel=1e-6)


def test_the_score_loss_flags_refuse_unmeasured_combinations(tmp_path, monkeypatch):
    """A mix without a weight, or a weight nothing uses, must not launch.

    CE is unbounded and RPS is at most 1, so an unmeasured lambda would
    rescale score supervision; and rps with a soft target is a third axis
    nobody pre-registered. Each case is refused at argument time, before the
    plan is read.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({"factor": 0.25, "overall": {
        "n": 1111, "mean_ce": 2.0, "mean_rps": 0.4, "ce_over_rps": 5.0,
        "lambda": 1.25}}))
    bad_ratio = tmp_path / "bad_ratio.json"
    bad_ratio.write_text(json.dumps({"factor": 0.25, "overall": {
        "n": 1111, "mean_ce": 2.0, "mean_rps": 0.4, "ce_over_rps": 6.0,
        "lambda": 1.5}}))
    bad_lambda = tmp_path / "bad_lambda.json"
    bad_lambda.write_text(json.dumps({"factor": 0.25, "overall": {
        "n": 1111, "mean_ce": 2.0, "mean_rps": 0.4, "ce_over_rps": 5.0,
        "lambda": 1.0}}))
    no_factor = tmp_path / "no_factor.json"
    no_factor.write_text(json.dumps({"overall": {
        "n": 1111, "mean_ce": 2.0, "mean_rps": 0.4, "ce_over_rps": 5.0,
        "lambda": 1.25}}))
    zero_rps = tmp_path / "zero_rps.json"
    zero_rps.write_text(json.dumps({"factor": 0.25, "overall": {
        "n": 1111, "mean_ce": 2.0, "mean_rps": 0.0, "ce_over_rps": 0.0,
        "lambda": 1.25}}))
    base = [
        "train_panel2_lora.py", "--plan", str(tmp_path / "plan.jsonl"),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
    ]
    cases = [
        (["--score-loss", "mix"], "needs --score-cramer-weight"),
        (["--score-loss", "rps", "--score-cramer-weight", "1.0"],
         "only with mix"),
        (["--score-loss", "rps", "--score-target", "soft"],
         "not pre-registered"),
        (["--score-loss", "rps", "--score-cramer-weight-source", str(probe)],
         "no effect under"),
        (["--score-loss", "mix", "--score-cramer-weight", "1.5",
          "--score-cramer-weight-source", str(probe)],
         "is not the measured lambda"),
        (["--score-loss", "mix", "--score-cramer-weight", "0"],
         "greater than zero"),
        (["--score-loss", "mix", "--score-cramer-weight", "-1"],
         "greater than zero"),
        (["--score-loss", "mix", "--score-cramer-weight", "inf"],
         "greater than zero"),
        (["--score-loss", "mix", "--score-cramer-weight", "nan"],
         "greater than zero"),
        (["--score-loss", "mix", "--score-cramer-weight", "1.5",
          "--score-cramer-weight-source", str(bad_ratio)],
         "internally inconsistent"),
        (["--score-loss", "mix", "--score-cramer-weight", "1.0",
          "--score-cramer-weight-source", str(bad_lambda)],
         "internally inconsistent"),
        (["--score-loss", "mix", "--score-cramer-weight", "1.25",
          "--score-cramer-weight-source", str(no_factor)],
         "records no factor"),
        (["--score-loss", "mix", "--score-cramer-weight", "1.25",
          "--score-cramer-weight-source", str(zero_rps)],
         "mean RPS is"),
    ]
    for extra, match in cases:
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit, match=match):
            module.main()


def test_the_lambda_provenance_says_whether_it_was_measured(tmp_path, monkeypatch):
    """A weight passed by hand must not read as a measured one.

    With a probe file the payload copies the measured means, the row count and
    the file's digest, so the lambda claim is auditable; without one it says
    the weight was passed by hand. Both runs pin the same number, so the only
    difference is what the artifact can support.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:m{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(2) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    probe = tmp_path / "probe.json"
    probe.write_text(json.dumps({"plan": str(plan), "weights": "-",
                                 "factor": 0.25,
                                 "by_gold": {"0": {"lambda": 0.5}},
                                 "overall": {
        "n": 1111, "mean_ce": 2.0, "mean_rps": 0.4, "ce_over_rps": 5.0,
        "lambda": 1.25}}))

    def run(out, extra):
        _fake_training_modules(module, monkeypatch)
        monkeypatch.setattr(sys, "argv", [
            "train_panel2_lora.py", "--plan", str(plan),
            "--output", str(out), "--world", "1", "--device", "cpu",
            "--lr", "0", "--epochs", "1", "--batch-rows", "2",
            "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
            "--no-stop-on-loss-rise", "--score-loss", "mix",
            "--score-cramer-weight", "1.25", *extra,
        ])
        assert module.main() == 0
        return json.loads((out / "shard_0.json").read_text())

    measured = run(tmp_path / "measured", [
        "--score-cramer-weight-source", str(probe)])[
            "score_cramer_weight_provenance"]
    assert measured["measured"] is True
    assert measured["rows"] == 1111
    assert measured["factor"] == 0.25
    assert measured["by_gold"] == {"0": {"lambda": 0.5}}
    assert measured["mean_ce"] == 2.0 and measured["mean_rps"] == 0.4
    assert measured["lambda"] == 1.25
    assert measured["source_sha256"] == module.file_sha256(probe)

    hand = run(tmp_path / "hand", [])["score_cramer_weight_provenance"]
    assert hand["measured"] is False
    assert "passed by hand" in hand["reason"]


def test_score_rows_take_the_flagged_loss_and_choice_rows_keep_one_hot(
    tmp_path, monkeypatch
):
    """--score-loss must reach score rows and only score rows.

    Two choice rows and two score rows, one step each, with both loss
    functions recorded as they are called. Under rps every score-row charge
    must be rps and every other row the shipped one-hot cross-entropy; if the
    flag leaks to choice or noul rows, the arm moves three heads at once and
    the paired endpoint stops meaning what it says.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = []
    for index in range(2):
        for option in (0, 1):
            records.append(_record(f"corpus:ch{index}", option,
                                   1 if option == 0 else 0, "choice",
                                   CHOICE_PREFIX, f"Option {option}.", 2))
    for index in range(2):
        for option in range(3):
            records.append(_record(f"corpus:sc{index}", option,
                                   1 if option == 1 else 0, "score",
                                   CHOICE_PREFIX, f"Level {option}.", 3))
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    seen = []
    real_score = module.score_loss

    def recording(values, gold, loss, weight, target_mode="onehot", tau=1.0):
        seen.append(("score", loss))
        return real_score(values, gold, loss, weight, target_mode, tau)

    real_target = module.target_loss

    def recording_target(values, gold, mode, tau=1.0):
        seen.append(("target", mode))
        return real_target(values, gold, mode, tau)

    monkeypatch.setattr(module, "score_loss", recording)
    monkeypatch.setattr(module, "target_loss", recording_target)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--score-loss", "rps", "--no-stop-on-loss-rise",
    ])
    assert module.main() == 0
    assert ("score", "rps") in seen, "the score rows must take the flagged loss"
    assert ("target", "onehot") in seen, "other rows keep the shipped one-hot"
    assert all(loss == "rps" for kind, loss in seen if kind == "score")
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    assert payload["score_loss"] == "rps"
    assert payload["score_cramer_weight"] is None


def test_the_stop_rule_compares_reweighted_references(tmp_path, monkeypatch):
    """Both sides are reweighted to the plan's composition, not mixed.

    Two choice items and four score items, interleaved so the two-row frozen
    sample holds one of each while the plan is 1/3 and 2/3. Six rows at two
    per step is three full batches, so no row wraps and the epoch block's own
    mix is the plan's; the frozen block's mix is not. With zero logits a choice
    row costs ln 2 and a score row ln 3, so the two differences separate.
    """
    import pytest

    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = []
    order = [("c0", "choice", 2), ("s0", "score", 3), ("c1", "choice", 2),
             ("s1", "score", 3), ("s2", "score", 3), ("s3", "score", 3)]
    for row_id, q_type, n_options in order:
        for option in range(n_options):
            gold = 1 if q_type == "score" else 0
            records.append(_record(f"corpus:{row_id}", option,
                                   1 if option == gold else 0, q_type,
                                   CHOICE_PREFIX, f"Option {option}.",
                                   n_options))
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    composition = payload["stop_composition"]
    assert composition["counts"] == {"choice": 2, "score": 4}
    assert composition["fractions"] == pytest.approx(
        {"choice": 1 / 3, "score": 2 / 3})
    reference = payload["stop_reference"]
    ln2, ln3 = 0.693147, 1.098612
    pinned = ln2 / 3 + 2 * ln3 / 3
    assert reference["frozen"]["per_type"]["score"]["rows"] == 1
    assert reference["frozen"]["mixed"] == pytest.approx((ln2 + ln3) / 2,
                                                         abs=1e-5)
    assert reference["frozen"]["reweighted"] == pytest.approx(pinned, abs=1e-5)
    assert reference["epoch"]["per_type"]["score"]["rows"] == 4
    assert reference["epoch"]["reweighted"] == pytest.approx(pinned, abs=1e-5)
    assert reference["reweighted_difference"] == pytest.approx(0.0, abs=1e-9)
    assert reference["mixed_difference"] == pytest.approx(
        pinned - (ln2 + ln3) / 2, abs=1e-5)
    assert payload["stop_rule"] == "armed_not_fired"
    assert payload["stopped"] is False


def test_a_frozen_sample_missing_a_weighted_type_does_not_default_to_no_stop(
    tmp_path, monkeypatch
):
    """An unevaluable rule must say so, not read as "no stop".

    The plan's first two rows are choice, so a two-row frozen sample has no
    score rows while the pinned composition weights them. The payload must
    record insufficient_sample_composition and name score; the run must not
    stop and must not raise.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = []
    order = [("c0", "choice", 2), ("c1", "choice", 2), ("s0", "score", 3),
             ("s1", "score", 3)]
    for row_id, q_type, n_options in order:
        for option in range(n_options):
            gold = 1 if q_type == "score" else 0
            records.append(_record(f"corpus:{row_id}", option,
                                   1 if option == gold else 0, q_type,
                                   CHOICE_PREFIX, f"Option {option}.",
                                   n_options))
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    assert payload["stop_rule"] == "insufficient_sample_composition"
    assert payload["stop_rule_missing_types"] == ["score"]
    assert payload["stop_reference"]["frozen"]["reweighted"] is None
    assert payload["stopped"] is False


def test_the_probe_summarise_reports_the_ratio_and_the_term_share():
    """lambda = 0.25 * CE/RPS makes the rps term 20% of the score-row loss."""
    import pytest

    from model.scripts.measure_score_cramer import summarise

    rows = [{"k": 5, "gold": 0, "ce": 2.0, "rps": 0.5},
            {"k": 5, "gold": 1, "ce": 4.0, "rps": 0.5},
            {"k": 4, "gold": 1, "ce": 3.0, "rps": 1.0}]
    summary = summarise(rows)
    overall = summary["overall"]
    assert overall["n"] == 3
    assert overall["mean_ce"] == pytest.approx(3.0)
    assert overall["mean_rps"] == pytest.approx(2.0 / 3.0)
    assert overall["ce_over_rps"] == pytest.approx(4.5)
    assert overall["lambda"] == pytest.approx(1.125)
    assert overall["rps_term_fraction_at_block_lambda"] == pytest.approx(0.2)
    assert overall["rps_term_fraction_at_overall_lambda"] == pytest.approx(0.2)
    assert summary["by_k"]["5"]["n"] == 2
    assert summary["by_k"]["4"]["lambda"] == pytest.approx(0.75)
    # The share is heterogeneous by gold position, so the probe reports it
    # there too, computed at the overall lambda: one global lambda cannot make
    # it uniform. The block-local value is 0.2 in every block by construction.
    assert summary["by_gold"]["0"]["n"] == 1
    assert summary["by_gold"]["1"]["n"] == 2
    assert summary["by_gold"]["0"]["ce_over_rps"] == pytest.approx(4.0)
    assert summary["by_gold"]["1"]["ce_over_rps"] == pytest.approx(14.0 / 3.0)
    assert summary["by_gold"]["0"][
        "rps_term_fraction_at_block_lambda"] == pytest.approx(0.2)
    assert summary["by_gold"]["0"][
        "rps_term_fraction_at_overall_lambda"] == pytest.approx(0.219512, abs=1e-5)
    assert summary["by_gold"]["1"][
        "rps_term_fraction_at_overall_lambda"] == pytest.approx(0.194245, abs=1e-5)


def test_the_probe_scores_only_the_rows_own_codes(tmp_path):
    """A row's logits must span its own K codes, not the global code list.

    The training loss sees K levels; scoring all codes would normalise CE and
    RPS over a distribution the model is never trained on and inflate the
    ratio. The plan here has a 2-option item while the code map holds every
    code, so passing the global map returns far more than 2 values.
    """
    import torch

    from model.scripts.measure_score_cramer import row_logits

    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [_record("corpus:k2", option, 1 if option == 0 else 0, "choice",
                       CHOICE_PREFIX, f"Option {option}.", 2)
               for option in (0, 1)]
    rows, _, _ = build_rows(_bytes(tmp_path, records),
                            plan_unpermuted_noul=True)

    class FakeTokenizer:
        def __call__(self, text, return_tensors=None, add_special_tokens=False):
            return {"input_ids": torch.zeros(1, 2, dtype=torch.long)}

    class FakeModel(torch.nn.Module):
        def forward(self, input_ids=None, **kwargs):
            return types.SimpleNamespace(logits=torch.zeros(1, 1, 200))

    code_ids = {code: index for index, code in enumerate(module.CODES)}
    values = row_logits(FakeModel(), FakeTokenizer(), rows[0], code_ids, "cpu")
    assert len(rows[0].codes) == 2
    assert len(values) == 2, "the probe must score the row's own K codes"


def test_a_resume_without_weights_is_refused(tmp_path, monkeypatch):
    """--start-step alone would restart the schedule while claiming step 543."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    plan = _weight_plan(tmp_path)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--epochs", "1", "--batch-rows", "2", "--plan-unpermuted-noul",
        "--start-step", "3",
    ])
    with pytest.raises(SystemExit, match="needs --load-weights"):
        module.main()


def test_a_resume_with_more_than_one_epoch_is_refused(tmp_path, monkeypatch):
    """--start-step names steps of one pass; two passes have no reading.

    The check runs at argument time, before any weights or plan are read, so
    the path need not exist. Without the refusal the run would either skip
    only epoch 1's steps or repeat the skip, and the payload could not say
    which.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(tmp_path / "plan.jsonl"),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--epochs", "2", "--start-step", "1",
        "--load-weights", str(tmp_path / "weights.pt"),
    ])
    with pytest.raises(SystemExit, match="ambiguous"):
        module.main()


def test_a_resumed_leg_runs_only_the_remaining_steps(tmp_path, monkeypatch):
    """The second leg must continue the schedule, not restart it.

    Six rows at two per step is three steps. A leg that saved at step 1 and
    resumes with --start-step 1 and --max-steps 3 runs steps 2 and 3 only:
    two frozen-sample forwards plus two steps of two rows is six forwards,
    and a restart would make it eight.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:w{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(6) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(module.torch, "save", torch.serialization.save)

    def run(argv, out):
        monkeypatch.setattr(sys, "argv", [
            "train_panel2_lora.py", "--plan", str(plan), "--output", str(out),
            "--world", "1", "--device", "cpu", "--lr", "0", "--epochs", "1",
            "--batch-rows", "2", "--plan-unpermuted-noul",
            "--frozen-loss-sample", "2", *argv,
        ])
        return module.main()

    assert run(["--max-steps", "1", "--save-weights"], tmp_path / "leg1") == 0
    weights = tmp_path / "leg1" / "weights.pt"
    assert weights.exists()

    fake = _fake_training_modules(module, monkeypatch)
    assert run(["--max-steps", "3", "--start-step", "1",
                "--load-weights", str(weights)], tmp_path / "leg2") == 0
    assert fake.forwards == 6, "two frozen-sample rows plus steps 2 and 3"
    payload = json.loads((tmp_path / "leg2" / "shard_0.json").read_text())
    assert payload["start_step"] == 1
    assert payload["planned_step_range"] == [2, 3]
    assert payload["steps_run"] == 2, "two steps executed, not the planned three"
    assert payload["weights_loaded_sha256"] == module.file_sha256(weights)
    # The two legs' frozen samples must be the same rows in the same order, or
    # the stop rule's references are not comparable across arms.
    leg1 = json.loads((tmp_path / "leg1" / "shard_0.json").read_text())
    assert leg1["frozen_sample_rows"] == payload["frozen_sample_rows"] == 2
    assert leg1["frozen_sample_row_ids_sha256"] == \
        payload["frozen_sample_row_ids_sha256"]
    assert "frozen_sample_ce" not in payload
    assert "frozen_sample_loss" in payload


def test_a_resume_past_the_last_step_is_refused(tmp_path, monkeypatch):
    module = importlib.import_module("model.scripts.train_panel2_lora")
    plan = _weight_plan(tmp_path)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(module.torch, "save", torch.serialization.save)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "leg1"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--max-steps", "1", "--save-weights",
    ])
    assert module.main() == 0
    weights = tmp_path / "leg1" / "weights.pt"
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "leg2"), "--world", "1", "--device", "cpu",
        "--epochs", "1", "--batch-rows", "2", "--plan-unpermuted-noul",
        "--max-steps", "3", "--start-step", "3", "--load-weights", str(weights),
    ])
    with pytest.raises(SystemExit, match="already cover this leg"):
        module.main()


def test_a_checkpoint_failure_aborts_every_rank_through_the_collective(monkeypatch):
    """A rank-0 checkpoint failure must not leave the others in an all-reduce.

    The patched reduce records its call and reports a failure from another
    rank; this rank's own flag is healthy and it must still exit, after the
    reduce and not before it.
    """
    import torch
    import torch.distributed as dist

    from model.scripts.train_panel2_lora import abort_if_any_failed

    calls = []

    def all_reduce(tensor, op=None):
        calls.append(float(tensor.item()))
        tensor.add_(1.0)

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    failed = torch.tensor([0.0])
    with pytest.raises(SystemExit, match=r"checkpoint step 125: 1 rank"):
        abort_if_any_failed(failed, "checkpoint step 125", 2)
    assert calls == [0.0], "the reduce must run before the raise"


def test_a_rank_zero_checkpoint_exception_raises_instead_of_stalling(
    tmp_path, monkeypatch
):
    """main() must abort cleanly when rank 0's checkpoint work throws."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:w{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(6) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    def boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(module, "evaluate_jevbench", boom)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--eval-every", "1",
    ])
    with pytest.raises(SystemExit, match=r"checkpoint step 1: 1 rank\(s\) failed"):
        module.main()


def test_a_rank_zero_final_exception_aborts_through_the_collective(
    tmp_path, monkeypatch
):
    """The final JevBench read and weight write sit inside the same bracket.

    With no --eval-every, the only JevBench call is the final one, which is
    exactly the work that used to run before the barrier with nothing around
    it. The failure must come out as a group abort, so a peer never waits.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:w{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(6) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    def boom(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(module, "evaluate_jevbench", boom)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
    ])
    with pytest.raises(SystemExit,
                       match=r"final evaluation or weight write: 1 rank\(s\) failed"):
        module.main()
    assert not (tmp_path / "out" / "shard_0.json").exists(), (
        "a failed final write must not be recorded as a completed payload")


def test_phase_profile_times_every_phase_of_the_first_steps(tmp_path, monkeypatch):
    """--phase-profile N writes one record per timed step, with all six phases."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:w{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(6) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--phase-profile", "1",
    ])
    assert module.main() == 0
    profile = json.loads(
        (tmp_path / "out" / "phase_profile_rank0.json").read_text())
    assert profile["path_this_rank"] == "phase_profile_rank0.json"
    assert not (tmp_path / "out" / "phase_profile.json").exists(), (
        "a shared filename is what let eight ranks tear the file")
    assert profile["steps_this_rank"] == 1
    assert profile["first_step"] == 1
    assert profile["includes_startup"] is True
    assert set(profile["mean_seconds_this_rank"]) == {
        "tokenise", "forward", "backward", "allreduce", "clip", "optimizer"}
    assert profile["mean_profiled_seconds"] > 0
    assert profile["mean_profiled_seconds"] >= profile["mean_measured_phases_seconds"]
    assert all(value >= 0 for value in profile["mean_seconds_this_rank"].values())


def test_a_second_rank_writes_its_own_file_and_leaves_rank0_alone(tmp_path,
                                                                  monkeypatch):
    """The filename must carry the writing rank, not a constant.

    One rank proves nothing: with a constant rank in the name, rank 1 would
    overwrite rank 0's file and a rank-0-only test would still pass.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:p{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(8) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    out = tmp_path / "out"

    def run(rank):
        monkeypatch.setattr(sys, "argv", [
            "train_panel2_lora.py", "--plan", str(plan), "--output", str(out),
            "--world", "2", "--rank", str(rank), "--device", "cpu", "--lr", "0",
            "--epochs", "1", "--batch-rows", "2", "--plan-unpermuted-noul",
            "--frozen-loss-sample", "2", "--phase-profile", "1",
        ])
        assert module.main() == 0

    run(0)
    zero_path = out / "phase_profile_rank0.json"
    zero_before = zero_path.read_bytes()
    run(1)
    one_path = out / "phase_profile_rank1.json"
    assert one_path.exists()
    body = json.loads(one_path.read_text())
    assert body["rank_this_process"] == 1
    assert body["path_this_rank"] == one_path.name
    # The collective records every rank's arrival and their spread. The fake
    # world is this one process, so the gathered slots agree by construction.
    step = body["steps"][0]
    assert len(step["arrivals"]) == 2
    # The fake world's slots differ by one second per rank index, so the
    # spread is 1.0 rather than 0.0: a zero spread would make the exclusion of
    # the derived value from the phase totals unobservable.
    assert step["arrival_spread"] == pytest.approx(1.0)
    assert isinstance(step["unaccounted"], float), (
        "the timestamp list must not be summed into the phase total")
    assert "arrivals" not in body["mean_seconds_this_rank"], (
        "a timestamp is not a phase; it must not enter the phase means")
    assert "arrival_spread" not in body["mean_seconds_this_rank"], (
        "the derived spread is not a phase either")
    assert zero_path.read_bytes() == zero_before, (
        "a rank-1 run must not touch rank 0's file")


def test_a_failed_phase_profile_write_aborts_the_group(tmp_path, monkeypatch):
    """A local write failure must reach the group, not vanish in a traceback.

    Rank 0's write is local, so an exception there would leave the other ranks
    at the next collective with nothing to see.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:f{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(6) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    real_write = pathlib.Path.write_text

    def refuse(self, *args, **kwargs):
        if self.name.startswith("phase_profile_rank"):
            raise OSError("no space left on device")
        return real_write(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "write_text", refuse)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--phase-profile", "1",
    ])
    with pytest.raises(SystemExit,
                       match=r"phase profile write: 1 rank\(s\) failed"):
        module.main()


def test_ranks_that_agree_on_the_digest_proceed(monkeypatch):
    import torch.distributed as dist

    def agree(output, value):
        output[:] = [value] * len(output)

    monkeypatch.setattr(dist, "all_gather_object", agree)
    data, digest, error = agree_plan(b"x", "c" * 64, None, 8, 3)
    assert (data, digest, error) == (b"x", "c" * 64, None)


def _weight_plan(tmp_path):
    records = [
        _record(f"corpus:w{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(2) for option in (0, 1)
    ]
    return _write(tmp_path, records)


def test_save_weights_records_the_digest_of_the_saved_file(tmp_path, monkeypatch):
    """A full fine-tune's arm is its weights; the payload must name them.

    Without the file the cells cannot be re-scored on a later metric, and
    without the digest the file cannot be tied to the cells it produced.
    """
    import hashlib

    module = importlib.import_module("model.scripts.train_panel2_lora")
    plan = _weight_plan(tmp_path)
    _fake_training_modules(module, monkeypatch)
    # ``module.torch`` is the torch module, whose ``save`` the fake seaming
    # already replaced with a no-op; the real writer is still reachable here.
    monkeypatch.setattr(module.torch, "save", torch.serialization.save)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2", "--full-ft",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2", "--save-weights",
    ])
    assert module.main() == 0
    out = tmp_path / "out"
    payload = json.loads((out / "shard_0.json").read_text())
    saved = out / "weights.pt"
    assert saved.exists()
    assert payload["weights_sha256"] == hashlib.sha256(
        saved.read_bytes()).hexdigest()
    assert payload["weights_bytes"] == saved.stat().st_size


def test_load_weights_puts_the_saved_values_into_the_model(tmp_path, monkeypatch):
    """--load-weights must overwrite the loaded model, strictly.

    The saved tensor is bumped by one before loading; the value the model
    holds at evaluation time is the one this test reads.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    plan = _weight_plan(tmp_path)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(module.torch, "save", torch.serialization.save)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2", "--full-ft",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2", "--save-weights",
    ])
    assert module.main() == 0

    saved = tmp_path / "out" / "weights.pt"
    state = torch.load(saved)
    state["weight"] = state["weight"] + 1.0
    torch.serialization.save(state, saved)

    seen = {}
    monkeypatch.setattr(
        module, "evaluate",
        lambda model, *args, **kwargs: (
            seen.update(weight=float(model.state_dict()["weight"])),
            ({}, [], {}, {}))[1])
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out2"), "--world", "1", "--device", "cpu",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--load-weights", str(saved), "--eval-only",
    ])
    assert module.main() == 0
    assert seen["weight"] == 1.0
    payload = json.loads((tmp_path / "out2" / "shard_0.json").read_text())
    assert payload["weights_loaded_sha256"] == module.file_sha256(saved)


def _tiny_lm(vocab=64, hidden=16, intermediate=32, layers=1, seed=0):
    """A real attention stack, small enough to run on CPU in a test."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    config = Qwen2Config(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=intermediate,
        num_hidden_layers=layers, num_attention_heads=2,
        num_key_value_heads=1, max_position_embeddings=128)
    return Qwen2ForCausalLM(config)


class _CharTokenizer:
    """One token per character, deterministic, with the padding side selectable."""

    def __init__(self, pad_side="right"):
        self.pad_side = pad_side

    def __call__(self, text, return_tensors=None, padding=False,
                 add_special_tokens=False):
        import torch

        texts = [text] if isinstance(text, str) else list(text)
        sequences = [[1 + (ord(char) % 60) for char in item] for item in texts]
        width = max(len(sequence) for sequence in sequences)
        ids, mask = [], []
        for sequence in sequences:
            pad = [0] * (width - len(sequence))
            ones = [1] * len(sequence)
            if self.pad_side == "left":
                ids.append(pad + sequence)
                mask.append([0] * len(pad) + ones)
            else:
                ids.append(sequence + pad)
                mask.append(ones + [0] * len(pad))
        return {"input_ids": torch.tensor(ids),
                "attention_mask": torch.tensor(mask)}


def _batch_rows(count=6, growth=3):
    from model.scripts.train_panel2_lora import Row

    rows = []
    for index in range(count):
        texts = [f"Option {option} " + "x" * (index * growth + option + 1)
                 for option in range(2)]
        rows.append(Row(f"corpus:b{index}", "train", "choice", "State: s",
                        "Question: q", texts, 0, ["+", "-"], "corpus"))
    return rows


def test_deal_rows_partitions_the_step_and_balances_its_token_sums():
    """Every row goes to exactly one rank, and no rank trails by a whole row."""
    from model.scripts.train_panel2_lora import deal_rows

    rows = _batch_rows(8, growth=7)
    counts = {id(row): len(row.texts[0]) + len(row.texts[1]) for row in rows}
    loads = deal_rows(rows, counts, 4)
    assert sorted(row.row_id for load in loads for row in load) == sorted(
        row.row_id for row in rows)
    totals = [sum(counts[id(row)] for row in load) for load in loads]
    assert max(totals) - min(totals) <= max(counts.values())


def test_the_step_gradient_does_not_depend_on_chunking():
    """Same six rows, one per forward versus three chunks: the same gradient.

    The loop divides each chunk's summed row losses by the step's nominal rows
    per rank. A mean over the chunk instead would give a one-row chunk the
    same weight as a four-row chunk and change the gradient, so this is the
    precondition for any chunked arm.
    """
    import torch
    from model.scripts.train_panel2_lora import (
        chunk_code_logits, chunk_loss, target_loss,
    )

    model = _tiny_lm()
    tokenizer = _CharTokenizer()
    rows = _batch_rows(6)
    code_ids = {"+": 0, "-": 1}
    nominal = 6

    def gradients(chunks):
        model.zero_grad(set_to_none=True)
        for chunk in chunks:
            values = chunk_code_logits(model, tokenizer, chunk, code_ids, "cpu")
            loss = chunk_loss(
                chunk, values,
                lambda row, value: target_loss(value, row.gold, "onehot"),
                nominal)
            loss.backward()
        return {name: parameter.grad.clone()
                for name, parameter in model.named_parameters()}

    singles = gradients([[row] for row in rows])
    grouped = gradients([rows[:1], rows[1:4], rows[4:]])
    for name in singles:
        assert torch.allclose(singles[name], grouped[name], atol=1e-7,
                              rtol=1e-5), name


def _old_frozen_reference(model, tokenizer, rows, code_ids, device):
    """The pre-fix per-row frozen reference, kept as a test oracle.

    One grad-enabled tokenize+forward per row, float() per row, Python sum.
    """
    import torch
    from model.scripts.train_panel2_lora import (
        code_tensor, prompt_of, target_loss,
    )

    losses, block = [], {}
    for row in rows:
        values = code_tensor(
            model, tokenizer, prompt_of(row), row.codes, code_ids, device)
        value = float(target_loss(values, row.gold, "onehot"))
        losses.append(value)
        entry = block.setdefault(row.q_type, [0.0, 0])
        entry[0] += value
        entry[1] += 1
    return sum(losses) / len(losses), block


def test_frozen_reference_matches_the_per_row_reference_without_grad():
    """No-grad per-row exact sharded frozen reference equals the old loop.

    Same global sample in plan order, same mean and same per-type block;
    the model sees grad disabled and each row's forward keeps its exact width.
    """
    import torch
    from model.scripts.train_panel2_lora import (
        frozen_reference_losses, target_loss,
    )

    model = _tiny_lm().eval()
    tokenizer = _CharTokenizer()
    rows = _batch_rows(6)
    rows[1].q_type = "score"
    rows[4].q_type = "score"
    code_ids = {"+": 0, "-": 1}
    row_loss = lambda row, value: target_loss(value, row.gold, "onehot")

    old_mean, old_block = _old_frozen_reference(model, tokenizer, rows,
                                                code_ids, "cpu")

    seen_grad = []

    original_call = model.forward

    def wrapped(*args, **kwargs):
        seen_grad.append(torch.is_grad_enabled())
        return original_call(*args, **kwargs)

    model.forward = wrapped
    mean, block, local_rows = frozen_reference_losses(
        model, tokenizer, rows, code_ids, "cpu", row_loss,
        rank=0, world=1)
    model.forward = original_call
    assert seen_grad and not any(seen_grad), (
        "the frozen reference must run under no_grad")
    assert local_rows == len(rows)
    assert mean == pytest.approx(old_mean, rel=1e-7, abs=1e-7)
    assert set(block) == set(old_block)
    for kind in old_block:
        assert block[kind][1] == old_block[kind][1]
        assert block[kind][0] == pytest.approx(old_block[kind][0],
                                               rel=1e-7, abs=1e-7)

    # One forward per row at each row's exact width: the forward count is the
    # number of rows, not one batched call, and no row sees a pad token.
    seen = []
    original_call = model.forward

    def counting(*args, **kwargs):
        seen.append((tuple(kwargs["input_ids"].shape),
                     int(kwargs["attention_mask"].sum())))
        return original_call(*args, **kwargs)

    model.forward = counting
    frozen_reference_losses(model, tokenizer, rows, code_ids, "cpu",
                            row_loss, rank=0, world=1)
    model.forward = original_call
    assert len(seen) == len(rows)
    assert all(batch == 1 and total == width for (batch, width), total in seen)


def _frozen_shard_worker(rank, world, state_path, output_dir):
    import pathlib
    import torch
    import torch.distributed as dist
    from model.scripts.train_panel2_lora import (
        frozen_reference_losses, target_loss,
    )

    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{state_path}.init",
        rank=rank, world_size=world)
    try:
        saved = torch.load(state_path, weights_only=False)
        model = _tiny_lm().eval()
        model.load_state_dict(saved["state"])
        tokenizer = _CharTokenizer()
        rows = _batch_rows(6)
        rows[1].q_type = "score"
        rows[4].q_type = "score"
        code_ids = {"+": 0, "-": 1}
        mean, block, local_rows = frozen_reference_losses(
            model, tokenizer, rows, code_ids, "cpu",
            lambda row, value: target_loss(value, row.gold, "onehot"),
            rank=rank, world=world)
        pathlib.Path(output_dir, f"rank{rank}.json").write_text(json.dumps({
            "mean": mean, "block": block, "local_rows": local_rows,
        }))
    finally:
        torch.distributed.destroy_process_group()


def _frozen_empty_shard_worker(rank, world, state_path, output_dir):
    import pathlib
    import torch
    import torch.distributed as dist
    from model.scripts.train_panel2_lora import (
        frozen_reference_losses, target_loss,
    )

    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{state_path}.init",
        rank=rank, world_size=world)
    try:
        saved = torch.load(state_path, weights_only=False)
        model = _tiny_lm().eval()
        model.load_state_dict(saved["state"])
        tokenizer = _CharTokenizer()
        # Fewer sample rows than ranks: ranks 2 and 3 have an empty shard.
        rows = _batch_rows(2)
        code_ids = {"+": 0, "-": 1}
        mean, block, local_rows = frozen_reference_losses(
            model, tokenizer, rows, code_ids, "cpu",
            lambda row, value: target_loss(value, row.gold, "onehot"),
            rank=rank, world=world)
        pathlib.Path(output_dir, f"empty_rank{rank}.json").write_text(json.dumps({
            "mean": mean, "block": block, "local_rows": local_rows,
        }))
    finally:
        torch.distributed.destroy_process_group()


def test_frozen_reference_handles_an_empty_local_shard(tmp_path):
    """world > sample rows: empty ranks contribute zero and the mean survives."""
    import torch
    from model.scripts.train_panel2_lora import (
        frozen_reference_losses, target_loss,
    )

    torch.manual_seed(0)
    model = _tiny_lm().eval()
    state_path = tmp_path / "state.pt"
    torch.save({"state": model.state_dict()}, state_path)
    tokenizer = _CharTokenizer()
    rows = _batch_rows(2)
    code_ids = {"+": 0, "-": 1}
    row_loss = lambda row, value: target_loss(value, row.gold, "onehot")
    expected_mean, expected_block, _ = frozen_reference_losses(
        model, tokenizer, rows, code_ids, "cpu", row_loss,
        rank=0, world=1)
    (tmp_path / "state.pt.init").write_text("")
    torch.multiprocessing.spawn(
        _frozen_empty_shard_worker,
        args=(4, str(state_path), str(tmp_path)), nprocs=4, join=True)
    results = [json.loads((tmp_path / f"empty_rank{rank}.json").read_text())
               for rank in range(4)]
    assert [item["local_rows"] for item in results] == [1, 1, 0, 0]
    for item in results:
        assert item["mean"] == pytest.approx(expected_mean, rel=1e-5, abs=1e-5)
        for kind in expected_block:
            assert item["block"][kind][0] == pytest.approx(
                expected_block[kind][0], rel=1e-5, abs=1e-5)
            assert item["block"][kind][1] == expected_block[kind][1]


def test_frozen_reference_equal_forwards_pads_dummy_on_short_or_empty_shard(
    monkeypatch
):
    """FSDP2 needs every rank to issue the same forward count; dummy is ignored.

    world=2 over one row leaves rank 1 with an empty shard and world=2 over
    three rows gives rank 1 a one-row shard while rank 0 has two. Without the
    equal_forwards guard those ranks skip a forward that FSDP2 all-gathers
    inside, deadlocking the group. The guard runs an ignored dummy forward on
    the short rank and never adds it to the loss sums or type counts.
    """
    from model.scripts.train_panel2_lora import (
        frozen_reference_losses, target_loss,
    )

    module = importlib.import_module("model.scripts.train_panel2_lora")
    monkeypatch.setattr(module.dist, "all_reduce", lambda *a, **k: None)
    model = _tiny_lm().eval()
    tokenizer = _CharTokenizer()
    code_ids = {"+": 0, "-": 1}
    row_loss = lambda row, value: target_loss(value, row.gold, "onehot")

    calls = []
    original = model.forward

    def counting(*args, **kwargs):
        calls.append(tuple(kwargs["input_ids"].shape))
        return original(*args, **kwargs)

    model.forward = counting
    rows = _batch_rows(1)
    mean, block, local_rows = frozen_reference_losses(
        model, tokenizer, rows, code_ids, "cpu", row_loss,
        rank=1, world=2, equal_forwards=True)
    assert local_rows == 0
    assert len(calls) == 1, "empty rank must still issue the FSDP2 forward"
    assert all(entry[1] == 0 for entry in block.values())

    calls.clear()
    mean_default, block_default, local_default = frozen_reference_losses(
        model, tokenizer, rows, code_ids, "cpu", row_loss,
        rank=1, world=2)
    assert local_default == 0 and len(calls) == 0, (
        "the non-FSDP2 path keeps its old no-forward empty shard behavior")

    calls.clear()
    uneven = _batch_rows(3)
    mean, block, local_rows = frozen_reference_losses(
        model, tokenizer, uneven, code_ids, "cpu", row_loss,
        rank=1, world=2, equal_forwards=True)
    assert local_rows == 1
    assert len(calls) == 2, "short rank pads up to the longer rank's 2 forwards"
    assert sum(entry[1] for entry in block.values()) == 1, (
        "the dummy forward must not enter the loss blocks")


def test_chunk_pad_power_of_two_gradients_match_the_serial_path():
    """Power-of-two padded chunks give the same gradient as one-row forwards."""
    import torch
    from model.scripts.train_panel2_lora import (
        chunk_code_logits, chunk_inputs, chunk_loss, next_power_of_two_width,
        target_loss,
    )

    model = _tiny_lm()
    tokenizer = _CharTokenizer()
    rows = _batch_rows(6)
    code_ids = {"+": 0, "-": 1}
    nominal = 6

    def gradients(chunks, padded):
        model.zero_grad(set_to_none=True)
        for chunk in chunks:
            if padded:
                prompts = [module.prompt_of(row) for row in chunk]
                encoded = tokenizer(prompts, return_tensors="pt", padding=True,
                                    add_special_tokens=False)
                width = next_power_of_two_width(
                    int(encoded["input_ids"].shape[1]))
                inputs = chunk_inputs(tokenizer, chunk, "cpu", width=width,
                                      encoded=encoded)
                values = chunk_code_logits(model, tokenizer, chunk, code_ids,
                                           "cpu", encoded=inputs)
            else:
                values = chunk_code_logits(model, tokenizer, chunk, code_ids,
                                           "cpu")
            loss = chunk_loss(
                chunk, values,
                lambda row, value: target_loss(value, row.gold, "onehot"),
                nominal)
            loss.backward()
        return {name: parameter.grad.clone()
                for name, parameter in model.named_parameters()}

    module = importlib.import_module("model.scripts.train_panel2_lora")
    singles = gradients([[row] for row in rows], False)
    padded = gradients([rows[:2], rows[2:4], rows[4:]], True)
    for name in singles:
        assert torch.allclose(singles[name], padded[name], atol=1e-6,
                              rtol=1e-4), name


def test_frozen_reference_shards_across_ranks_to_the_same_mean(tmp_path):
    """world=2 shards rows and fp64-reduces to world=1's mean and block."""
    import torch
    from model.scripts.train_panel2_lora import (
        frozen_reference_losses, target_loss,
    )

    torch.manual_seed(0)
    model = _tiny_lm().eval()
    state_path = tmp_path / "state.pt"
    torch.save({"state": model.state_dict()}, state_path)
    tokenizer = _CharTokenizer()
    rows = _batch_rows(6)
    rows[1].q_type = "score"
    rows[4].q_type = "score"
    code_ids = {"+": 0, "-": 1}
    row_loss = lambda row, value: target_loss(value, row.gold, "onehot")
    expected_mean, expected_block, _ = frozen_reference_losses(
        model, tokenizer, rows, code_ids, "cpu", row_loss,
        rank=0, world=1)

    (tmp_path / "state.pt.init").write_text("")
    torch.multiprocessing.spawn(
        _frozen_shard_worker, args=(2, str(state_path), str(tmp_path)),
        nprocs=2, join=True)
    first = json.loads((tmp_path / "rank0.json").read_text())
    second = json.loads((tmp_path / "rank1.json").read_text())
    assert first["local_rows"] + second["local_rows"] == len(rows)
    assert first["local_rows"] == 3 and second["local_rows"] == 3
    for result in (first, second):
        assert result["mean"] == pytest.approx(expected_mean,
                                               rel=1e-5, abs=1e-5)
        assert set(result["block"]) == set(expected_block)
        for kind in expected_block:
            assert result["block"][kind][1] == expected_block[kind][1]
            assert result["block"][kind][0] == pytest.approx(
                expected_block[kind][0], rel=1e-5, abs=1e-5)
    assert first["block"] == second["block"], (
        "every rank must hold the same global per-type block")


def test_chunk_pad_power_of_two_changes_padding_not_losses(tmp_path,
                                                           monkeypatch):
    """Power-of-two chunk width changes the padded cost, not the step losses.

    lr 0 makes the step losses a pure function of the padded forward's masked
    logits. The power-of-two arm pads a chunk's width above its longest row,
    so its recorded padded cost must be strictly larger than the shipped
    per-row cost, while the losses match within tolerance.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:q{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX,
                f"Option {option}." + "w" * (index + 1), 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    def run(name, extra):
        out = tmp_path / name
        argv = [
            "train_panel2_lora.py", "--plan", str(plan),
            "--output", str(out), "--world", "1", "--device", "cpu",
            "--lr", "0", "--epochs", "1", "--batch-rows", "2",
            "--plan-unpermuted-noul", "--frozen-loss-sample", "1",
            "--phase-profile", "2",
        ] + extra
        monkeypatch.setattr(sys, "argv", argv)
        assert module.main() == 0
        payload = json.loads((out / "shard_0.json").read_text())
        profile = json.loads((out / "phase_profile_rank0.json").read_text())
        return payload, profile

    shipped, shipped_profile = run("shipped", [])
    padded, padded_profile = run("padded", [
        "--chunk-rows", "2", "--chunk-tokens", "1000000",
        "--chunk-ratio", "1.0", "--chunk-pad-power-of-two",
    ])
    assert padded["step_losses"] == pytest.approx(
        shipped["step_losses"], rel=1e-6, abs=1e-6)
    assert padded_profile["chunking_this_rank"]["pad_power_of_two"] is True
    assert shipped_profile["chunking_this_rank"]["pad_power_of_two"] is False
    padded_meta = json.loads(
        (tmp_path / "padded" / "metrics_rank0.jsonl").read_text().splitlines()[0])
    shipped_meta = json.loads(
        (tmp_path / "shipped" / "metrics_rank0.jsonl").read_text().splitlines()[0])
    assert padded_meta["meta"]["batch"]["chunk_pad_power_of_two"] is True
    assert shipped_meta["meta"]["batch"]["chunk_pad_power_of_two"] is False
    assert sum(padded_profile["padded_cost_this_rank"]) > sum(
        shipped_profile["padded_cost_this_rank"])
    assert all(
        width & (width - 1) == 0
        for width in padded_profile["padded_cost_this_rank"]
        if width)


def test_chunk_pad_power_of_two_requires_chunk_flags(tmp_path, monkeypatch):
    module = importlib.import_module("model.scripts.train_panel2_lora")
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(tmp_path / "plan.jsonl"),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--chunk-pad-power-of-two",
    ])
    with pytest.raises(SystemExit, match="--chunk-pad-power-of-two needs"):
        module.main()


def test_chunked_and_serial_two_step_trajectories_match_fp32():
    """Two optimizer steps serial vs power-of-two chunks: same weights.

    The one-step gradient test cannot see an optimizer-state or accumulation
    difference between paths. This steps the same tiny model twice with lr >
    0, applying each step's losses with the nominal row divisor, and checks
    both the losses and the resulting parameters agree.
    """
    import torch
    from model.scripts.train_panel2_lora import (
        chunk_code_logits, chunk_inputs, chunk_loss, next_power_of_two_width,
        target_loss,
    )

    module = importlib.import_module("model.scripts.train_panel2_lora")
    tokenizer = _CharTokenizer()
    rows = _batch_rows(6)
    code_ids = {"+": 0, "-": 1}
    nominal = len(rows)
    row_loss = lambda row, value: target_loss(value, row.gold, "onehot")

    def train(chunked):
        torch.manual_seed(11)
        model = _tiny_lm(seed=11)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.05,
                                      weight_decay=0.01)
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            if chunked:
                prompts = [module.prompt_of(row) for row in rows]
                encoded = tokenizer(prompts, return_tensors="pt",
                                    padding=True, add_special_tokens=False)
                width = next_power_of_two_width(
                    int(encoded["input_ids"].shape[1]))
                inputs = chunk_inputs(tokenizer, rows, "cpu", width=width,
                                      encoded=encoded)
                values = chunk_code_logits(model, tokenizer, rows, code_ids,
                                           "cpu", encoded=inputs)
                loss = chunk_loss(rows, values, row_loss, nominal)
            else:
                total = None
                for row in rows:
                    prompt = module.prompt_of(row)
                    encoded = tokenizer(prompt, return_tensors="pt",
                                        add_special_tokens=False)
                    values = chunk_code_logits(model, tokenizer, [row],
                                               code_ids, "cpu",
                                               encoded=chunk_inputs(
                                                   tokenizer, [row], "cpu",
                                                   encoded=encoded))
                    term = row_loss(row, values[0]) / nominal
                    total = term if total is None else total + term
                loss = total
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        state = {name: parameter.detach().clone()
                 for name, parameter in model.named_parameters()}
        return losses, state

    serial_losses, serial_state = train(False)
    chunked_losses, chunked_state = train(True)
    assert chunked_losses == pytest.approx(serial_losses, rel=1e-5,
                                           abs=1e-6)
    for name in serial_state:
        assert torch.allclose(chunked_state[name], serial_state[name],
                              atol=1e-5, rtol=1e-4), name


def test_a_short_row_in_a_padded_chunk_keeps_its_own_tokens_and_loss():
    """Padded chunk rows keep their token counts, positions and per-row loss."""
    import torch
    from model.scripts.train_panel2_lora import (
        chunk_code_logits, chunk_inputs, target_loss,
    )

    module = importlib.import_module("model.scripts.train_panel2_lora")
    model = _tiny_lm().eval()
    tokenizer = _CharTokenizer()
    rows = _batch_rows(3, growth=4)  # row 0 shortest, row 2 longest
    code_ids = {"+": 0, "-": 1}
    inputs = chunk_inputs(tokenizer, rows, "cpu")
    input_ids, attention, positions = inputs
    # Right padding: each row's real count equals its own prompt length.
    expected_counts = []
    for row in rows:
        prompt = module.prompt_of(row)
        encoded = tokenizer(prompt, return_tensors="pt",
                            add_special_tokens=False)
        expected_counts.append(int(encoded["attention_mask"].sum()))
    assert attention.sum(-1).tolist() == expected_counts
    for index, count in enumerate(expected_counts):
        assert positions[index][:count].tolist() == list(range(count))
        # No real token after the row's own count; pads are masked.
        assert int(attention[index, count:].sum()) == 0
    with torch.no_grad():
        chunk_values = chunk_code_logits(model, tokenizer, rows, code_ids,
                                         "cpu", encoded=inputs)
        single_values = []
        for row in rows:
            prompt = module.prompt_of(row)
            encoded = tokenizer(prompt, return_tensors="pt",
                                add_special_tokens=False)
            single_values.append(chunk_code_logits(
                model, tokenizer, [row], code_ids, "cpu",
                encoded=chunk_inputs(tokenizer, [row], "cpu",
                                     encoded=encoded))[0])
    for row, chunk_value, single_value in zip(rows, chunk_values,
                                              single_values):
        assert chunk_value.shape[0] == len(row.codes)
        chunk_loss_value = float(target_loss(chunk_value, row.gold, "onehot"))
        single_loss_value = float(target_loss(single_value, row.gold, "onehot"))
        assert chunk_loss_value == pytest.approx(single_loss_value, rel=1e-5,
                                                 abs=1e-5)


def test_frozen_reference_reduction_does_not_depend_on_world_division(tmp_path,
                                                                     monkeypatch):
    """The epoch reference reduce must not divide an already-global block.

    With a single sample row and world=2, the pre-fix epoch reduce summed the
    already-global frozen block twice and divided by 2, which still gives the
    same ratio for one type but makes the stored block look per-rank. Here the
    epoch block is reduced alone, and the frozen block is taken from the
    already-reduced helper result unchanged: per-type rows must be the global
    sample count, not half of it.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:f{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(2) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    calls = []

    def all_reduce(tensor, op=None):
        calls.append((tensor.numel(), str(tensor.dtype)))

    monkeypatch.setattr(module.dist, "all_reduce", all_reduce)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "2", "--rank", "0",
        "--device", "cpu", "--lr", "0", "--epochs", "1",
        "--batch-rows", "1", "--plan-unpermuted-noul",
        "--frozen-loss-sample", "1",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    # The helper's single-row shard is the frozen block here (all_reduce is a
    # no-op in the one-process harness); the epoch reduce must not divide it
    # by world a second time. The old code would store 0.5 rows here.
    assert payload["stop_reference"]["frozen"]["per_type"]["choice"]["rows"] == 1
    assert payload["frozen_sample_rows"] == 1


def test_a_later_row_cannot_change_an_earlier_rows_logits():
    """Perturb the chunk's last row; the earlier rows must not move at all.

    A mask-shaped check can pass while a concatenated sequence still leaks, so
    this asserts equality of the logits themselves.
    """
    import torch
    from model.scripts.train_panel2_lora import chunk_code_logits

    model = _tiny_lm().eval()
    tokenizer = _CharTokenizer()
    rows = _batch_rows(3)
    code_ids = {"+": 0, "-": 1}
    with torch.no_grad():
        before = chunk_code_logits(model, tokenizer, rows, code_ids, "cpu")
        # Same length, different tokens: a length change would alter the
        # batch's padding width and with it the kernel tiling, which moves
        # other rows' logits in the last bits without any attention leak.
        rows[-1].texts = [text.replace("x", "y") for text in rows[-1].texts]
        after = chunk_code_logits(model, tokenizer, rows, code_ids, "cpu")
    for index in (0, 1):
        assert torch.equal(before[index], after[index]), (
            f"row {index}'s logits moved when the last row's tokens changed")
    assert not torch.equal(before[2], after[2]), (
        "the perturbation must reach its own row, or the test proves nothing")


def test_position_ids_restart_at_zero_for_every_row():
    """A chunked forward must not inherit the previous row's positions."""
    import torch
    from model.scripts.train_panel2_lora import chunk_inputs

    rows = _batch_rows(3, growth=5)
    _, attention, positions = chunk_inputs(_CharTokenizer("left"), rows, "cpu")
    for index in range(len(rows)):
        real = attention[index].bool()
        count = int(real.sum())
        first = int(torch.argmax(real.long()))
        assert positions[index][first].item() == 0
        assert positions[index][first:first + count].tolist() == list(range(count))


def test_the_payload_records_the_tokens_the_chunks_carried(tmp_path,
                                                           monkeypatch):
    """Real and padded tokens per step, and the assignment rule, are recorded."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:c{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX,
                f"Option {option}.{'z' * (2 * index + 2 * option)}", 2)
        for index in range(8) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--chunk-tokens", "4096", "--balance-rows", "--phase-profile", "4",
    ])
    assert module.main() == 0
    profile = json.loads(
        (tmp_path / "out" / "phase_profile_rank0.json").read_text())
    chunking = profile["chunking_this_rank"]
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    steps = len(profile["steps"])
    assert chunking["tokens"] == 4096
    assert len(chunking["real_tokens_per_step"]) == steps
    assert len(profile["padded_cost_this_rank"]) == steps
    assert "padded_cost_this_rank" not in chunking, (
        "the padded series is emitted once, at the profile payload's top level")
    pairs = list(zip(chunking["real_tokens_per_step"],
                     profile["padded_cost_this_rank"]))
    assert all(padded >= real for real, padded in pairs)
    assert any(padded > real for real, padded in pairs), (
        "the fake tokenizer's uneven lengths must produce some padding")
    assert len(chunking["forwards_per_step"]) == steps
    assert all(count >= 1 for count in chunking["forwards_per_step"])
    assert all(sum(sizes) == 2 for sizes in chunking["chunk_sizes"]), (
        "each step holds two rows, so its chunks must account for two")
    assert all(rows == 2 for rows in chunking["rows_per_step"])
    assert sum(chunking["chunk_decision_counts"].values()) == steps
    assert set(chunking["chunk_decision_counts"]) <= {
        "chunk_tokens", "ratio", "chunk_rows", "budget_non_binding"}
    assert len(chunking["chunk_decision_per_step"]) == steps
    assert payload["row_assignment"]["rule"] == "balanced_by_length"
    assert payload["row_assignment"]["digest_this_rank"] is not None


def test_chunking_does_not_change_the_step_losses(tmp_path, monkeypatch):
    """Same plan at lr 0: chunked and one-row forwards give the same history.

    This pins the call site's divisor. With the chunk's own row count as the
    divisor, a step of two one-row chunks records twice the loss of the same
    step with one two-row forward.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:h{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    def history(chunk_rows):
        argv = [
            "train_panel2_lora.py", "--plan", str(plan),
            "--output", str(tmp_path / f"out{chunk_rows}"), "--world", "1",
            "--device", "cpu", "--lr", "0", "--epochs", "1",
            "--batch-rows", "2", "--plan-unpermuted-noul",
            "--frozen-loss-sample", "1",
        ]
        if chunk_rows:
            argv.extend(["--chunk-rows", str(chunk_rows)])
        monkeypatch.setattr(sys, "argv", argv)
        assert module.main() == 0
        payload = json.loads(
            (tmp_path / f"out{chunk_rows}" / "shard_0.json").read_text())
        return payload["step_losses"]

    chunked = history(1)
    whole = history(0)
    assert len(chunked) == len(whole) == 2
    assert chunked == pytest.approx(whole, rel=1e-9)


def test_the_mask_sum_is_the_rows_own_tokenisation():
    """The count the step carries is the mask's sum, row by row.

    The mask is what defines "tokens" here: it excludes the pads that
    chunk_inputs adds and follows a wrapped step's repeated rows. This test
    tokenises a second time on purpose; production must not, and the assertion
    that the two agree is what makes the mask the definition rather than a
    coincidence of one fixture.
    """
    from model.scripts.train_panel2_lora import add_mask_tokens, chunk_inputs

    module = importlib.import_module("model.scripts.train_panel2_lora")
    rows = _batch_rows(3, growth=1)
    rows[1].q_type = "score"
    # A tokenizer whose width follows the text, so the rows differ in length
    # and the padding is real.
    class Tokenizer:
        def __call__(self, text, return_tensors=None, add_special_tokens=False,
                     padding=False):
            import torch

            texts = [text] if isinstance(text, str) else list(text)
            widths = [len(item) for item in texts]
            width = max(widths)
            ids = torch.zeros(len(texts), width, dtype=torch.long)
            mask = torch.zeros(len(texts), width, dtype=torch.long)
            for index, item_width in enumerate(widths):
                ids[index, :item_width] = 1
                mask[index, :item_width] = 1
            return {"input_ids": ids, "attention_mask": mask}

    tokenizer = Tokenizer()
    encoded = chunk_inputs(tokenizer, rows, "cpu")
    tokens = {}
    add_mask_tokens(tokens, rows, encoded)
    expected = {}
    for row in rows:
        fresh = tokenizer(module.prompt_of(row),
                          add_special_tokens=False)["input_ids"]
        count = int(fresh.shape[-1])
        expected[row.q_type] = expected.get(row.q_type, 0) + count
    assert tokens == expected
    assert tokens["score"] > 0 and tokens["choice"] > 0


def test_the_step_log_states_its_own_type_mix(tmp_path, monkeypatch, capsys):
    """A step whose mix is not the plan's must say so in its own line.

    The plan is 2 choice rows to 4 score rows, at two rows per step, and the
    score prompts carry two extra characters, which wraps the fake tokenizer's
    width rule down by one: the score rows take fewer tokens than the choice
    rows, so a type's token share is not its row share. Step 3 is both score
    rows, so it carries no choice row at all while the plan's pinned mix is a
    third choice. The payload keeps the same count per step, which is what a
    run with --log-every above one relies on.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = []
    order = [("c0", "choice", 2), ("s0", "score", 3), ("c1", "choice", 2),
             ("s1", "score", 3), ("s2", "score", 3), ("s3", "score", 3)]
    for row_id, q_type, n_options in order:
        # The fake tokenizer's width varies with the text's length modulo
        # three, so two extra characters make a score prompt shorter.
        pad = "" if q_type == "choice" else "yy"
        for option in range(n_options):
            gold = 1 if q_type == "score" else 0
            records.append(_record(f"corpus:{row_id}", option,
                                   1 if option == gold else 0, q_type,
                                   CHOICE_PREFIX, f"Option {option}." + pad,
                                   n_options))
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
        "--log-every", "1", "--phase-profile", "1",
    ])
    assert module.main() == 0
    printed = [line for line in capsys.readouterr().out.splitlines()
               if "step " in line]
    step_lines = [line for line in printed if "types_this_rank" in line]
    assert len(step_lines) == 3, "every logged step states its own mix"

    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    recorded = payload["composition_per_step"]
    assert [entry["epoch"] for entry in recorded] == [1, 1, 1]
    assert [entry["step"] for entry in recorded] == [1, 2, 3]
    assert recorded[2]["rows"] == {"choice": 0, "score": 2}
    for entry in recorded:
        assert sum(entry["rows"].values()) == 2
        assert entry["tokens_total"] == sum(entry["tokens"].values())

    # Step 1 is one choice row and one score row: the same row share, but the
    # choice prompt is longer, so its token share is not 50%.
    first = recorded[0]
    share = 100.0 * first["tokens"]["choice"] / first["tokens_total"]
    row_share = 100.0 * first["rows"]["choice"] / 2
    assert share != pytest.approx(row_share, abs=1.0), (
        "the fixture must give one type a materially longer prompt, or the "
        "token share cannot be distinguished from the row share")
    line = [entry for entry in step_lines if "step 1/3" in entry][0]
    assert f"choice 1r {share:.1f}%" in line
    assert f"choice 1r {row_share:.1f}%" not in line

    third = [entry for entry in step_lines if "step 3/3" in entry][0]
    assert "choice 0r 0.0%" in third
    assert "score 2r 100.0%" in third

    # The plain path's counts, checked against a fresh tokenisation of the
    # rows that step actually carried. Without this the recorded numbers are
    # only ever compared with themselves.
    rows, _, _ = module.build_rows(plan.read_bytes(), noul_gold="position",
                                   plan_unpermuted_noul=True)
    train = [row for row in rows if row.split == "train"]
    expected = {}
    for row in train[:2]:
        width = len(fake.tokenizer(module.prompt_of(row),
                                   add_special_tokens=False)["input_ids"])
        expected[row.q_type] = expected.get(row.q_type, 0) + width
    assert recorded[0]["tokens"] == expected

    # The phase profile carries the run's totals, not a second per-step list.
    profile = json.loads(
        (tmp_path / "out" / "phase_profile_rank0.json").read_text())
    totals = profile["composition_totals_this_rank"]
    assert totals["choice"]["rows"] == 2
    assert totals["score"]["rows"] == 4
    assert totals["choice"]["tokens"] == sum(
        entry["tokens"]["choice"] for entry in recorded)
    assert "composition_per_step" not in profile


def test_a_chunked_step_records_the_mask_sum_of_its_rows(tmp_path,
                                                        monkeypatch):
    """The chunked path's counts are the masks of the chunks it presents.

    --chunk-tokens 4096 never splits rows this short, so the chunked branch is
    taken with one chunk per step: the point here is that a run with chunking
    on reads the composition at all, from the tensors chunk_inputs built.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    # Unequal prompt lengths within each pair, so a chunk's padded width
    # differs from its rows' own token counts: a count that took the width
    # would be wrong for every row but the longest.
    records = [
        _record(f"corpus:c{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX,
                f"Option {option}." + ("yy" if index % 2 else ""), 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "1",
        "--log-every", "1", "--chunk-tokens", "4096",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    recorded = payload["composition_per_step"]
    rows, _, _ = module.build_rows(plan.read_bytes(), noul_gold="position",
                                   plan_unpermuted_noul=True)
    train = [row for row in rows if row.split == "train"]
    assert recorded, "a chunked run must record a mix"
    for entry, pair in zip(recorded, (train[0:2], train[2:4])):
        expected = {}
        for row in pair:
            width = len(fake.tokenizer(module.prompt_of(row),
                                       add_special_tokens=False)["input_ids"])
            expected[row.q_type] = expected.get(row.q_type, 0) + width
        assert entry["tokens"] == expected


def test_a_second_epoch_is_recorded_as_a_second_epoch(tmp_path, monkeypatch):
    """Two passes write (2, step) entries, not step 1 twice."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:g{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(6) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "2", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "1",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    recorded = payload["composition_per_step"]
    assert [entry["epoch"] for entry in recorded] == [1, 1, 1, 2, 2, 2]
    assert [entry["step"] for entry in recorded] == [1, 2, 3, 1, 2, 3]


def test_the_mix_line_prints_a_type_the_plan_does_not_have():
    """A type outside the plan's order is printed, not dropped.

    A plan-derived fixture cannot produce one, since a step's rows come from
    the plan; the union is defensive, so the formatter is tested directly.
    """
    from model.scripts.train_panel2_lora import step_mix_text

    text = step_mix_text({"noul": 1, "choice": 1}, {"noul": 10, "choice": 5},
                         ["choice", "score"])
    assert "noul 1r 66.7%" in text
    assert "choice 1r 33.3%" in text
    assert "score 0r 0.0%" in text
def test_bucket_rows_uses_the_smallest_fixed_width():
    """A row lands in the smallest bucket that holds it, and only there."""
    from model.scripts.train_panel2_lora import bucket_rows, bucket_width

    rows = _batch_rows(5, growth=1)
    counts = {id(row): width for row, width
              in zip(rows, [100, 600, 512, 3000, 4096])}
    groups = bucket_rows(rows, counts, (512, 1024, 2048, 4096))
    assert [(width, len(group)) for width, group in groups] == [
        (512, 2), (1024, 1), (4096, 2)]
    assert bucket_width(5000, (512, 4096)) is None


def test_the_bucket_deal_partitions_the_step_and_levels_the_cost():
    """The deal beats the token deal on a fixture where they must differ.

    The earlier fixture tied: the token deal's split happened to cost the same
    as the bucket deal's, so asserting ``<=`` passed whether or not the bucket
    cost was used. Here one rank must take two wide rows and the other the six
    narrow ones, which the token deal's split does not do: it sends rows by
    token count and pays three buckets on one rank where two suffice. The
    assertion is strict against the token deal; the deal is a cost-modelled
    heuristic and does not claim to reach the best partition, so no optimality
    is asserted.
    """
    from model.scripts.train_panel2_lora import (
        bucket_cost, bucket_rows, deal_rows, deal_rows_by_bucket_cost,
    )

    lengths = [1500, 1600, 400, 400, 400, 400, 400, 400]
    rows = _batch_rows(len(lengths))
    counts = {id(row): length for row, length in zip(rows, lengths)}
    widths = (512, 1024, 2048)
    tokens = deal_rows(rows, counts, 2)
    bucketed = deal_rows_by_bucket_cost(rows, counts, 2, 2, widths)
    assert sorted(row.row_id for load in bucketed for row in load) == sorted(
        row.row_id for row in rows)

    def busiest(loads):
        return max(bucket_cost(bucket_rows(load, counts, widths), 2)
                   for load in loads if load)

    assert busiest(bucketed) < busiest(tokens), (
        "on this fixture the token deal must be strictly worse, or the test "
        "cannot see which cost the deal used")


def test_bucketed_and_shipped_paths_record_the_same_history(tmp_path,
                                                           monkeypatch):
    """lr 0, one plan, bucketed against the shipped path: the same step losses.

    The bucket pads to a fixed width and a full batch, which changes the
    kernel tiling but not the computation; the history is the check that the
    masks and position ids still describe the same problem. The rows differ in
    length so that two buckets are presented within one step: a uniform batch
    is the easy case, and padding a bucket that holds one row at a narrow
    bucket is the one this exists to protect.

    The two arms must be shown to have run differently in this same test, or
    "they agreed on the losses" is satisfied by both taking the shipped path.
    The fixture is stated so the shapes can be checked against it: a local
    tokenizer of width 4 + len(prompt) % 7 gives rows of 10, 5, 7 and 6 tokens
    in that order, two rows per step, and the ladder is 6 and 11. Step 1 is
    the 10 and 5, step 2 the 7 and 6, so each step presents (2, 11) and (2, 6):
    22 and 12 padded tokens against 15 and 13 real. Bucket 6 holds a row that
    fills it exactly and one that does not; bucket 11 holds two rows shorter
    than its width, so both buckets carry visible excess.

    The assertion is strict because the shipped path encodes one row per
    forward and pads nothing across rows, so its padded total is exactly its
    real token count — that is what makes the two totals comparable — while
    every bucket forward here pads both the width and the batch. If someone
    later changes the fixture so that padded equals real on both arms, the
    fixture is wrong for this test rather than the assertion too strong.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")

    class WideTokenizer:
        """Widths of 4 to 10, so a ladder of 6 and 11 separates the rows."""

        def __call__(self, text, return_tensors=None, add_special_tokens=False,
                     padding=False):
            import torch

            texts = [text] if isinstance(text, str) else list(text)
            widths = [4 + len(item) % 7 for item in texts]
            width = max(widths)
            ids = torch.zeros(len(texts), width, dtype=torch.long)
            mask = torch.zeros(len(texts), width, dtype=torch.long)
            for index, item_width in enumerate(widths):
                ids[index, width - item_width:] = 1
                mask[index, width - item_width:] = 1
            if return_tensors is None:
                # The trainer counts a prompt with len(input_ids), so the
                # tensor-free call must return the id list, as the real
                # tokenizer does.
                single = isinstance(text, str)
                return {"input_ids": ids[0].tolist() if single else ids.tolist(),
                        "attention_mask": (mask[0].tolist() if single
                                           else mask.tolist())}
            return {"input_ids": ids, "attention_mask": mask}

    # Rows of 10, 5, 7 and 6 tokens in plan order.
    records = [
        _record(f"corpus:b{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX + "z" * (index % 3),
                f"Option {option}." + "y" * (index % 2), 2)
        for index in (0, 3, 1, 2) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    fake.tokenizer = WideTokenizer()
    monkeypatch.setattr(module, "load_causal_lm",
                        lambda *a, **k: (fake, fake.tokenizer))

    def history(bucket):
        out = tmp_path / f"out{bucket}"
        argv = [
            "train_panel2_lora.py", "--plan", str(plan),
            "--output", str(out), "--world", "1",
            "--device", "cpu", "--lr", "0", "--epochs", "1",
            "--batch-rows", "2", "--plan-unpermuted-noul",
            "--frozen-loss-sample", "1", "--phase-profile", "1",
        ]
        if bucket:
            argv.extend(["--bucket-tokens", bucket])
        monkeypatch.setattr(sys, "argv", argv)
        assert module.main() == 0
        payload = json.loads((out / "shard_0.json").read_text())
        profile = json.loads((out / "phase_profile_rank0.json").read_text())
        return payload, profile

    shipped, shipped_profile = history("")
    # Buckets of 6 and 11 against rows of 10, 5, 7 and 6: bucket 6 takes the
    # 5 and the 6, bucket 11 the 10 and the 7, so both buckets open and both
    # pad.
    bucketed, bucketed_profile = history("6,11")
    assert bucketed["step_losses"] == pytest.approx(shipped["step_losses"],
                                                    rel=1e-6)

    # The arms ran differently in this same test. Strict, per the fixture:
    # the bucketed arm pads each row to its bucket's width and the batch to
    # rows-per-forward, the shipped arm pads each row only to its chunk's
    # longest, so the bucketed total is strictly larger unless every row
    # exactly fills its bucket — which these rows do not.
    bucketed_padded = sum(bucketed_profile["padded_cost_this_rank"])
    shipped_padded = sum(shipped_profile["padded_cost_this_rank"])
    assert bucketed_padded > shipped_padded, (
        f"the arms must not have padded identically, or the equivalence "
        f"certifies one path twice: bucketed {bucketed_padded} against "
        f"shipped {shipped_padded}")
    assert bucketed["bucketing"]["widths"] == [6, 11]
    assert bucketed["bucketing"]["prewarm_seconds_this_rank"] > 0
    assert len(bucketed["bucketing"]["groups_per_step"]) == 2
    assert bucketed["bucketing"]["prewarm_shapes_this_rank"] == [[2, 6],
                                                                 [2, 11]]


def test_the_bucketed_profile_records_each_forwards_actuals(tmp_path,
                                                            monkeypatch):
    """One timed record per padded forward, and only under --phase-profile.

    The deal's cost model is only checkable if the run states what each
    bucket really cost on that rank: the width and rows it presented, and
    its own forward and backward seconds. The sum of the recorded forwards
    must be the profile's forward phase for that step, or the records do
    not describe the step they are attached to.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    # Four rows, one long, two ranks at two rows each: the wide row is dealt
    # to one rank alone, so that rank presents one real row padded to two. A
    # fixture whose every forward is full cannot tell whether pad_rows was
    # passed at all.
    records = [
        _record(f"corpus:b{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX,
                f"Option {option}." + ("y" * (2 if index else 0)), 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    def payload(profile_steps):
        out = tmp_path / f"out{profile_steps}"
        argv = [
            "train_panel2_lora.py", "--plan", str(plan),
            "--output", str(out), "--world", "2", "--rank", "0",
            "--device", "cpu", "--lr", "0", "--epochs", "1",
            "--batch-rows", "2", "--plan-unpermuted-noul",
            "--frozen-loss-sample", "1", "--bucket-tokens", "9,10",
        ]
        if profile_steps:
            argv.extend(["--phase-profile", str(profile_steps)])
        monkeypatch.setattr(sys, "argv", argv)
        assert module.main() == 0
        payload_data = json.loads((out / "shard_0.json").read_text())
        if not profile_steps:
            return payload_data, None
        return (payload_data,
                json.loads((out / "phase_profile_rank0.json").read_text()))

    unprofiled, _ = payload(0)
    assert unprofiled["bucketing"]["actuals_per_forward"] == [], (
        "timing carries a synchronise; it must not appear on a run that "
        "did not ask for it")

    recorded, profile = payload(1)
    actuals = recorded["bucketing"]["actuals_per_forward"]
    # The phase profile is written before the epoch-end evaluation, so the
    # per-bucket cost a measurement run was made for must be in it too.
    assert profile["bucketing_this_rank"]["actuals_per_forward"] == actuals
    assert len(actuals) == (
        profile["chunking_this_rank"]["forwards_per_step"][0]) == len(
        [item for item in actuals if item["step"] == 1])
    assert any(item["rows"] == 1 for item in actuals), (
        "the fixture must present a partly filled bucket, or the padded batch "
        "dimension is not under test")
    for item in actuals:
        assert item["width"] in (9, 10)
        assert 1 <= item["rows"] <= 2
        # The shape is read from the tensor that was presented, so this pins
        # the padded batch dimension as well as the width: dropping pad_rows
        # would present (rows, width) and fail here.
        assert item["shape"] == [2, item["width"]]
        assert item["padded_tokens"] == item["shape"][0] * item["shape"][1]
        assert item["forward"] > 0 and item["backward"] > 0
    assert recorded["bucketing"]["prewarm_shapes_this_rank"] == [[2, 9],
                                                                 [2, 10]]
    assert profile["bucketing_this_rank"]["prewarm_shapes_this_rank"] == [
        [2, 9], [2, 10]]

    # The deal chose this rank's rows, so the payload names the rule and
    # records a digest over them. The strided window's digest is computed here
    # from the plan: if the deal were bypassed and the forwarding kept, the
    # digest would be the strided one and this assertion would fail.
    assignment = recorded["row_assignment"]
    assert assignment["rule"] == "bucket_cost"
    assert assignment["digest_this_rank"] is not None
    rows_for_digest, _, _ = module.build_rows(
        plan.read_bytes(), noul_gold="position", plan_unpermuted_noul=True)
    train = [row for row in rows_for_digest if row.split == "train"]
    shard = train[0::2]
    strided_ids = [shard[position]
                   for position in module.batch_indices(1, 2, len(shard))]
    strided = hashlib.sha256(
        "\n".join(row.row_id for row in strided_ids).encode()).hexdigest()
    assert assignment["digest_this_rank"] != strided, (
        "the recorded assignment must be the deal's, not the strided window")
    first = [item for item in actuals if item["step"] == 1]
    assert sum(item["forward"] for item in first) == pytest.approx(
        profile["steps"][0]["forward"], rel=1e-6)
    assert sum(item["backward"] for item in first) == pytest.approx(
        profile["steps"][0]["backward"], rel=1e-6)


def test_bucket_cost_charges_each_forward_the_fitted_model():
    """The cost is per forward, and the quadratic term does not compound.

    The fitted model is `call + token x padded + squared x padded^2` for one
    padded forward. A rank with two forwards of the same width pays twice one
    forward, not one forward of the summed tokens: squaring the rank's total
    would bill it for forwards it never makes.
    """
    from model.scripts.train_panel2_lora import (
        BUCKET_CALL_SECONDS, BUCKET_TOKEN_SECONDS,
        BUCKET_TOKEN_SQUARED_SECONDS, bucket_cost,
    )

    width, batch = 1024, 8
    padded = batch * width
    one = (BUCKET_CALL_SECONDS + padded * BUCKET_TOKEN_SECONDS
           + padded * padded * BUCKET_TOKEN_SQUARED_SECONDS)
    assert one > 0
    assert bucket_cost([(width, [None] * 8)], batch) == pytest.approx(one)
    assert bucket_cost([(width, [None] * 9)], batch) == pytest.approx(2 * one)
    assert bucket_cost([(width, [None] * 16)], batch) == pytest.approx(2 * one)
    # Two widths pay their own terms, and the widths differ in price.
    other = 2048
    other_padded = batch * other
    one_wide = (BUCKET_CALL_SECONDS + other_padded * BUCKET_TOKEN_SECONDS
                + other_padded * other_padded * BUCKET_TOKEN_SQUARED_SECONDS)
    assert bucket_cost([(width, [None] * 8), (other, [None] * 8)],
                       batch) == pytest.approx(one + one_wide)
    assert one_wide > 2 * one, "the fitted model is superlinear in width"


def test_the_cost_model_constants_are_pinned_literally():
    """The three constants are quoted in the PR body and in note 13.

    A retune that leaves the form correct would keep the cost-model test green,
    because that test derives its expectation from the constants. These three
    numbers decide how the deal ranks buckets, and they appear in text outside
    this repository's tests, so a silent change would make both false. If this
    fails, check the note and the body as well as the test.
    """
    from model.scripts.train_panel2_lora import (
        BUCKET_CALL_SECONDS, BUCKET_TOKEN_SECONDS,
        BUCKET_TOKEN_SQUARED_SECONDS,
    )

    assert BUCKET_CALL_SECONDS == pytest.approx(0.0219)
    assert BUCKET_TOKEN_SECONDS == pytest.approx(0.0001134)
    assert BUCKET_TOKEN_SQUARED_SECONDS == pytest.approx(1.358e-9)


def test_a_row_above_the_largest_bucket_is_refused_before_the_loop(tmp_path,
                                                                  monkeypatch):
    """The refusal is at startup, not an exception that takes ranks down."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:r{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX + "x" * (index % 3), f"Option {option}.", 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "1",
        "--bucket-tokens", "8",
    ])
    with pytest.raises(SystemExit) as failure:
        module.main()
    assert "above the largest bucket" in str(failure.value)


def test_the_bucket_flags_refuse_incompatible_combinations(tmp_path,
                                                           monkeypatch):
    """Each refusal is argument-time, and each one is a stated contract.

    A repeated width, a chunk flag and the other balancer each contradict the
    bucket path's own definition of the step, so each is refused rather than
    silently preferring one of the two.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:o{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(2) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    base = [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "1",
    ]
    for extra in (["--bucket-tokens", "512,512"],
                  ["--bucket-tokens", "2048,1024"],
                  ["--bucket-tokens", "512", "--chunk-tokens", "1024"],
                  ["--bucket-tokens", "512", "--chunk-rows", "2"],
                  ["--bucket-tokens", "512", "--balance-rows"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            module.main()


def test_eval_only_skips_the_prewarm(tmp_path, monkeypatch):
    """The prewarm is a training cost; an eval-only run must not pay it."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:e{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--eval-only", "--batch-rows", "2", "--plan-unpermuted-noul",
        "--bucket-tokens", "512,1024",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    assert payload["bucketing"]["prewarm_seconds_this_rank"] == 0
    assert payload["bucketing"]["prewarm_shapes_this_rank"] == []


def test_a_bucketed_step_sums_its_mix_over_every_bucket(tmp_path,
                                                         monkeypatch):
    """A step spread over two buckets reports the step's mix, not one bucket's.

    Two choice rows take ten tokens and two score rows eight, so with buckets
    9 and 10 every step presents one bucket of each type. A count scoped to a
    single forward would report only that bucket's type, which is the failure
    the union of bucketing and the mix log introduces and no other test
    reaches.
    """
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = []
    order = [("c0", "choice", 2), ("s0", "score", 3), ("c1", "choice", 2),
             ("s1", "score", 3)]
    for row_id, q_type, n_options in order:
        pad = "" if q_type == "choice" else "yy"
        for option in range(n_options):
            gold = 1 if q_type == "score" else 0
            records.append(_record(f"corpus:{row_id}", option,
                                   1 if option == gold else 0, q_type,
                                   CHOICE_PREFIX, f"Option {option}." + pad,
                                   n_options))
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "1",
        "--log-every", "1", "--bucket-tokens", "9,10",
        "--phase-profile", "2",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    recorded = payload["composition_per_step"]
    rows, _, _ = module.build_rows(plan.read_bytes(), noul_gold="position",
                                   plan_unpermuted_noul=True)
    train = [row for row in rows if row.split == "train"]
    assert len(train) == 4
    for entry, pair in zip(recorded, (train[0:2], train[2:4])):
        expected = {}
        for row in pair:
            width = len(fake.tokenizer(module.prompt_of(row),
                                       add_special_tokens=False)["input_ids"])
            expected[row.q_type] = expected.get(row.q_type, 0) + width
        assert entry["rows"] == {"choice": 1, "score": 1}
        assert entry["tokens"] == expected
        # Both types present means both buckets were counted: one bucket
        # holds choice rows and the other holds score rows.
        assert set(expected) == {"choice", "score"}


def test_the_chunk_decision_reports_the_knob_that_bound():
    """A step's label names the constraint that split its chunks, not the config."""
    from model.scripts.train_panel2_lora import (chunk_by_length,
                                                 chunk_decision_label)

    rows = _batch_rows(3, growth=1)
    counts = {id(rows[0]): 100, id(rows[1]): 90, id(rows[2]): 60}
    decisions = []
    chunk_by_length(rows, counts, 10 ** 6, 1.25, 0, decisions)
    assert decisions == ["ratio"]
    assert chunk_decision_label(decisions) == "ratio"
    decisions = []
    chunk_by_length(rows, counts, 120, 1.0, 0, decisions)
    assert decisions == ["chunk_tokens", "chunk_tokens"]
    assert chunk_decision_label(decisions) == "chunk_tokens"
    assert chunk_decision_label([]) == "budget_non_binding"
    rows = _batch_rows(4, growth=1)
    counts = {id(row): 100 for row in rows}
    decisions = []
    chunk_by_length(rows, counts, 10 ** 6, 1.0, 2, decisions)
    assert chunk_decision_label(decisions) == "chunk_rows"


def test_the_memory_budget_is_reported_not_silently_outranked(tmp_path,
                                                              monkeypatch):
    """Both budgets may be passed; the payload names which one decided."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:m{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "1",
        "--max-batch-tokens", "1000", "--chunk-rows", "1",
        "--chunk-ratio", "1.0", "--phase-profile", "2",
    ])
    assert module.main() == 0
    profile = json.loads(
        (tmp_path / "out" / "phase_profile_rank0.json").read_text())
    assert profile["chunking_this_rank"]["length_ratio"] == 1.0
    counts = profile["chunking_this_rank"]["chunk_decision_counts"]
    assert set(counts) <= {"chunk_tokens", "ratio", "chunk_rows",
                           "budget_non_binding"}
    assert sum(counts.values()) == len(profile["steps"])


def test_chunk_rows_fixes_the_forwards_per_rank():
    """--chunk-rows splits by row count whatever the token budget would allow."""
    from model.scripts.train_panel2_lora import chunk_by_length

    rows = _batch_rows(8, growth=1)
    counts = {id(row): 100 for row in rows}
    assert len(chunk_by_length(rows, counts, 10 ** 6, 1.0)) == 1
    assert len(chunk_by_length(rows, counts, 10 ** 6, 1.0, max_rows=2)) == 4
    assert len(chunk_by_length(rows, counts, 10 ** 6, 1.0, max_rows=1)) == 8


def test_the_ratio_branch_splits_a_short_row_from_a_long_one():
    """100/90/60 at ratio 1.25: 60 splits, 90 stays with 100; 1.0 cannot fire."""
    from model.scripts.train_panel2_lora import chunk_by_length

    rows = _batch_rows(3, growth=1)
    counts = {id(rows[0]): 100, id(rows[1]): 90, id(rows[2]): 60}
    chunks = chunk_by_length(rows, counts, 10 ** 6, 1.25)
    assert [[counts[id(row)] for row in chunk] for chunk in chunks] == [
        [100, 90], [60]]
    assert len(chunk_by_length(rows, counts, 10 ** 6, 1.0)) == 1


def test_a_balanced_step_trains_the_strided_batches_union():
    """The deal's rows are the strided step's rows, wrapped the same way.

    Ten rows over four ranks: shards of 3, 3, 2 and 2. On step 2 the shards
    wrap by their own lengths, so the union holds rows the global slice of the
    same size would not; a balanced run that trained a global window would be
    a different step on the wrapped step and nowhere else.
    """
    from model.scripts.train_panel2_lora import balanced_step_batch, batch_indices

    rows = _batch_rows(10, growth=3)
    counts = {id(row): len(row.texts[0]) + len(row.texts[1]) for row in rows}
    for step in (1, 2):
        expected = []
        for other in range(4):
            shard = rows[other::4]
            expected.extend(shard[index] for index in
                            batch_indices(step, 2, len(shard)))
        union = []
        for rank in range(4):
            union.extend(balanced_step_batch(step, rows, rank, 4, 2, counts))
        assert len(union) == 8
        assert sorted(row.row_id for row in union) == sorted(
            row.row_id for row in expected)


def test_the_recorded_step_loss_uses_the_gradient_divisor(tmp_path,
                                                          monkeypatch):
    """One step, two ranks, an uneven deal: the loss divides by nominal rows.

    Rank 0 is dealt one long row and rank 1 the three short ones. Divided by
    the nominal two rows the recorded losses are ln2/2 and 3*ln2/2; divided by
    each rank's own row count they would both be ln2, the mean of per-rank
    means that the fixed divisor exists to avoid.
    """
    import torch

    module = importlib.import_module("model.scripts.train_panel2_lora")
    specs = [("long", CHOICE_PREFIX + "x" * 600), ("s1", CHOICE_PREFIX),
             ("s2", CHOICE_PREFIX), ("s3", CHOICE_PREFIX)]
    records = [
        _record(f"corpus:{name}", option, 1 if option == 0 else 0, "choice",
                prefix, f"Option {option}.", 2)
        for name, prefix in specs for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    _fake_training_modules(module, monkeypatch)

    class WidthTokenizer:
        """One token per character, so the long prefix is a long prompt."""

        def __call__(self, text, return_tensors=None, padding=False,
                     add_special_tokens=False):
            texts = [text] if isinstance(text, str) else list(text)
            width = max(len(item) for item in texts)
            ids = [[1] * len(item) + [0] * (width - len(item)) for item in texts]
            mask = [[1] * len(item) + [0] * (width - len(item)) for item in texts]
            if return_tensors is None:
                single = isinstance(text, str)
                return {"input_ids": ids[0] if single else ids,
                        "attention_mask": mask[0] if single else mask}
            return {"input_ids": torch.tensor(ids),
                    "attention_mask": torch.tensor(mask)}

    fake, _ = module.load_causal_lm("unused", device="cpu", dtype=None)
    monkeypatch.setattr(module, "load_causal_lm",
                        lambda *a, **k: (fake, WidthTokenizer()))

    def run(rank, balance):
        argv = [
            "train_panel2_lora.py", "--plan", str(plan),
            "--output", str(tmp_path / f"out{rank}{balance}"), "--world", "2",
            "--rank", str(rank), "--device", "cpu", "--lr", "0", "--epochs", "1",
            "--batch-rows", "2", "--plan-unpermuted-noul",
            "--frozen-loss-sample", "1",
        ]
        if balance:
            argv.append("--balance-rows")
        monkeypatch.setattr(sys, "argv", argv)
        assert module.main() == 0
        payload = json.loads(
            (tmp_path / f"out{rank}{balance}" / f"shard_{rank}.json").read_text())
        return payload["epoch_mean_loss"]

    value = math.log(2.0)
    paired = sorted(run(rank, True) for rank in (0, 1))
    assert paired == pytest.approx([value / 2, 3 * value / 2], rel=1e-6)
    strided = [run(rank, False) for rank in (0, 1)]
    assert strided == pytest.approx([value, value], rel=1e-6)


def test_model_and_lora_targets_are_cli_configurable_and_recorded(tmp_path,
                                                                  monkeypatch):
    """The 0.6B matched rerun drives the trainer's model and target scope."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:m{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    seen = {}

    def load(model_name, *args, **kwargs):
        seen["model"] = model_name
        seen["freeze"] = kwargs.get("freeze")
        return fake, fake.tokenizer

    def inject(model, **kwargs):
        seen["lora"] = kwargs
        return 0

    monkeypatch.setattr(module, "load_causal_lm", load)
    monkeypatch.setattr(module, "inject_lora", inject)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--model", "Qwen/Qwen3-Reranker-0.6B",
        "--lora-targets", "q_proj,v_proj", "--lora-layers", "4",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
    ])
    assert module.main() == 0
    assert seen["model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert seen["freeze"] is True
    assert seen["lora"]["targets"] == ("q_proj", "v_proj")
    assert seen["lora"]["last_n_layers"] == 4
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    assert payload["model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert payload["lora"]["targets"] == ["q_proj", "v_proj"]
    assert payload["lora"]["layers"] == 4


def test_default_model_and_targets_preserve_legacy_panel2_runs(tmp_path,
                                                               monkeypatch):
    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:d{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(4) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    fake = _fake_training_modules(module, monkeypatch)
    seen = {}

    def load(model_name, *args, **kwargs):
        seen["model"] = model_name
        return fake, fake.tokenizer

    def inject(model, **kwargs):
        seen["lora"] = kwargs
        return 0

    monkeypatch.setattr(module, "load_causal_lm", load)
    monkeypatch.setattr(module, "inject_lora", inject)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
        "--lr", "0", "--epochs", "1", "--batch-rows", "2",
        "--plan-unpermuted-noul", "--frozen-loss-sample", "2",
    ])
    assert module.main() == 0
    assert seen["model"] == "Qwen/Qwen3-Reranker-4B"
    assert seen["lora"]["targets"] == (
        "q_proj", "k_proj", "v_proj", "o_proj",
    )


def test_empty_model_or_lora_targets_are_refused(tmp_path, monkeypatch):
    module = importlib.import_module("model.scripts.train_panel2_lora")
    base = [
        "train_panel2_lora.py", "--plan", str(tmp_path / "plan.jsonl"),
        "--output", str(tmp_path / "out"), "--world", "1", "--device", "cpu",
    ]
    monkeypatch.setattr(sys, "argv", base + ["--lora-targets", " , "])
    with pytest.raises(SystemExit, match="--lora-targets"):
        module.main()
    monkeypatch.setattr(sys, "argv", base + ["--model", "  "])
    with pytest.raises(SystemExit, match="--model"):
        module.main()


def test_fsdp2_flag_refuses_unsupported_combinations(tmp_path, monkeypatch):
    """The prototype is gated to multi-rank full-FT fp32-master only."""
    module = importlib.import_module("model.scripts.train_panel2_lora")
    base = [
        "train_panel2_lora.py", "--plan", str(tmp_path / "missing.jsonl"),
        "--output", str(tmp_path / "out"), "--device", "cpu",
    ]
    cases = [
        (["--fsdp2", "--world", "2"], "--fsdp2 currently supports full"),
        (["--fsdp2", "--full-ft", "--world", "1"], "--fsdp2 requires --world > 1"),
        (["--fsdp2", "--full-ft", "--world", "2",
          "--optimizer-precision", "bf16-legacy"],
         "--fsdp2 keeps fp32 sharded master parameters"),
    ]
    for extra, match in cases:
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit, match=match):
            module.main()


def test_fsdp2_main_skips_manual_reduce_and_records_sharded_state(
    tmp_path, monkeypatch
):
    """Fake 2-rank full-FT main exercises FSDP2 wiring without a process group."""
    import torch

    module = importlib.import_module("model.scripts.train_panel2_lora")
    records = [
        _record(f"corpus:fs{index}", option, 1 if option == 0 else 0, "choice",
                CHOICE_PREFIX, f"Option {option}.", 2)
        for index in range(8) for option in (0, 1)
    ]
    plan = _write(tmp_path, records)
    real_save = torch.save
    fake = _fake_training_modules(module, monkeypatch)
    fake.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
    monkeypatch.setattr(module.torch, "save", real_save)

    def fake_shard(model, *, device, world_size, **kwargs):
        params = [p for p in model.parameters() if p.requires_grad]
        return {
            "enabled": True,
            "strategy": "fsdp2",
            "world_size": world_size,
            "device_type": "cpu",
            "mesh_shape": [world_size],
            "sharded_blocks": 1,
            "root_sharded": True,
            "master_weight_dtype": "float32",
            "param_dtype": "bfloat16",
            "reduce_dtype": "float32",
            "output_dtype": "bfloat16",
            "frozen_parameters_ignored": False,
            "ignored_frozen_parameter_elements": 0,
            "dtensor_parameter_count": 0,
            "global_parameter_elements": sum(p.numel() for p in params),
            "local_parameter_elements_this_rank": sum(p.numel() for p in params),
        }

    def fake_full_state(model):
        return {key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()}

    monkeypatch.setattr(module.fsdp2_runtime, "shard_model", fake_shard)
    monkeypatch.setattr(module.fsdp2_runtime, "full_state_dict", fake_full_state)
    original_evaluate = module.evaluate

    def synced_evaluate(model, tokenizer, rows, code_ids, device, limit=None,
                        sync_rows=None, dummy_row=None):
        return original_evaluate(model, tokenizer, rows, code_ids, device,
                                 limit=limit)

    monkeypatch.setattr(module, "evaluate", synced_evaluate)

    def fail_reduce(*args, **kwargs):
        raise AssertionError("manual DP reduce must not run under FSDP2")

    monkeypatch.setattr(module, "reduce_gradients", fail_reduce)
    monkeypatch.setattr(sys, "argv", [
        "train_panel2_lora.py", "--plan", str(plan),
        "--output", str(tmp_path / "out"), "--world", "2", "--rank", "0",
        "--device", "cpu", "--lr", "0.01", "--epochs", "1",
        "--batch-rows", "2", "--full-ft", "--fsdp2", "--save-weights",
        "--eval-every", "1", "--plan-unpermuted-noul",
        "--frozen-loss-sample", "2",
    ])
    assert module.main() == 0
    payload = json.loads((tmp_path / "out" / "shard_0.json").read_text())
    assert payload["fsdp2_enabled"] is True
    assert payload["fsdp2"]["strategy"] == "fsdp2"
    assert payload["frozen_reference"]["equal_rank_forwards"] is True
    assert payload["optimizer_precision"]["fsdp2"] is True
    assert payload["optimizer_precision"]["mode"] == "fp32-master"
    assert payload["optimizer_precision"]["sharding"] == "fsdp2"
    assert payload["optimizer_precision"]["optimizer_state_dtype"] == "float32"
    assert payload["weights_format"] == "fsdp2_full_state_dict"
    assert payload["weights_dtype"] == "float32"
    assert payload["weights_path"] is not None
    assert (tmp_path / "out" / "weights.pt").exists()
    checkpoint = json.loads(
        (tmp_path / "out" / "checkpoint_1_shard_0.json").read_text()
    )
    assert checkpoint["weights_format"] == "fsdp2_full_state_dict"
    assert checkpoint["jevbench"]["skipped"].startswith("fsdp2 prototype")
    assert fake.weight.dtype == torch.float32
