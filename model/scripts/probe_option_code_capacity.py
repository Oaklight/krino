"""How many distinct one-token option codes does a tokenizer give? (tokenizer only, no model, CPU.)

Panel-2 reads one code token per option, so its option capacity is the number of codes that encode
to exactly one token. The Decision V1 marker readout needs no codes (an option is its marker position).

    python -m model.scripts.probe_option_code_capacity --tokenizer Qwen/Qwen3-Reranker-4B
"""

from __future__ import annotations

import argparse
import json
import string

from model.evaluation.panel2 import CODES


def _one_token(tok, text: str) -> bool:
    return len(tok.encode(text, add_special_tokens=False)) == 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", required=True)
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ascii_chars = [c for c in string.printable if c.strip()]
    two_upper = ["".join(p) for p in ((a, b) for a in string.ascii_uppercase for b in string.ascii_uppercase)]
    out = {
        "tokenizer": args.tokenizer,
        "panel2_codes": len(CODES),
        "panel2_codes_one_token_space_form": sum(_one_token(tok, f" {c}") for c in CODES),
        "ascii_printable_nonspace": len(ascii_chars),
        "ascii_one_token_space_form": sum(_one_token(tok, f" {c}") for c in ascii_chars),
        "ascii_one_token_bare_form": sum(_one_token(tok, c) for c in ascii_chars),
        "two_letter_upper_one_token_space_form": sum(_one_token(tok, f" {c}") for c in two_upper),
        "two_letter_upper_total": len(two_upper),
        "numbers_0_to_511_one_token_space_form": sum(_one_token(tok, f" {i}") for i in range(512)),
        "numbers_0_to_511_token_length_hist": {},
    }
    hist: dict[int, int] = {}
    for i in range(512):
        n = len(tok.encode(f" {i}", add_special_tokens=False))
        hist[n] = hist.get(n, 0) + 1
    out["numbers_0_to_511_token_length_hist"] = {str(k): v for k, v in sorted(hist.items())}
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
