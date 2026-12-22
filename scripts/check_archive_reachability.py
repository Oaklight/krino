"""Read-only archive/main reachability snapshot for Krino refs.

No cleanup, deletion, push or merge is performed.  The script records which
branch/remote tips are ancestors of the configured main and archive refs, plus
the archive_refs declared in experiments/manifest.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

SCHEMA = "krino.archive_reachability/1"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=str(repo), text=True, stderr=subprocess.DEVNULL
    ).strip()


def _is_ancestor(repo: Path, ancestor: str, descendant: str) -> bool:
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            cwd=str(repo),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def _exists_commit(repo: Path, sha: str) -> bool:
    return (
        subprocess.run(
            ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
            cwd=str(repo),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def build_report(
    repo: str | Path,
    *,
    main_ref: str = "main",
    archive_ref: str = "archive/experiments-2026-12-20",
    exclude_refs: tuple[str, ...] = (),
) -> dict:
    repo_p = Path(repo)
    main_sha = _git(repo_p, "rev-parse", main_ref)
    archive_sha = _git(repo_p, "rev-parse", archive_ref)
    out_refs = _git(
        repo_p,
        "for-each-ref",
        "--format=%(refname) %(objectname)",
        "refs/heads",
        "refs/remotes/origin",
    ).splitlines()
    excluded = set(exclude_refs)
    refs = []
    for line in sorted(out_refs):
        if not line.strip():
            continue
        name, sha = line.split()
        if name in excluded:
            continue
        reachable_main = _is_ancestor(repo_p, sha, main_sha)
        reachable_archive = _is_ancestor(repo_p, sha, archive_sha)
        if reachable_main and reachable_archive:
            state = "main_and_archive"
        elif reachable_main:
            state = "main_only"
        elif reachable_archive:
            state = "archive_only"
        else:
            state = "unreachable_from_main_or_archive"
        refs.append(
            {
                "ref": name,
                "sha": sha,
                "reachable_from_main": reachable_main,
                "reachable_from_archive": reachable_archive,
                "state": state,
            }
        )
    manifest_refs = []
    manifest_path = repo_p / "experiments" / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for family in manifest.get("families", []):
            for ref in family.get("archive_refs", []):
                branch, _, sha_hint = ref.partition("@")
                exists = bool(sha_hint) and _exists_commit(repo_p, sha_hint)
                full = (
                    _git(repo_p, "rev-parse", f"{sha_hint}^{{commit}}")
                    if exists
                    else None
                )
                manifest_refs.append(
                    {
                        "family": family.get("id"),
                        "archive_ref": ref,
                        "branch": branch,
                        "sha": full,
                        "exists": exists,
                        "reachable_from_archive": bool(
                            exists and _is_ancestor(repo_p, full, archive_sha)
                        ),
                    }
                )
    return {
        "schema": SCHEMA,
        "main_ref": main_ref,
        "main_sha": main_sha,
        "archive_ref": archive_ref,
        "archive_sha": archive_sha,
        "origin_main_sha": _git(repo_p, "rev-parse", "origin/main")
        if _exists_commit(repo_p, "origin/main")
        else None,
        "excluded_refs": sorted(excluded),
        "refs": refs,
        "active_unarchived_refs": [
            r["ref"]
            for r in refs
            if not r["reachable_from_main"] and not r["reachable_from_archive"]
        ],
        "manifest_archive_refs": manifest_refs,
        "note": (
            "Read-only reachability snapshot; no cleanup, deletion, push or merge was performed. "
            "Unreachable refs are active/local worktrees or review branches retained as-is."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument("--main-ref", default="main")
    p.add_argument("--archive-ref", default="archive/experiments-2026-12-20")
    p.add_argument("--exclude-ref", action="append", default=[])
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    report = build_report(
        a.repo,
        main_ref=a.main_ref,
        archive_ref=a.archive_ref,
        exclude_refs=tuple(a.exclude_ref),
    )
    text = json.dumps(report, indent=1, sort_keys=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
