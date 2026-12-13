"""Inspect the machine and write an environment report (JSON + Markdown).

Usage (from the repository root):
    python scripts/inspect_environment.py
    python scripts/inspect_environment.py --markdown docs/environment_report.md
"""

from __future__ import annotations

import argparse
import json
import sys

from _common import REPO_ROOT, repo_path

from mv3d.evaluation.system_info import collect_system_info, format_markdown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="outputs/environment", help="directory for environment.json/.md")
    ap.add_argument("--markdown", default=None, help="optional extra copy of the Markdown report")
    args = ap.parse_args(argv)

    info = collect_system_info(REPO_ROOT)
    out = repo_path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    md = format_markdown(info)
    (out / "environment.md").write_text(md, encoding="utf-8")
    if args.markdown:
        repo_path(args.markdown).write_text(md, encoding="utf-8")
    print(md)
    print(f"Wrote {out / 'environment.json'} and {out / 'environment.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
