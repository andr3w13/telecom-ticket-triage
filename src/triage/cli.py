"""Single entry point: python -m triage.cli <command>."""

from __future__ import annotations

import argparse
import sys

COMMANDS = [
    "data", "label", "split",
    "train-baseline", "train-intent", "train-attributes", "train-ner",
    "build-kb", "eval-retrieval", "eval-generation", "eval-all",
    "demo",
]


def cmd_demo(args: argparse.Namespace) -> None:
    from triage.pipeline import TriagePipeline

    result = TriagePipeline().run(args.text)
    print(result.model_dump_json(indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="triage")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name)
        if name == "demo":
            p.add_argument("--text", default="My internet has been very slow since Monday on my iPhone 13")
    args = parser.parse_args(argv)

    if args.command == "demo":
        cmd_demo(args)
    else:
        print(f"[{args.command}] not implemented yet", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
