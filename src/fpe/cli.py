from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fpe.api import PortfolioEngine
from fpe.core.errors import FpeError
from fpe.core.json_io import dumps_strict_json


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fpe", description="Auditable portfolio decision engine")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("validate", "optimize"):
        item = subparsers.add_parser(command)
        item.add_argument("--run-spec", required=True, type=Path)
    replay = subparsers.add_parser("replay")
    replay.add_argument("--run-id", required=True)
    replay.add_argument("--publish-root", required=True, type=Path)
    return parser


def _print(value: Any) -> None:
    print(dumps_strict_json(value, ensure_ascii=False, sort_keys=True, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    engine = PortfolioEngine()
    try:
        if args.command == "validate":
            _print(engine.validate(args.run_spec))
        elif args.command == "optimize":
            result = engine.optimize(args.run_spec)
            _print(
                {
                    "status": result.status,
                    "run_id": result.run_id,
                    "decision_sha256": result.decision_sha256,
                    "run_path": str(result.run_path),
                }
            )
        else:
            _print(engine.replay(args.run_id, args.publish_root))
    except FpeError as exc:
        print(dumps_strict_json({"status": "ERROR", "code": exc.code, "message": str(exc)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
