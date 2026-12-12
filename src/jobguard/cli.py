"""Command line interface: ``jobguard predict``, ``jobguard serve``, ``jobguard info``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def _load(args: argparse.Namespace):
    from .model import JobGuard
    return JobGuard.from_pretrained(args.model, device=args.device)


def cmd_predict(args: argparse.Namespace) -> int:
    guard = _load(args)
    if args.file:
        src = Path(args.file)
        with src.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows or args.column not in rows[0]:
            print(f"error: column '{args.column}' not found in {src}", file=sys.stderr)
            return 2
        preds = guard.predict_batch([r[args.column] or "" for r in rows], batch_size=args.batch_size)
        out = Path(args.out or src.with_name(src.stem + "_predictions.csv"))
        fields = list(rows[0]) + ["label", "confidence"] + [f"p_{lbl}" for lbl in guard.labels]
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r, p in zip(rows, preds):
                w.writerow({**r, "label": p.label, "confidence": p.confidence,
                            **{f"p_{k}": v for k, v in p.probabilities.items()}})
        counts = {lbl: sum(p.label == lbl for p in preds) for lbl in guard.labels}
        print(f"{len(preds)} postings classified -> {out}  {counts}")
        return 0

    text = " ".join(args.text) if args.text else sys.stdin.read()
    if not text.strip():
        print("error: no text given", file=sys.stderr)
        return 2
    p = guard.predict(text)
    if args.json:
        print(json.dumps(p.to_dict(), indent=2))
    else:
        print(f"{p.label}  (confidence {p.confidence:.3f})")
        for lbl, v in p.probabilities.items():
            print(f"  {lbl:<8} {v:.3f}  {'#' * int(v * 40)}")
        for cat, hits in p.red_flags.items():
            print(f"  red flag [{cat}]: {', '.join(hits)}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    uvicorn.run("jobguard.api:app", host=args.host, port=args.port)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    print(json.dumps(_load(args).info(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jobguard", description="Detect real, fake and invalid job postings.")
    parser.add_argument("--model", help="local folder or Hub repo id (default: JOBGUARD_MODEL or the Hub model)")
    parser.add_argument("--device", help="cpu, cuda or mps (default: auto)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="classify text, stdin or a CSV file")
    p.add_argument("text", nargs="*", help="posting text (reads stdin when omitted)")
    p.add_argument("--file", help="CSV file to classify")
    p.add_argument("--column", default="text", help="CSV column holding the text (default: text)")
    p.add_argument("--out", help="output CSV (default: <file>_predictions.csv)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--json", action="store_true", help="print JSON")
    p.set_defaults(func=cmd_predict)

    s = sub.add_parser("serve", help="start the REST API")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    i = sub.add_parser("info", help="show model information")
    i.set_defaults(func=cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
