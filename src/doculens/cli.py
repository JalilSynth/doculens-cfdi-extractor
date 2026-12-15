"""Command line entry point: doculens extract invoice.pdf"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="doculens")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="extract fields from a PDF and print JSON")
    ex.add_argument("pdf")
    ex.add_argument("--method", default="hybrid", choices=["hybrid", "ner", "regex"])
    ex.add_argument("--no-preprocess", action="store_true")
    sv = sub.add_parser("serve", help="run the API and demo page")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)

    if args.cmd == "extract":
        from doculens.pipeline import extract_pdf

        result = extract_pdf(args.pdf, method=args.method, use_preprocessing=not args.no_preprocess)
        sys.stdout.write(result.model_dump_json(indent=2) + "\n")
        return 0
    import uvicorn

    uvicorn.run("doculens.api:app", host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
