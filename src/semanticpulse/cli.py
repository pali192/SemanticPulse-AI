import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx

from .config import Settings, Unavailable
from .elastic import ElasticIndex
from .embedding import MiniLM
from .evaluate import evaluate
from .ingest import BEIR_ARCHIVE, ingest, plan
from .passages import PassageIndex, ingest_passages
from .search import SearchService


def download_scifact(destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError("Dataset destination already exists. Choose a new path.")
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive = Path(tmp) / "download.zip"
        checksum = hashlib.md5(usedforsecurity=False)
        size = 0
        with httpx.stream(
            "GET", BEIR_ARCHIVE["url"], timeout=30, follow_redirects=True
        ) as response:
            response.raise_for_status()
            with archive.open("wb") as stream:
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > 20_000_000:
                        raise ValueError("SciFact archive exceeds the download limit.")
                    checksum.update(chunk)
                    stream.write(chunk)
        if checksum.hexdigest() != BEIR_ARCHIVE["md5"]:
            raise ValueError("SciFact archive checksum differs from the BEIR release.")
        stage = Path(tmp) / "scifact"
        with ZipFile(archive) as zipped:
            members = [zipped.getinfo(f"scifact/{name}") for name in BEIR_ARCHIVE["files"]]
            if sum(member.file_size for member in members) > 64 * 1024**2:
                raise ValueError("SciFact archive exceeds the extraction limit.")
            for name, member in zip(BEIR_ARCHIVE["files"], members, strict=True):
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
        stage.rename(destination)


def dispatch(args: argparse.Namespace) -> int:
    if args.command == "prepare-scifact":
        download_scifact(args.destination)
        print(f"Prepared SciFact at {args.destination}")
        return 0
    settings = Settings()
    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "semanticpulse.main:app",
            host=settings.app_host,
            port=settings.app_port,
            log_level=settings.log_level.lower(),
            access_log=False,
        )
        return 0
    model = MiniLM(settings)
    if args.command == "setup-model":
        model.load(download=True)
        print(f"Prepared {settings.model_id}")
        return 0
    index = ElasticIndex(settings)
    try:
        if args.command == "init-index":
            index.initialize()
            print(f"Validated index {index.name}")
        elif args.command == "init-passages":
            index.validate()
            model.validate_passage_size()
            passages = PassageIndex(index)
            passages.initialize()
            print(f"Validated passage index {passages.name}")
        elif args.command == "ingest-passages":
            docs, _ = plan(args.corpus, args.dataset, args.beir_source, settings.model_id)
            result = ingest_passages(PassageIndex(index), model, docs)
            print(json.dumps(result, indent=2))
            return int(result["failed"] > 0)
        elif args.command == "ingest":
            result = ingest(index, model, args.corpus, args.dataset, args.beir_source)
            print(json.dumps(result, indent=2))
            return int(result["failed"] > 0)
        elif args.command == "evaluate":
            service = SearchService(settings, index, model)
            print(
                json.dumps(
                    evaluate(
                        service,
                        args.root,
                        args.dataset,
                        args.split,
                        args.limit,
                        comparison=args.compare_passages,
                        output=args.output,
                        per_query=args.per_query,
                        ingestion=args.passage_ingestion,
                    ),
                    indent=2,
                )
            )
    finally:
        index.client.close()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="semanticpulse")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init-index", "init-passages", "setup-model", "serve"):
        sub.add_parser(name)
    prepare = sub.add_parser("prepare-scifact")
    prepare.add_argument("--destination", type=Path, default=Path("datasets/generated/scifact"))
    for command in ("ingest", "ingest-passages"):
        ingestion = sub.add_parser(command)
        ingestion.add_argument("corpus", type=Path)
        ingestion.add_argument("--dataset", required=True)
        ingestion.add_argument(
            "--beir-source", help="Name of the source for BEIR-format documents."
        )
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("root", type=Path)
    evaluation.add_argument("--dataset", required=True)
    evaluation.add_argument("--split", choices=("train", "test"), default="test")
    evaluation.add_argument("--limit", type=int)
    evaluation.add_argument("--output", type=Path, help="New summary file, without overwriting.")
    evaluation.add_argument("--per-query", type=Path, help="New per-query JSON file.")
    evaluation.add_argument("--passage-ingestion", type=Path, help="JSON from ingest-passages.")
    evaluation.add_argument(
        "--compare-passages", action="store_true", help="Run all five strategies."
    )
    args = parser.parse_args()
    if args.command == "evaluate" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    try:
        sys.exit(dispatch(args))
    except (Unavailable, ValueError, OSError, httpx.HTTPError, KeyError) as exc:
        # Pydantic error representations may contain secret inputs.
        if hasattr(exc, "errors"):
            print("Configuration or dataset validation failed.", file=sys.stderr)
        else:
            print(str(exc), file=sys.stderr)
        sys.exit(1)
