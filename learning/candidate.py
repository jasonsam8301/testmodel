"""Build immutable, attributed SFT candidates from an approved local corpus."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import textwrap
import unicodedata


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def comparable(text):
    """Ignore differences in spacing and Unicode presentation when checking overlap."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def make_example(row):
    lines = row["text"].splitlines()
    source = {key: row[key] for key in ("source", "path", "sha256", "locator", "start_line",
                                        "end_line", "rights")}
    if not lines or not any(line.strip() for line in lines):
        return None
    if not re.fullmatch(r"[a-f0-9]{64}", source["sha256"] or ""):
        raise ValueError("A source has an invalid SHA-256")
    start, end = source["start_line"], source["end_line"]
    if type(start) is not int or type(end) is not int or start < 1 or end < start:
        raise ValueError("A source has an invalid line range")
    if start + len(lines) - 1 > end:
        raise ValueError("Segment text exceeds its stated source range")
    if not all(isinstance(source[k], str) and source[k].strip()
               for k in ("source", "path", "locator")):
        raise ValueError("Source identity, path and locator are required")
    definitions = []
    if source["path"].lower().endswith(".py"):
        try:
            suite = ast.parse(textwrap.dedent(row["text"])).body
        except (SyntaxError, ValueError):
            suite = []
        definitions = [(start + n.lineno - 1, n.name) for n in suite
                       if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if definitions:
        task = "列出下列片段最外層直接定義的函式及類別，依出現順序逐行寫出「行號 名稱」。"
        answer = "\n".join(f"{number} {name}" for number, name in definitions)
        kind = "python_definitions"
        target = " ".join(name for _, name in definitions)
    else:
        body = [(i, line) for i, line in enumerate(lines) if line.strip()]
        # Prefer a line of running text over a Markdown heading or fence.
        index, line = next(((i, s) for i, s in body
                            if not s.lstrip().startswith(("#", "```", "~~~"))), body[0])
        task = f"請逐字摘錄以下資料的第 {start + index} 行，不含行號。"
        answer = line
        kind = "cited_line"
        target = line
    numbered = "\n".join(f"{start + i}\t{s}" for i, s in enumerate(lines))
    user = f'{task}\n來源：{source["source"]} / {source["path"]}（{source["locator"]}）\n\n{numbered}'
    record = {"kind": kind, "provenance": source, "messages": [
        {"role": "user", "content": user}, {"role": "assistant", "content": answer}]}
    record["id"] = digest(json_bytes(record))
    return record, comparable(row["text"]), comparable(target)


def read_sources(database, selected, evaluation_rights):
    if not database.is_file():
        raise ValueError("Index database does not exist")
    seen = set()
    rows = []
    rejected = 0
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN")
        for project in sorted(selected):
            query = """
                SELECT source, path, sha256, locator, start_line, end_line, text,
                       rights, train_allowed FROM corpus_segments WHERE source = ?
                ORDER BY path, locator, start_line, end_line, sha256, text, rights
            """
            for row in connection.execute(query, (project,)):
                seen.add(project)
                may_evaluate = project in evaluation_rights and evaluation_rights[project] == row["rights"]
                if not (row["rights"] or "").strip() or (row["train_allowed"] != 1 and not may_evaluate):
                    rejected += 1
                    continue
                if not isinstance(row["text"], str):
                    raise ValueError("Unexpected non-text corpus segment")
                item = make_example(row)
                if item is not None:
                    rows.append(item)
    missing = selected - seen
    if missing:
        raise ValueError("Unknown or empty source groups: " + ", ".join(sorted(missing)))
    return rows, rejected


def publish(destination, files):
    destination.mkdir(parents=True, exist_ok=True)
    version = digest(files["manifest.json"])
    path = destination / version
    with tempfile.TemporaryDirectory(prefix=".candidate-", dir=destination) as tmp:
        staging = Path(tmp) / "snapshot"
        staging.mkdir()
        for name, data in files.items():
            (staging / name).write_bytes(data)
        if not path.exists():
            try:
                staging.rename(path)
            except OSError:
                # Another producer may have completed the same content-addressed version.
                if not path.exists():
                    raise
        if path.is_symlink() or not path.is_dir() or set(x.name for x in path.iterdir()) != set(files):
            raise ValueError(f"Incomplete or modified snapshot at {path}")
        if any((path / n).is_symlink() or not (path / n).is_file()
               or (path / n).read_bytes() != data for n, data in files.items()):
            raise ValueError(f"Snapshot integrity check failed at {path}")
    return path


def build(database, destination, train_sources, eval_sources, evaluation_rights=None):
    if train_sources & eval_sources:
        raise ValueError("The same source group cannot be used for training and evaluation")
    evaluation_rights = evaluation_rights or {}
    if evaluation_rights.keys() - eval_sources:
        raise ValueError("Explicit evaluation permission is only valid for holdout sources")
    rows, denied = read_sources(database, train_sources | eval_sources, evaluation_rights)
    eval_rows = [item for item in rows if item[0]["provenance"]["source"] in eval_sources]
    train_rows = [item for item in rows if item[0]["provenance"]["source"] in train_sources]
    if eval_sources and not eval_rows:
        raise ValueError("No approved evaluation records")
    held_hashes = {record["provenance"]["sha256"] for record, _, _ in eval_rows}
    held_texts = {text for _, text, _ in eval_rows}
    held_targets = {target for _, _, target in eval_rows}
    buckets = {}
    dropped = {"rights": denied, "holdout_overlap": 0, "duplicate_segment": 0}
    for name, items in (("train", train_rows), ("holdout", eval_rows)):
        bucket = []
        seen = set()
        for record, text, target in items:
            if name == "train" and (record["provenance"]["sha256"] in held_hashes
                                    or text in held_texts or target in held_targets):
                dropped["holdout_overlap"] += 1
                continue
            if text in seen:
                dropped["duplicate_segment"] += 1
                continue
            seen.add(text)
            bucket.append(record)
        buckets[name] = bucket
    if not buckets["train"]:
        raise ValueError("No approved training examples remain after holdout isolation")
    files = {f"{name}.jsonl": b"".join(json_bytes(row) for row in records)
             for name, records in buckets.items()}
    manifest = {
        "schema": 1, "builder_sha256": digest(Path(__file__).read_bytes()),
        "train_sources": sorted(train_sources), "holdout_sources": sorted(eval_sources),
        "excluded": dropped, "counts": {name: len(rows) for name, rows in buckets.items()},
        "sha256": {name: digest(blob) for name, blob in files.items()}
    }
    files["manifest.json"] = json_bytes(manifest)
    return publish(destination, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--train-source", required=True, action="append")
    parser.add_argument("--eval-source", action="append", default=[])
    args = parser.parse_args()
    try:
        result = build(args.database, args.destination, set(args.train_source), set(args.eval_source))
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(2, f"{error}\n")
    print(result)


if __name__ == "__main__":
    main()
