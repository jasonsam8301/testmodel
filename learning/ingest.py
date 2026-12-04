"""Maintain a local, source-attributed SQLite FTS5 index for Testmodel 1.0."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import subprocess
import sys
import unicodedata
import zipfile


TEXT_EXT = set("""
.txt .md .markdown .rst .py .pyi .js .jsx .mjs .cjs .ts .tsx .go .rs .java
.kt .c .h .cc .cpp .hpp .cs .swift .scala .sh .sql .rb .php .lua .css .html
""".split())
BOOK_EXT = {".epub", ".docx"}
SKIP_DIRS = {"node_modules", "__pycache__", "venv", "target", "dist", "build",
             "secrets", "credentials", "private_keys"}
SENSITIVE_NAME = re.compile(
    r"(?:^|[._-])(?:credentials?|secrets?|passwords?|tokens?|api[._-]?keys?|"
    r"private[._-]?keys?|id_rsa|id_ed25519)(?:$|[._-])", re.I)
SECRET_VALUE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:gh[pousr]_|github_pat_|"
    r"sk-(?:proj-)?|tml-|hf_|AKIA)[A-Za-z0-9_-]{16,}|"
    r"(?i:\b(?:api[_-]?key|password|secret[_-]?key|access[_-]?token)"
    r"\s*[:=]\s*[\"'][^\"'\s]{6,}[\"'])")
MAX_BYTES = 16 * 1024 * 1024
CHUNK_CHARS = 2400
SCHEMA_VERSION = 1
APP_ID = 0x544D3130
DEFAULT_RIGHTS = "僅供本機檢索"


def folded(text):
    return unicodedata.normalize("NFKC", text).casefold()


def safe_path(path):
    path = Path(os.path.abspath(path))
    if path != path.resolve():
        raise ValueError(f"路徑含符號連結：{path}")
    return path


def connect(path, write):
    path = safe_path(path)
    if write and not path.exists():
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
    mode = "rw" if write else "ro"
    db = sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    return db


def schema(db):
    if db.execute("PRAGMA application_id").fetchone()[0] == APP_ID:
        if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise ValueError("索引版本不相容")
        return
    if db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
        raise ValueError("指定的 SQLite 檔案已有其他用途")
    statements = [
        "CREATE TABLE sources(name TEXT PRIMARY KEY, root TEXT UNIQUE NOT NULL, "
        "rights TEXT NOT NULL, train_allowed INTEGER NOT NULL)",
        "CREATE TABLE documents(source TEXT NOT NULL REFERENCES sources(name), path TEXT NOT NULL, "
        "sha256 TEXT NOT NULL, kind TEXT NOT NULL, PRIMARY KEY(source,path))",
        "CREATE INDEX document_content ON documents(sha256,kind)",
        "CREATE TABLE chunks(id INTEGER PRIMARY KEY, sha256 TEXT NOT NULL, kind TEXT NOT NULL, "
        "locator TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, "
        "text TEXT NOT NULL, folded TEXT NOT NULL)",
        "CREATE INDEX chunk_content ON chunks(sha256,kind)",
        "CREATE VIRTUAL TABLE search_index USING fts5(folded, content='chunks', "
        "content_rowid='id', tokenize='trigram')",
        "CREATE TRIGGER chunks_insert AFTER INSERT ON chunks BEGIN "
        "INSERT INTO search_index(rowid,folded) VALUES(new.id,new.folded); END",
        "CREATE TRIGGER chunks_delete AFTER DELETE ON chunks BEGIN "
        "INSERT INTO search_index(search_index,rowid,folded) "
        "VALUES('delete',old.id,old.folded); END",
        "CREATE VIEW corpus_segments AS SELECT d.source,d.path,d.sha256,c.locator,c.start_line,"
        "c.end_line,c.text,s.rights,s.train_allowed FROM documents d JOIN sources s ON s.name=d.source "
        "JOIN chunks c ON c.sha256=d.sha256 AND c.kind=d.kind",
        f"PRAGMA application_id={APP_ID}", f"PRAGMA user_version={SCHEMA_VERSION}",
    ]
    for sql in statements:
        db.execute(sql)


def book_text(raw, ext):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if len(entries) > 10000 or sum(e.file_size for e in entries) > 4 * MAX_BYTES:
            raise ValueError("書籍解壓後超過限制")
    proc = subprocess.run(["pandoc", "--sandbox", "-f", ext[1:], "-t", "plain", "--wrap=none"],
                          input=raw, capture_output=True, timeout=60, check=True)
    return proc.stdout.decode("utf-8")


def passages(text):
    lines = []
    count = 0
    first = 1
    for n, line in enumerate(text.splitlines(), 1):
        if lines and (count + len(line) > CHUNK_CHARS or len(lines) == 50):
            yield first, n - 1, "\n".join(lines)
            lines, count = [], 0
        if not lines:
            first = n
        # Preserve physical line references even for a long paragraph in a book.
        while len(line) > CHUNK_CHARS:
            yield n, n, line[:CHUNK_CHARS]
            line = line[CHUNK_CHARS:]
        lines.append(line)
        count += 1 + len(line)
    if lines:
        yield first, first + len(lines) - 1, "\n".join(lines)


def raise_walk_error(err):
    raise err


def walk_source(root):
    for directory, dirs, files, parent_fd in os.fwalk(root, follow_symlinks=False,
                                                       onerror=raise_walk_error):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")
                         and d.lower() not in SKIP_DIRS and not SENSITIVE_NAME.search(d))
        for name in sorted(files):
            ext = Path(name).suffix.lower()
            if (name.startswith(".") or SENSITIVE_NAME.search(name)
                    or ext not in TEXT_EXT | BOOK_EXT):
                continue
            info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_BYTES:
                continue
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
            with os.fdopen(fd, "rb") as handle:
                opened = os.fstat(fd)
                if not stat.S_ISREG(opened.st_mode) or opened.st_ino != info.st_ino:
                    raise ValueError("來源掃描時發生變動，請重試")
                data = handle.read(MAX_BYTES + 1)
                after = os.fstat(fd)
                if (len(data) > MAX_BYTES or opened.st_mtime_ns != after.st_mtime_ns
                        or opened.st_size != after.st_size):
                    raise ValueError("來源掃描時發生變動，請重試")
            yield str((Path(directory) / name).relative_to(root)), ext, data


def sync(args):
    root = safe_path(args.root)
    index = safe_path(args.index)
    if not root.is_dir() or index.is_relative_to(root):
        raise ValueError("需要存在的來源目錄，且索引必須位於來源外")
    if args.allow_training and (not args.rights or not args.rights.strip()
                                or args.rights == DEFAULT_RIGHTS):
        raise ValueError("允許訓練時須明示 --rights 的授權依據")
    name = args.source or root.name
    db = connect(index, write=True)
    stats = dict(indexed=0, skipped_content=0, new_chunks=0, removed=0)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            schema(db)
            old = db.execute("SELECT root FROM sources WHERE name=?", (name,)).fetchone()
            if old and old["root"] != str(root):
                raise ValueError("來源名稱已對應其他路徑，請選用唯一的 --source")
            db.execute("INSERT INTO sources VALUES(?,?,?,?) ON CONFLICT(name) DO UPDATE SET "
                       "rights=excluded.rights, train_allowed=excluded.train_allowed",
                       (name, str(root), args.rights or DEFAULT_RIGHTS, int(args.allow_training)))
            db.execute("CREATE TEMP TABLE seen(path TEXT PRIMARY KEY)")
            for path, ext, raw in walk_source(root):
                sha = hashlib.sha256(raw).hexdigest()
                kind = ext[1:] if ext in BOOK_EXT else "text"
                existing = db.execute("SELECT 1 FROM chunks WHERE sha256=? AND kind=? LIMIT 1",
                                      (sha, kind)).fetchone()
                if not existing:
                    try:
                        text = book_text(raw, ext) if ext in BOOK_EXT else raw.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        stats["skipped_content"] += 1
                        continue
                    if "\x00" in text or SECRET_VALUE.search(text) or not text.strip():
                        stats["skipped_content"] += 1
                        continue
                    locator = "pandoc:plain" if ext in BOOK_EXT else "text"
                    for first, last, body in passages(text):
                        if body.strip():
                            db.execute("INSERT INTO chunks(sha256,kind,locator,start_line,end_line,text,folded) "
                                       "VALUES(?,?,?,?,?,?,?)", (sha, kind, locator, first, last, body, folded(body)))
                            stats["new_chunks"] += 1
                db.execute("INSERT OR REPLACE INTO documents VALUES(?,?,?,?)", (name,path,sha,kind))
                db.execute("INSERT INTO seen VALUES(?)", (path,))
                stats["indexed"] += 1
            stats["removed"] = db.execute("DELETE FROM documents WHERE source=? AND path NOT IN "
                                          "(SELECT path FROM seen)", (name,)).rowcount
            db.execute("DELETE FROM chunks WHERE NOT EXISTS (SELECT 1 FROM documents d "
                       "WHERE d.sha256=chunks.sha256 AND d.kind=chunks.kind)")
    finally:
        db.close()
    return {"source": name, **stats}


def search(args):
    terms = list(dict.fromkeys(folded(args.query).split()))
    if not terms or not 1 <= args.limit <= 100 or len(terms) > 32:
        raise ValueError("請提供 1–32 個關鍵字，結果上限介於 1–100")
    long_terms = [word for word in terms if len(word) >= 3]
    params = []
    sql = "SELECT c.* FROM chunks c"
    order = "c.id"
    filters = []
    if long_terms:
        sql += " JOIN search_index ON search_index.rowid=c.id"
        filters.append("search_index MATCH ?")
        params.append(" AND ".join('"' + word.replace('"', '""') + '"' for word in long_terms))
        order = "search_index.rank,c.id"
    for word in terms:
        if len(word) < 3:
            filters.append("instr(c.folded,?)>0")
            params.append(word)
    db = connect(args.index, write=False)
    try:
        db.execute("BEGIN")
        if db.execute("PRAGMA application_id").fetchone()[0] != APP_ID:
            raise ValueError("不是 Testmodel 1.0 索引")
        rows = db.execute(sql + " WHERE " + " AND ".join(filters) + " ORDER BY " + order
                          + " LIMIT ?", [*params, args.limit])
        results = []
        for row in rows:
            origins = db.execute(
                "SELECT d.source,d.path,s.rights,s.train_allowed FROM documents d JOIN sources s "
                "ON d.source=s.name WHERE d.sha256=? AND d.kind=? ORDER BY d.source,d.path",
                (row["sha256"], row["kind"]))
            hit = {k: row[k] for k in ("sha256", "locator", "start_line", "end_line", "text")}
            hit["origins"] = [dict(origin) for origin in origins]
            results.append(hit)
    finally:
        db.close()
    return {"query": args.query, "results": results}


def main():
    parser = argparse.ArgumentParser(description="Testmodel 1.0 本機授權語料索引")
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("sync", help="重整指定目錄，移除已刪除或排除的舊文件")
    update.add_argument("--root", required=True, type=Path, help="已獲授權的來源目錄")
    update.add_argument("--source", help="唯一的專案或來源名稱，預設為目錄名稱")
    update.add_argument("--index", required=True, type=Path, help="來源目錄外的 SQLite 檔案")
    update.add_argument("--rights", help="適用整個來源目錄的授權說明")
    update.add_argument("--allow-training", action="store_true", help="明示此來源允許訓練")
    query = sub.add_parser("search", help="查找符合所有關鍵字的段落與出處")
    query.add_argument("--index", required=True, type=Path)
    query.add_argument("--limit", type=int, default=10)
    query.add_argument("query")
    args = parser.parse_args()
    try:
        result = sync(args) if args.command == "sync" else search(args)
    except (OSError, sqlite3.Error, ValueError, zipfile.BadZipFile, subprocess.SubprocessError) as err:
        parser.exit(1, f"錯誤：{err}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
