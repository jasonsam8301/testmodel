"""Refresh the local search index and versioned candidates from a source plan.

Run: python3 learning/update.py /absolute/path/plan.json --state /absolute/path/state
Schedule the same command with cron, e.g. add the following to the user's crontab:

    15 2 * * * /usr/bin/python3 /workspace/testmodel/learning/update.py /data/plan.json --state /data/model-state >> /data/model-update.log 2>&1

Separate jobs sharing one state directory are serialized through SQLite. Use a
dedicated directory outside the source trees. No job is installed automatically.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import zipfile

import candidate
import ingest


def sources_from_plan(plan, state):
    config = json.loads(plan.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("sources"), list):
        raise ValueError("Plan must contain a sources list")
    projects = {}
    roots = set()
    for entry in config["sources"]:
        if not isinstance(entry, dict):
            raise ValueError("Each source must be an object")
        name, directory = entry.get("name"), entry.get("root")
        if not all(isinstance(v, str) and v.strip() for v in (name, directory)):
            raise ValueError("Each source requires a name and a root")
        root = ingest.safe_path(plan.parent / directory)
        mode = entry.get("use", "search")
        permission = entry.get("allow_training", False)
        evaluation = entry.get("allow_evaluation", False)
        rights = entry.get("rights", "")
        if mode not in ("train", "holdout", "search") or type(permission) is not bool or type(evaluation) is not bool:
            raise ValueError(f"Invalid use or permission setting for {name}")
        approved = permission if mode == "train" else evaluation
        if not isinstance(rights, str) or (mode != "search" and
                (not approved or not rights.strip() or rights.strip() == ingest.DEFAULT_RIGHTS)):
            raise ValueError(f"Dataset use requires matching explicit permission and rights for {name}")
        if not root.is_dir() or state.is_relative_to(root) or root.is_relative_to(state):
            raise ValueError(f"Expected a source directory separate from state for {name}")
        if name in projects or any(root.is_relative_to(r) or r.is_relative_to(root) for r in roots):
            raise ValueError(f"Duplicate name or overlapping source root for {name}")
        roots.add(root)
        projects[name] = (root, mode, rights)
    if not projects:
        raise ValueError("No sources configured")
    return projects


def refresh(plan, state):
    state = ingest.safe_path(state)
    projects = sources_from_plan(plan, state)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    index = state / "index.sqlite"
    with closing(sqlite3.connect(state / ".update-lock.sqlite", timeout=30)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        with tempfile.TemporaryDirectory(prefix=".refresh-", dir=state) as tmp:
            staging = Path(tmp) / "index.sqlite"
            if index.exists():
                with closing(ingest.connect(index, write=False)) as old:
                    if old.execute("PRAGMA application_id").fetchone()[0] != ingest.APP_ID:
                        raise ValueError("State contains an unrelated index")
                    with closing(ingest.connect(staging, write=True)) as copy:
                        old.backup(copy)
            stats = []
            # A complete plan is authoritative for this dedicated derived index.
            # Release a retired project's root before assigning it to another name.
            with closing(ingest.connect(staging, write=True)) as db, db:
                ingest.schema(db)
                for (previous,) in db.execute("SELECT name FROM sources").fetchall():
                    if previous not in projects:
                        db.execute("DELETE FROM documents WHERE source=?", (previous,))
                        db.execute("DELETE FROM sources WHERE name=?", (previous,))
            for name, (root, mode, rights) in sorted(projects.items()):
                stats.append(ingest.sync(argparse.Namespace(root=root, source=name, index=staging,
                                                            allow_training=mode == "train", rights=rights)))
            os.replace(staging, index)
        train = {name for name, (_, mode, _) in projects.items() if mode == "train"}
        holdout = {name for name, (_, mode, _) in projects.items() if mode == "holdout"}
        eval_grants = {name: projects[name][2] for name in holdout}
        version = candidate.build(index, state / "versions", train, holdout, eval_grants) if train else None
    return {"index": str(index), "sources": stats, "candidate": str(version) if version else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = refresh(args.plan.absolute(), args.state)
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
