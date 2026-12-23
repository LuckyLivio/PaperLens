"""Isolated, loopback-only PostgreSQL for replay. Never use a user or product DSN."""

from __future__ import annotations

import argparse
import os
import re
import secrets
import shutil
import socket
import subprocess

from psycopg import connect, sql
from psycopg.conninfo import make_conninfo

from .ledger import LOCAL, ROOT

BASE = LOCAL / "pg"
DATA = BASE / "data"
PW = BASE / "local.pass"
BIN = ROOT / ".local/pg18/bin"
PORT = 55446
USER = "paperlens26"
HOST = "127.0.0.1"


def invoke(name, *args, check=True):
    return subprocess.run(
        [str(BIN / (name + ".exe")), *map(str, args)],
        cwd=BASE,
        stdin=subprocess.DEVNULL,
        check=check,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env={k: v for k, v in os.environ.items() if not k.upper().startswith("PG")},
        # PostgreSQL on Windows may keep inherited pipe handles after pg_ctl exits.
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=150,
    ).returncode


def conninfo():
    return make_conninfo(
        host=HOST,
        port=PORT,
        dbname="postgres",
        user=USER,
        password=PW.read_text("ascii").strip(),
        connect_timeout=5,
    )


def connect_private():
    con = connect(conninfo(), autocommit=True)
    try:
        path, server, port, who = con.execute(
            "SELECT current_setting('data_directory'), current_setting('listen_addresses'), inet_server_port(), current_user"
        ).fetchone()
        if not DATA.samefile(path) or server != HOST or port != PORT or who != USER:
            raise ValueError("Unexpected local research database")
        return con
    except BaseException:
        con.close()
        raise


def start():
    BASE.mkdir(exist_ok=True)
    if (
        BASE.is_symlink()
        or BASE.resolve().parent != LOCAL.resolve()
        or DATA.is_symlink()
    ):
        raise ValueError("Refusing non-local database directory")
    if not (BIN.parent / "lib/vector.dll").is_file():
        raise FileNotFoundError(
            "Prepare the project's checked PostgreSQL and pgvector binaries first"
        )
    if not (DATA / "PG_VERSION").exists():
        if shutil.disk_usage(BASE).free < 5 * 1024**3:
            raise OSError("Insufficient space")
        if not PW.exists():
            with PW.open("x", encoding="ascii", newline="\n") as f:
                f.write(secrets.token_hex(32) + "\n")
        invoke(
            "initdb",
            "-D",
            DATA,
            "-U",
            USER,
            "--locale=C",
            "-E",
            "UTF8",
            "-A",
            "scram-sha-256",
            "--pwfile=" + str(PW),
        )
    if invoke("pg_ctl", "status", "-D", DATA, check=False) != 0:
        with socket.socket() as s:
            s.bind((HOST, PORT))
        invoke(
            "pg_ctl",
            "start",
            "-w",
            "-D",
            DATA,
            "-o",
            f"-h {HOST} -p {PORT}",
            "-l",
            BASE / "private.log",
        )
    with connect_private() as con:
        con.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
        print(
            con.execute(
                "SELECT current_setting('server_version'), extversion, inet_server_addr(), inet_server_port() FROM pg_extension WHERE extname='vector'"
            ).fetchone()
        )


def stop():
    with connect_private() as con:
        clients = con.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE backend_type='client backend' AND pid<>pg_backend_pid()"
        ).fetchone()[0]
        if clients:
            raise RuntimeError("Other jobs are still using the isolated instance")
    invoke("pg_ctl", "stop", "-D", DATA, "-m", "fast", "-w")


def isolate(name):
    """Limiting the search path during setup prevents picking up a shared checkpoint table."""
    if not re.fullmatch("[a-z][a-z0-9_]{0,47}", name):
        raise ValueError("Invalid schema")
    from langgraph.checkpoint.postgres import PostgresSaver

    from research.store import SCHEMA

    namespace = "lab26_" + name
    with connect_private() as con:
        con.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(namespace))
        )
    private = make_conninfo(conninfo(), options=f"-csearch_path={namespace}")
    with PostgresSaver.from_conn_string(private) as saver:
        saver.setup()
    url = make_conninfo(conninfo(), options=f"-csearch_path={namespace},public")
    with connect(url) as con:
        if con.execute("SELECT current_schema()").fetchone()[0] != namespace:
            raise RuntimeError("Unexpected namespace")
        con.execute(SCHEMA)
        for obj in (
            "research_project",
            "research_revision",
            "research_chunk",
            "checkpoints",
            "checkpoint_blobs",
        ):
            if not con.execute(
                "SELECT to_regclass(%s)=to_regclass(%s)", (obj, namespace + "." + obj)
            ).fetchone()[0]:
                raise RuntimeError("Unexpected schema resolution")
    os.environ["PAPERLENS_DSN"] = url
    return namespace


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["start", "stop", "test"])
    args = p.parse_args()
    if args.action == "start":
        start()
    elif args.action == "stop":
        stop()
    else:
        import pytest

        from .lab import activate

        activate("apitest")
        with connect_private():
            os.environ["PAPERLENS_DSN"] = conninfo()
            os.environ["PAPERLENS_TEST_PG"] = "1"
            if os.getenv("PAPERLENS_SYNTHESIS_E2E") != "1":
                os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            raise SystemExit(
                pytest.main(
                    [
                        "-q",
                        "tests/test_agent_api.py",
                        "--disable-warnings",
                        "--tb=short",
                    ]
                )
            )
