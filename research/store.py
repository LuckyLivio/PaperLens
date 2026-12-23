"""Project scoped PostgreSQL storage. Only the project-local server receives document data."""

import json
import os
from datetime import datetime, timezone

from psycopg import connect
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from . import ROOT


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def dsn():
    custom = os.getenv("PAPERLENS_DSN")
    if custom:
        parts = conninfo_to_dict(custom)
        if (
            parts.get("host") not in {"127.0.0.1", "::1", "localhost"}
            or "hostaddr" in parts
            or "service" in parts
        ):
            raise ValueError("Only loopback PostgreSQL is supported")
        return custom
    return make_conninfo(
        host="127.0.0.1",
        port=55439,
        user="paperlens",
        dbname="postgres",
        password=(ROOT / ".local/pg.pass").read_text().strip(),
    )


SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS research_project(
 id text PRIMARY KEY, body jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS research_chunk(
 project text REFERENCES research_project ON DELETE CASCADE,
 id text NOT NULL, paper text NOT NULL, body jsonb NOT NULL, embedding vector(1024),
 terms tsvector GENERATED ALWAYS AS (to_tsvector('english',body->>'text')) STORED,
 PRIMARY KEY(project,id));
CREATE INDEX IF NOT EXISTS research_fts ON research_chunk USING gin(terms);
CREATE INDEX IF NOT EXISTS research_doc ON research_chunk(project,paper);
CREATE TABLE IF NOT EXISTS research_revision(
 project text REFERENCES research_project ON DELETE CASCADE,
 run text NOT NULL, body jsonb NOT NULL, PRIMARY KEY(project,run));
"""


def public(data):
    return data | {
        "papers": [{k: v for k, v in p.items() if k != "blocks"} for p in data["papers"]],
        "paper_count": len(data["papers"]),
    }


class Store:
    def __init__(self):
        self.url = dsn()
        with connect(self.url, connect_timeout=4) as db:
            db.execute(SCHEMA)
        self.pool = ConnectionPool(self.url, min_size=1, max_size=5, open=True)

    def acquire_worker(self):
        """One recovering worker per project table, even across ports and DSN aliases."""
        lease = connect(self.url, connect_timeout=4, autocommit=True)
        try:
            locked = lease.execute(
                "SELECT pg_try_advisory_lock(hashtext('paperlens.worker'), "
                "'research_project'::regclass::oid::int)"
            ).fetchone()[0]
            if not locked:
                raise RuntimeError("此研究库已有运行中的 PaperLens 服务，请先关闭原服务。")
            return lease
        except Exception:
            lease.close()
            raise

    def all(self):
        with self.pool.connection() as db:
            return [
                r[0]
                for r in db.execute("SELECT body FROM research_project ORDER BY body->>'updated_at' DESC")
            ]

    def summaries(self):
        with self.pool.connection() as db:
            return [
                r[0]
                for r in db.execute("""SELECT jsonb_build_object(
                'id',id,'title',body->'title','topic',body->'topic','status',body->'status',
                'updated_at',body->'updated_at','paper_count',jsonb_array_length(body->'papers'))
                FROM research_project ORDER BY body->>'updated_at' DESC""")
            ]

    def signal(self, pid):
        with self.pool.connection() as db:
            return db.execute(
                "SELECT body->>'updated_at',body->>'status' FROM research_project WHERE id=%s", (pid,)
            ).fetchone()

    def get(self, pid):
        with self.pool.connection() as db:
            r = db.execute("SELECT body FROM research_project WHERE id=%s", (pid,)).fetchone()
            return r[0] if r else None

    def save(self, p, archive=False):
        p["updated_at"] = now()
        with self.pool.connection() as db:
            db.execute(
                "INSERT INTO research_project VALUES(%s,%s) ON CONFLICT(id) DO UPDATE SET body=excluded.body",
                (p["id"], Jsonb(p)),
            )
            if archive:
                db.execute(
                    "INSERT INTO research_revision VALUES(%s,%s,%s) ON CONFLICT DO NOTHING",
                    (p["id"], p["run_id"], Jsonb(public(p))),
                )

    def forget(self, pid, paper):
        with self.pool.connection() as db:
            db.execute("DELETE FROM research_chunk WHERE project=%s AND paper=%s", (pid, paper))

    def revision(self, pid, rid):
        with self.pool.connection() as db:
            r = db.execute(
                "SELECT body FROM research_revision WHERE project=%s AND run=%s", (pid, rid)
            ).fetchone()
            return r[0] if r else None

    def index(self, pid, query, rows, vecs, question):
        paper = rows[0]["paper_id"]
        ids = [e["id"] for e in rows]
        with self.pool.connection() as db:
            known = {
                r[0]
                for r in db.execute(
                    "SELECT id FROM research_chunk WHERE project=%s AND paper=%s", (pid, paper)
                )
            }
            data = [
                (pid, e["id"], paper, Jsonb(e), json.dumps(v.tolist()))
                for e, v in zip(rows, vecs)
                if e["id"] not in known
            ]
            if data:
                with db.cursor() as cursor:
                    cursor.executemany(
                        "INSERT INTO research_chunk VALUES (%s,%s,%s,%s,%s::vector) ON CONFLICT DO NOTHING",
                        data,
                    )
            # Exact cosine and ranked lexical lists. Restrict both lists to the current revision.
            args = (pid, paper, ids)
            sem = db.execute(
                """SELECT id FROM research_chunk WHERE project=%s AND paper=%s AND id=ANY(%s)
                ORDER BY embedding <=> %s::vector,id LIMIT 64""",
                (*args, json.dumps(question.tolist())),
            ).fetchall()
            lex = db.execute(
                """SELECT id FROM research_chunk WHERE project=%s AND paper=%s AND id=ANY(%s)
                AND terms @@ websearch_to_tsquery('english',%s)
                ORDER BY ts_rank(terms,websearch_to_tsquery('english',%s)) DESC,id LIMIT 32""",
                (*args, query, query),
            ).fetchall()
            from paperlens.ranking.hybrid import fuse_ranks

            return [r["paragraph_id"] for r in fuse_ranks([x[0] for x in lex], [x[0] for x in sem], 64)]
