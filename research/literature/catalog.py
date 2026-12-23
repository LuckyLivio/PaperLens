"""Public metadata adapters. Text, even if it resembles a tool call, is data."""
import asyncio
import html
import json
import re
from typing import Literal
from urllib.parse import quote, unquote
from xml.etree import ElementTree as ET

from pydantic import BaseModel

from .transport import Fetcher, Unavailable


Source = Literal["arxiv", "crossref", "pubmed", "pmc"]
DEFAULT = ("arxiv", "crossref", "pubmed")
ARXIV = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d{1,3})?", re.ASCII)
DOI = re.compile(r"10\.\d{4,9}/[^\s<>?#\\]+")
PMCID = re.compile(r"PMC\d{1,10}")
ACL = re.compile(r"10\.18653/(?:v1/)?(\d{4}\.[a-z0-9-]+\.\d+|[a-z]\d\d-\d{4})", re.I)


class Paper(BaseModel):
    id: str
    title: str
    source: Source
    url: str
    year: str = ""
    abstract: str = ""
    authors: list[str] = []
    doi: str = ""
    arxiv: str = ""
    pmid: str = ""
    pmcid: str = ""
    license: str = ""
    access: Literal["metadata", "abstract"] = "metadata"
    pdf_available: bool = False


def clean(text, maximum=8000):
    text = html.unescape(re.sub("<[^>]*>", " ", text or ""))
    return " ".join(text.split())[:maximum]


def xml(data):
    if b"<!ENTITY" in data or b"\0" in data:
        raise Unavailable("Unsupported XML")
    return ET.fromstring(data)


def field(element, path):
    node = element.find(path)
    return "" if node is None else clean("".join(node.itertext()))


def identify(query):
    """Only route whole identifiers. Never dereference an input URL."""
    key = query.strip()
    doi = re.sub(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", "", key, flags=re.I)
    doi = unquote(doi)
    if DOI.fullmatch(doi) and not {".", ".."}.intersection(doi.split("/")):
        if doi.lower().startswith("10.48550/arxiv.") and ARXIV.fullmatch(doi[15:]):
            return "arxiv", doi[15:]
        return "crossref", doi
    arxiv = re.sub(r"^(?:arxiv:\s*|https?://arxiv\.org/(?:abs|pdf)/)", "", key, flags=re.I)
    arxiv = arxiv.removesuffix(".pdf")
    if ARXIV.fullmatch(arxiv):
        return "arxiv", arxiv
    pmid = re.sub(r"^(?:pmid:\s*|https?://pubmed\.ncbi\.nlm\.nih\.gov/)", "", key, flags=re.I).rstrip("/")
    if re.fullmatch(r"[0-9]{1,10}", pmid):
        return "pubmed", pmid
    pmcid = re.sub(r"^PMCID:\s*", "", key.upper())
    if PMCID.fullmatch(pmcid):
        return "pmc", pmcid
    return None, key


def acl_id(doi):
    match = ACL.fullmatch(doi)
    if not match:
        return ""
    code = match[1]
    return code.lower() if code[0].isdigit() else code.upper()


async def arxiv(fetch, key, limit, exact):
    # Short phrases work well directly. For natural-language questions,
    # preserve up to six content terms without passing through query syntax.
    words = re.findall(r"[a-zA-Z0-9-]+", key)
    if not exact and not words:
        raise Unavailable("English keywords required")
    stop = "for the of what is a an in and compare how does do to are with on by from which".split()
    terms = [w for w in words if w.lower() not in stop][:6]
    query = 'all:"' + " ".join(words) + '"' if len(words) <= 4 else " AND ".join(
        f"all:{w}" for w in terms or words[:4]
    )
    params = {"id_list": key} if exact else {"search_query": query, "max_results": limit}
    feed = xml(await fetch.get("arxiv", "query", params))
    papers = []
    for entry in feed.findall("{*}entry"):
        code = field(entry, "{*}id").split("/abs/")[-1]
        if not ARXIV.fullmatch(code):
            raise Unavailable("arXiv query rejected")
        paper_id = re.sub(r"v\d+$", "", code)
        papers.append(Paper(
            id="arxiv:" + paper_id, arxiv=code, source="arxiv", doi=field(entry, "{*}doi"),
            title=field(entry, "{*}title"), abstract=field(entry, "{*}summary"),
            authors=[field(a, "{*}name") for a in entry.findall("{*}author")[:30]],
            url="https://arxiv.org/abs/" + code, year=field(entry, "{*}published")[:4],
            license="arXiv personal research, check article license before redistribution",
            pdf_available=True,
        ))
    return papers


async def crossref(fetch, key, limit, exact):
    if exact:
        path = "/" + quote(key, safe="/")
        data = await fetch.get("crossref", path)
        items = [json.loads(data)["message"]]
    else:
        params = {"query.bibliographic": key, "rows": limit,
                  "select": "DOI,title,abstract,published,author"}
        data = await fetch.get("crossref", "", params)
        items = json.loads(data)["message"]["items"]
    papers = []
    for item in items:
        doi = item.get("DOI", "")
        if not DOI.fullmatch(doi) or not item.get("title"):
            continue
        year = str(item.get("published", {}).get("date-parts", [[""]])[0][0])
        code = acl_id(doi)
        license = ""
        if code:
            license = "CC BY 4.0" if year.isdigit() and int(year) >= 2016 else "See ACL Anthology license"
        papers.append(Paper(
            id="doi:" + doi.lower(), source="crossref", doi=doi,
            title=clean(item["title"][0]), abstract=clean(item.get("abstract")),
            authors=[clean(a.get("given", "") + " " + a.get("family", "")) for a in item.get("author", [])[:30]],
            url="https://doi.org/" + quote(doi, safe="/"), year=year, license=license,
            pdf_available=bool(code),
        ))
    return papers


async def pubmed(fetch, key, limit, exact):
    if exact:
        ids = [key]
    else:
        data = await fetch.get("pubmed", "esearch.fcgi", dict(
            db="pubmed", term=key, sort="relevance", retmax=limit, retmode="json", tool="PaperLens"
        ))
        ids = json.loads(data)["esearchresult"]["idlist"]
        if not ids:
            return []
    root = xml(await fetch.get("pubmed", "efetch.fcgi", dict(
        db="pubmed", id=",".join(ids), retmode="xml", tool="PaperLens"
    )))
    papers = []
    for article in root.findall("PubmedArticle"):
        pmid = field(article, "MedlineCitation/PMID")
        if pmid not in ids:
            continue
        fields = article.find("MedlineCitation/Article")
        if fields is None:
            continue
        codes = {x.get("IdType"): x.text or "" for x in article.findall("PubmedData/ArticleIdList/ArticleId")}
        papers.append(Paper(
            id="pmid:" + pmid, pmid=pmid, source="pubmed", pmcid=codes.get("pmc", ""), doi=codes.get("doi", ""),
            title=field(fields, "ArticleTitle"),
            abstract=clean(" ".join("".join(x.itertext()) for x in fields.findall("Abstract/AbstractText"))),
            authors=[field(a, "LastName") for a in fields.findall("AuthorList/Author")[:30]],
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", year=field(fields, "Journal/JournalIssue/PubDate/Year"),
        ))
    return papers


async def pmc_record(fetch, key):
    if not PMCID.fullmatch(key):
        raise Unavailable("Invalid PMCID")
    index = xml(await fetch.get("pmc", "", {"list-type": 2, "prefix": key + ".", "delimiter": "/"}))
    versions = [int(m[1]) for x in index.findall("{*}CommonPrefixes/{*}Prefix")
                if (m := re.fullmatch(key + r"\.(\d+)/", x.text or ""))]
    if not versions:
        raise Unavailable("No public PMC cloud record")
    version = f"{key}.{max(versions)}"
    record = json.loads(await fetch.get("pmc", f"{version}/{version}.json"))
    if record["pmcid"] != key or record.get("is_retracted"):
        raise Unavailable("Retracted or mismatched PMC record")
    path = f"{version}/{version}.pdf"
    available = (
        record.get("is_pmc_openaccess") is True
        and (record.get("license_code") or "").startswith("CC")
        and (record.get("pdf_url") or "").split("?")[0] == "s3://pmc-oa-opendata/" + path
    )
    return record, path if available else ""


async def pmc(fetch, key, limit, exact):
    if exact:
        ids = [key[3:]]
    else:
        data = await fetch.get("pubmed", "esearch.fcgi", dict(
            db="pmc", term=f"({key})[Title/Abstract]", retmax=limit, retmode="json", tool="PaperLens"
        ))
        ids = json.loads(data)["esearchresult"]["idlist"]
        if not ids:
            return []
    data = await fetch.get("pubmed", "esummary.fcgi", dict(
        db="pmc", id=",".join(ids), retmode="json", tool="PaperLens"
    ))
    records = json.loads(data)["result"]
    out = []
    for uid in ids:
        item = records.get(uid, {})
        if not item.get("title"):
            continue
        codes = {row["idtype"]: row["value"] for row in item.get("articleids", [])}
        pmcid = "PMC" + uid
        out.append(Paper(
            id="pmc:" + pmcid, pmcid=pmcid, source="pmc", pmid=codes.get("pmid", ""),
            doi=codes.get("doi", ""), title=clean(item["title"]), year=item.get("pubdate", "")[:4],
            authors=[clean(row.get("name")) for row in item.get("authors", [])[:30]],
            url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
        ))
    return out


def tokens(s):
    return set(re.findall(r"[\w]+", s.casefold()))


def deduplicate(query, batches, limit):
    # Rank within each result list, prefer query terms in the title and
    # retrievable versions. Keep one intact source, never splice two abstracts.
    terms = tokens(query)
    ranked = []
    for papers in batches:
        for index, p in enumerate(papers):
            if not p.title:
                continue
            p.access = "abstract" if p.abstract else "metadata"
            overlap = len(terms & tokens(p.title)) / max(len(terms), 1)
            score = overlap + 1 / (index + 2) + 0.45 * p.pdf_available + 0.15 * bool(p.abstract)
            ranked.append((score, p))
    seen = set()
    unique = []
    for _, p in sorted(ranked, key=lambda row: -row[0]):
        keys = {p.id}
        keys.update(k + ":" + value.casefold() for k in ("doi", "pmid", "pmcid")
                    if (value := getattr(p, k)))
        title = re.sub(r"\W", "", p.title.casefold())
        if len(title) >= 30:
            keys.add("title:" + title)
        if not keys & seen:
            unique.append(p)
        seen.update(keys)
    return unique[:limit]


PROVIDERS = {"arxiv": arxiv, "crossref": crossref, "pubmed": pubmed, "pmc": pmc}


def diagnostic(exc):
    return str(exc) if isinstance(exc, Unavailable) else type(exc).__name__


async def search_catalog(query: str, limit: int, sources: list[Source]):
    fetch = Fetcher()
    kind, key = identify(query)
    if not key:
        raise Unavailable("Empty search")
    if kind:
        if kind not in sources and not (kind == "pmc" and "pubmed" in sources):
            return [], [f"{kind}: identifier outside requested catalog"], fetch
        sources = [kind]
    else:
        sources = list(dict.fromkeys(sources))

    async def lookup(source):
        try:
            async with asyncio.timeout(20):
                rows = await PROVIDERS[source](fetch, key, limit, bool(kind))
                return rows, None
        except Exception as exc:
            return [], source + ": " + diagnostic(exc)

    results = await asyncio.gather(*(lookup(s) for s in sources))
    papers = deduplicate(query, [batch for batch, _ in results], limit)
    errors = [error for _, error in results if error]
    # Probe one potential PMC full text, keeping the search bounded to at most
    # two extra metadata requests. A PMCID alone never implies an OA license.
    candidate = next((p for p in papers if p.source in ("pubmed", "pmc") and p.pmcid), None)
    if candidate:
        try:
            async with asyncio.timeout(8):
                record, path = await pmc_record(fetch, candidate.pmcid)
                candidate.pdf_available = bool(path)
                candidate.license = record.get("license_code") or ""
        except Exception as exc:
            errors.append("pmc: " + diagnostic(exc))
    return papers, errors, fetch


async def fetch_pdf(fetch, arxiv, doi, pmcid):
    if arxiv and ARXIV.fullmatch(arxiv):
        return await fetch.get("preprint", arxiv, pdf=True)
    if code := acl_id(doi):
        return await fetch.get("acl", code + ".pdf", pdf=True)
    if PMCID.fullmatch(pmcid):
        _, path = await pmc_record(fetch, pmcid)
        if path:
            return await fetch.get("pmc", path, pdf=True)
    raise Unavailable("No supported open PDF. Use the source page or import a lawful local copy.")
