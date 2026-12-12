"""Expanded literature search for prospective predictions and background pairs (all years).

Sources
  PubMed (titles/abstracts, all years) with gene aliases (NCBI Gene) and disease synonyms (MedGen)
  PMC full text (all years), with sentence-level snippets around co-mentions
  Crossref (journal articles, conference abstracts/proceedings such as AACR/ASCO/ASHG/ESHG supplements)
  Europe PMC (PubMed + PMC + preprints), if the service is up
Output: pros/lit_v2.json (one record per pair)
"""
import json, re, sys, time, urllib.parse, xml.etree.ElementTree as ET
import requests

E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
S = requests.Session()


def get(url, params=None, tries=4, timeout=60):
    for t in range(tries):
        try:
            r = S.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 + 3 * t); continue
            return r
        except Exception:
            time.sleep(2 + 3 * t)
    return None


def eu(path, **p):
    time.sleep(0.36)
    return get(E + path, p)


GENE_CACHE, DIS_CACHE = {}, {}


def gene_terms(sym):
    if sym in GENE_CACHE: return GENE_CACHE[sym]
    terms = [sym]
    r = eu("esearch.fcgi", db="gene", term=f"{sym}[sym] AND human[orgn]", retmode="json")
    try:
        ids = r.json()["esearchresult"]["idlist"]
        if ids:
            s = eu("esummary.fcgi", db="gene", id=ids[0], retmode="json").json()["result"][ids[0]]
            for a in (s.get("otheraliases") or "").split(","):
                a = a.strip()
                if len(a) >= 4 and not re.fullmatch(r"(PF|EC|CD|KIAA)?\d+|[A-Z]{2}\d{1,2}", a):
                    terms.append(a)
    except Exception:
        pass
    GENE_CACHE[sym] = list(dict.fromkeys(terms))[:6]
    return GENE_CACHE[sym]


def dis_terms(name):
    if name in DIS_CACHE: return DIS_CACHE[name]
    terms = [name]
    q = re.sub(r'["\[\]]', ' ', name)
    r = eu("esearch.fcgi", db="medgen", term=f'"{q}"[TITL]', retmode="json")
    try:
        ids = r.json()["esearchresult"]["idlist"][:1]
        if ids:
            s = eu("esummary.fcgi", db="medgen", id=ids[0], retmode="json").json()["result"][ids[0]]
            names = re.findall(r"<Name [^>]*>([^<]+)</Name>", s.get("conceptmeta", ""))
            for n in sorted(set(n.strip() for n in names), key=len):
                if 8 <= len(n) <= 80 and " " in n and n.lower() not in {t.lower() for t in terms} and not re.search(r"caused by mutation in", n, re.I):
                    terms.append(n)
    except Exception:
        pass
    DIS_CACHE[name] = terms[:7]
    return DIS_CACHE[name]


def q_or(terms, field=""):
    return "(" + " OR ".join(f'"{t}"{field}' for t in terms) + ")"


def sentences_with(text, gts, dts):
    out = []
    sents = re.split(r"(?<=[.!?])\s+", text)
    gre = re.compile(r"\b(" + "|".join(re.escape(g) for g in gts) + r")\b")
    dre = re.compile("|".join(re.escape(d) for d in dts), re.I)
    for i, s in enumerate(sents):
        win = " ".join(sents[max(0, i - 1): i + 2])
        if gre.search(s) and dre.search(win):
            out.append(win[:600])
        if len(out) >= 3: break
    return out


def pmc_snippets(pmcids, gts, dts):
    res = []
    if not pmcids: return res
    r = eu("efetch.fcgi", db="pmc", id=",".join(pmcids[:8]), retmode="xml")
    if r is None: return res
    try:
        root = ET.fromstring(r.content)
    except Exception:
        return res
    for art in root.findall(".//article"):
        pid = None
        for a in art.findall(".//article-id"):
            if a.get("pub-id-type") in ("pmcid", "pmc"): pid = a.text
        pm = None
        for a in art.findall(".//article-id"):
            if a.get("pub-id-type") == "pmid": pm = a.text
        title = "".join(art.find(".//article-title").itertext()) if art.find(".//article-title") is not None else ""
        yr = art.findtext(".//pub-date/year") or ""
        body = " ".join("".join(p.itertext()) for p in art.findall(".//body//p"))
        ab = " ".join("".join(p.itertext()) for p in art.findall(".//abstract//p"))
        sn = sentences_with(ab + " " + body, gts, dts)
        if sn:
            res.append(dict(pmcid=pid, pmid=pm, year=yr, title=title, snippets=sn))
    return res


def crossref(gts, dts):
    out = []
    q = f"{gts[0]} {dts[0]}"
    r = get("https://api.crossref.org/works", dict(**{"query.bibliographic": q}, rows=25,
                                                    select="DOI,title,container-title,type,issued,abstract,page"))
    time.sleep(0.2)
    try:
        items = r.json()["message"]["items"]
    except Exception:
        return out
    gre = re.compile(r"\b(" + "|".join(re.escape(g) for g in gts) + r")\b")
    dre = re.compile("|".join(re.escape(d) for d in dts), re.I)
    for it in items:
        t = " ".join(it.get("title") or []); ab = re.sub("<[^>]+>", " ", it.get("abstract") or "")
        if gre.search(t + " " + ab) and dre.search(t + " " + ab):
            out.append(dict(doi=it.get("DOI"), title=t, venue=" ".join(it.get("container-title") or []), type=it.get("type"),
                            year=(it.get("issued", {}).get("date-parts") or [[None]])[0][0], abstract=ab[:2500]))
    return out


def europepmc(gts, dts):
    q = q_or(gts) + " AND " + q_or(dts)
    r = get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", dict(query=q, format="json", pageSize=25, resultType="core"), tries=2)
    try:
        j = r.json(); rs = j["resultList"]["result"]
    except Exception:
        return None
    return dict(count=j.get("hitCount"), hits=[dict(id=x.get("id"), source=x.get("source"), pmid=x.get("pmid"), title=x.get("title"),
                                                    journal=(x.get("journalInfo") or {}).get("journal", {}).get("title") or x.get("bookOrReportDetails", {}).get("publisher"),
                                                    year=x.get("pubYear"), pubtype=";".join((x.get("pubTypeList") or {}).get("pubType", [])),
                                                    abstract=(x.get("abstractText") or "")[:2500]) for x in rs])


import os
OA_KEY = os.environ.get("OPENALEX_API_KEY", "")


def oa_abstract(inv):
    if not inv: return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def openalex(gts, dts):
    if not OA_KEY: return None
    q = q_or(gts) + " AND " + q_or(dts)
    out = {}
    r = get("https://api.openalex.org/works", {"filter": "title_and_abstract.search:" + q, "per-page": 25, "api_key": OA_KEY,
             "sort": "relevance_score:desc",
             "select": "id,doi,display_name,publication_year,type,primary_location,abstract_inverted_index,biblio"}, tries=3)
    try:
        j = r.json(); out["count"] = j["meta"]["count"]
    except Exception:
        return None
    hits = []
    for w in j["results"]:
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        hits.append(dict(openalex=w["id"], doi=w.get("doi"), title=w.get("display_name"), year=w.get("publication_year"), type=w.get("type"),
                         venue=src, issue=(w.get("biblio") or {}).get("issue"), abstract=oa_abstract(w.get("abstract_inverted_index"))[:2500]))
    out["hits"] = hits
    out["n_conference"] = sum(h["type"] == "conference-abstract" or "Supplement" in str(h["issue"]) for h in hits)
    return out


def run(pairs, out_path):
    out = []
    for i, p in enumerate(pairs):
        gts = gene_terms(p["gene"]); dts = dis_terms(p["disease"])
        rec = dict(p, gene_terms=gts, disease_terms=dts)
        dq = "((" + re.sub(r'["()\[\]]', ' ', dts[0]) + ")" + "".join(f' OR "{d}"[tiab]' for d in dts[1:]) + ")"
        q = q_or(gts, "[tiab]") + " AND " + dq
        r = eu("esearch.fcgi", db="pubmed", term=q, retmode="json", retmax=20, sort="relevance")
        try: j = r.json()["esearchresult"]; rec["pubmed_count"] = int(j["count"]); rec["pubmed_ids"] = j["idlist"]
        except Exception: rec["pubmed_count"] = None; rec["pubmed_ids"] = []
        q2 = q_or(gts) + " AND " + q_or(dts)
        r = eu("esearch.fcgi", db="pmc", term=q2, retmode="json", retmax=10, sort="relevance")
        try: j = r.json()["esearchresult"]; rec["pmc_count"] = int(j["count"]); pmcids = j["idlist"]
        except Exception: rec["pmc_count"] = None; pmcids = []
        rec["pmc_snippets"] = pmc_snippets(pmcids, gts, dts) if rec["pmc_count"] else []
        rec["openalex"] = openalex(gts, dts)
        out.append(rec)
        if i % 20 == 0:
            print(i, p["gene"], rec["pubmed_count"], rec["pmc_count"], (rec["openalex"] or {}).get("count"), flush=True)
            json.dump(out, open(out_path, "w"))
    json.dump(out, open(out_path, "w"))


if __name__ == "__main__":
    pairs = json.load(open(sys.argv[1]))
    run(pairs, sys.argv[2])
