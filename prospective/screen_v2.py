"""Assemble all-year evidence per pair (PubMed abstracts, PMC full-text snippets, OpenAlex incl. conference abstracts)
and screen it with a blind language-model reader. CLI: python screen_v2.py lit_v2.json screen.csv --model <model> (OpenAI-compatible endpoint, default OpenRouter)."""
import json, re, time, requests, xml.etree.ElementTree as ET

E = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def fetch_pubmed(pmids):
    ART = {}
    pmids = sorted(set(pmids))
    for i in range(0, len(pmids), 150):
        for t in range(4):
            try:
                r = requests.get(E + "efetch.fcgi", params={"db": "pubmed", "id": ",".join(pmids[i:i + 150]), "retmode": "xml"}, timeout=90)
                root = ET.fromstring(r.content); break
            except Exception:
                time.sleep(3)
        for a in root.findall('.//PubmedArticle'):
            pid = a.findtext('.//PMID')
            ti = ''.join(a.find('.//ArticleTitle').itertext()) if a.find('.//ArticleTitle') is not None else ''
            ab = ' '.join(''.join(x.itertext()) for x in a.findall('.//AbstractText'))
            yr = a.findtext('.//PubDate/Year') or (a.findtext('.//PubDate/MedlineDate') or '')[:4]
            jr = a.findtext('.//Journal/ISOAbbreviation') or ''
            pts = [p.text for p in a.findall('.//PublicationType')]
            ART[pid] = dict(title=ti, abstract=ab, year=yr, journal=jr, pubtypes=pts)
        time.sleep(0.4)
    return ART


def evidence_items(r, ART):
    items = []
    gre = re.compile(r"\b(" + "|".join(re.escape(g) for g in r["gene_terms"]) + r")\b")
    for p in r.get("pubmed_ids", [])[:8]:
        a = ART.get(p)
        if a: items.append(dict(src=f"PMID:{p}", kind="PubMed abstract" + (" (meeting abstract)" if any('Congress' in x or 'Meeting' in x for x in a['pubtypes']) else ""),
                                year=a['year'], venue=a['journal'], title=a['title'], text=a['abstract'][:2000]))
    for s in r.get("pmc_snippets", [])[:6]:
        items.append(dict(src=s['pmcid'] or f"PMID:{s['pmid']}", kind="full-text sentences", year=s['year'], venue='', title=s['title'], text=" … ".join(s['snippets'])[:1500]))
    oa = r.get("openalex") or {}
    seen = {i['title'].lower()[:80] for i in items}
    for h in (oa.get("hits") or [])[:12]:
        if (h['title'] or '').lower()[:80] in seen: continue
        txt = (h['title'] or '') + ' ' + (h['abstract'] or '')
        if not gre.search(txt): continue
        conf = h['type'] == 'conference-abstract' or 'Supplement' in str(h.get('issue'))
        items.append(dict(src=h['doi'] or h['openalex'], kind="conference abstract" if conf else f"OpenAlex {h['type']}", year=h['year'],
                          venue=h['venue'] or '', title=h['title'] or '', text=(h['abstract'] or '')[:1800]))
    return items


SYS = ("You are a biomedical curator. Given a gene, a disease and evidence items (journal or conference abstracts and full-text sentences), "
       "decide whether the evidence reports that the gene (or its protein) is associated with that disease or a clinically equivalent concept "
       "(pathogenic variants, genetic association, functional or mechanistic study in patients or disease models, diagnostic or biomarker association). "
       "Labels: 'supported' = at least one item reports a specific study linking the gene to the disease; 'weak' = linked only indirectly "
       "(gene in a multi-gene panel or list, related but different disease, expression only, review statement without data); "
       "'not_supported' = no link, or the symbol or term means something else. Answer with ONE line of JSON: "
       '{"label": "...", "source": "the src of the best item or empty", "kind": "its kind", "year": "its year", '
       '"how": "<=20 words: how the item relates this gene to this disease"}')


def build_requests(R, ART, model):
    reqs, keys = [], []
    for r in R:
        it = evidence_items(r, ART)
        r['_n_items'] = len(it)
        if not it: continue
        body = "\n\n".join(f"[{x['src']}] ({x['kind']}, {x['year']}, {x['venue']}) {x['title']}\n{x['text']}" for x in it)
        reqs.append(dict(prompt=f"Gene: {r['gene']} (aliases: {', '.join(r['gene_terms'][1:]) or 'none'})\nDisease: {r['disease']} "
                                f"(synonyms: {'; '.join(r['disease_terms'][1:]) or 'none'})\n\nEvidence:\n{body[:24000]}",
                         system=SYS, max_tokens=3000, model=model))
        keys.append((r['set'], r['rank'], r['gene'], r['cui']))
    return reqs, keys


def call_openai_compatible(reqs, base_url, api_key, model):
    """Send screening prompts to any OpenAI-compatible chat endpoint (e.g. OpenRouter); returns the reply texts."""
    out = []
    for q in reqs:
        msgs = [{"role": "system", "content": q["system"]}, {"role": "user", "content": q["prompt"]}]
        for t in range(4):
            try:
                r = requests.post(base_url.rstrip("/") + "/chat/completions", timeout=300,
                                  headers={"Authorization": f"Bearer {api_key}"},
                                  json={"model": model, "messages": msgs, "max_tokens": q["max_tokens"], "temperature": 0})
                r.raise_for_status(); out.append(r.json()["choices"][0]["message"]["content"] or ""); break
            except Exception:
                time.sleep(5 * (t + 1))
        else:
            out.append("")
    return out


def parse_label(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


if __name__ == "__main__":
    import argparse, csv, os
    ap = argparse.ArgumentParser(description="Blind language-model screen of the literature evidence collected by lit_search_v2.py")
    ap.add_argument("lit_json", help="output of lit_search_v2.py")
    ap.add_argument("out_csv")
    ap.add_argument("--model", required=True, help="model name at the endpoint")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--limit", type=int, default=0, help="screen only the first N pairs (testing)")
    a = ap.parse_args()
    R = json.load(open(a.lit_json))
    R = R[:a.limit] if a.limit else R
    ART = fetch_pubmed([p for r in R for p in (r.get("pubmed_ids") or [])])
    reqs, keys = build_requests(R, ART, a.model)
    texts = call_openai_compatible(reqs, a.base_url, os.environ[a.api_key_env], a.model)
    labelled = {k: parse_label(t) for k, t in zip(keys, texts)}
    with open(a.out_csv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["set", "rank", "gene", "cui", "label", "source", "kind", "year", "how"])
        for r in R:
            k = (r["set"], r["rank"], r["gene"], r["cui"]); j = labelled.get(k, {})
            w.writerow(list(k) + [j.get("label", "not_supported" if k not in labelled else ""), j.get("source", ""),
                                  j.get("kind", ""), j.get("year", ""), j.get("how", "")])
    print(f"screened {len(reqs)} of {len(R)} pairs -> {a.out_csv}")
