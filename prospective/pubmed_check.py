
import json, time, urllib.request, urllib.parse, sys
qs=json.load(open("queries.json")); out=[]
B="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
def get(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r: return r.read().decode()
        except Exception as e: time.sleep(2+3*t)
    return None
for i,q in enumerate(qs):
    term=f'{q["gene"]}[tiab] AND ({q["disease"]})'
    rec=dict(q)
    for lab,extra in (("all",""),("since2020"," AND 2020:2026[dp]")):
        u=B+"esearch.fcgi?"+urllib.parse.urlencode({"db":"pubmed","term":term+extra,"retmode":"json","retmax":8,"sort":"relevance"})
        s=get(u); time.sleep(0.4)
        try: j=json.loads(s)["esearchresult"]; rec[lab+"_count"]=int(j["count"]); rec[lab+"_pmids"]=j["idlist"]
        except Exception: rec[lab+"_count"]=None; rec[lab+"_pmids"]=[]
    if rec.get("since2020_pmids"):
        u=B+"efetch.fcgi?"+urllib.parse.urlencode({"db":"pubmed","id":",".join(rec["since2020_pmids"][:5]),"rettype":"abstract","retmode":"text"})
        rec["abstracts"]=get(u); time.sleep(0.4)
    out.append(rec)
    if i%50==0: print(i, flush=True); json.dump(out,open("pubmed_results.json","w"))
json.dump(out,open("pubmed_results.json","w")); print("done")
