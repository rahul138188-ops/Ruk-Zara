"""Evaluate real inference only. Labels: fraud, safe or ambiguous; text or audio input."""
import argparse
import json
import statistics
from pathlib import Path
from fastapi.testclient import TestClient
from app.config import ROOT
from app.main import app


def ratio(a,b):
    return a/b if b else None


def metrics(rows):
    binary=[r for r in rows if r["label"] in ("safe","fraud")]
    called=[r for r in binary if r["predicted"]!="ambiguous"]
    tp=sum(r["label"]=="fraud" and r["predicted"]=="fraud" for r in called)
    fp=sum(r["label"]=="safe" and r["predicted"]=="fraud" for r in called)
    tn=sum(r["label"]=="safe" and r["predicted"]=="safe" for r in called)
    fn=len(called)-tp-fp-tn
    times=[r["ms"] for r in rows]
    return {"cases":len(rows),"binary_cases":len(binary),"binary_decisions":len(called),
        "binary_coverage":ratio(len(called),len(binary)),
        "decided_only":{"tp":tp,"fp":fp,"tn":tn,"fn":fn,"accuracy":ratio(tp+tn,len(called)),
        "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn),
        "false_positive_rate":ratio(fp,fp+tn)},
        "three_way_accuracy":ratio(sum(r["label"]==r["predicted"] for r in rows),len(rows)),
        "all_fraud_high_risk_recall":ratio(tp,sum(r["label"]=="fraud" for r in binary)),
        "median_latency_ms":statistics.median(times) if times else None,
        "first_case_latency_ms":times[0] if times else None}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",type=Path,default=ROOT/"sample_data/scenarios.json")
    p.add_argument("--out",type=Path,default=Path("evaluation-results.json"))
    args=p.parse_args()
    rows=[]
    with TestClient(app,base_url="http://localhost") as client:
        for case in json.loads(args.dataset.read_text(encoding="utf8")):
            if case["label"] not in ("fraud","safe","ambiguous"):raise ValueError("Unknown label")
            if "audio" in case:
                response=client.post("/predict/audio",content=(args.dataset.parent/case["audio"]).read_bytes())
            else:
                response=client.post("/predict/text",json={"text":case["text"]})
            response.raise_for_status()
            data=response.json()
            level=data["risk_level"]
            predicted={"HIGH":"fraud","LOW":"safe","MEDIUM":"ambiguous","UNCERTAIN":"ambiguous"}[level]
            row={"id":case["id"],"label":case["label"],"predicted":predicted,"level":level,
                 "ms":data["inference_time_ms"]}
            if "audio" in case:
                row["transcript"] = data["transcript"]
                row["language"] = data["detected_language"]
                row["evidence"] = data["supporting_evidence"]
                row["emotional_cues"] = data["emotional_cues"]
            rows.append(row)
            print(row,flush=True)
    results={"metrics":metrics(rows),"rows":rows}
    args.out.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
    print(json.dumps(results["metrics"],indent=2))


if __name__=="__main__":
    main()

