from __future__ import annotations

import csv
import json
from pathlib import Path

from .constants import DATASETS, DISPLAY_NAMES, PAPER_V2


def _fmt(value): return "BLOCKED" if value is None else f"{value:.4f}"


def aggregate(output_root: str | Path) -> dict:
    root = Path(output_root); rows = []
    for dataset in DATASETS:
        payload = json.loads((root / "eval" / dataset / "results.json").read_text(encoding="utf-8"))
        values = {key: payload["rows"].get(key, {}).get("mIoU") for key in "ABCD"}
        rows.append({"dataset": DISPLAY_NAMES[dataset], **values,
                     "C-B": values["C"] - values["B"],
                     "D-C": None if values["D"] is None else values["D"] - values["C"],
                     "D-B": None if values["D"] is None else values["D"] - values["B"]})
    def mean(key, subset):
        values = [row[key] for row in subset if row[key] is not None]
        return sum(values) / len(values) if values else None
    summaries = []
    for label, subset in (("Mean8", rows), ("Mean7-no-COCO", [r for r in rows if r["dataset"] != "COCO-Object"])):
        summaries.append({"dataset": label, **{k: mean(k, subset) for k in ("A","B","C","D","C-B","D-C","D-B")}})
    all_rows = rows + summaries; table = root / "tables"; table.mkdir(parents=True, exist_ok=True)
    fields = ["dataset", "A", "B", "C", "D", "C-B", "D-C", "D-B"]
    with (table / "main_abcd.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(all_rows)
    lines = ["| Dataset | A | B | C | D | C-B | D-C | D-B |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines += ["| " + " | ".join([r["dataset"]] + [_fmt(r[k]) for k in fields[1:]]) + " |" for r in all_rows]
    deltas = {key: [r[key] for r in rows if r[key] is not None] for key in ("C-B", "D-C", "D-B")}
    lines += ["", "## Sign counts", ""] + [f"- {k}: +{sum(x>0 for x in v)} / -{sum(x<0 for x in v)} / 0={sum(x==0 for x in v)}" for k,v in deltas.items()]
    (table / "main_abcd.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    reproduction = []
    for dataset, row in zip(DATASETS, rows):
        reproduction.append({"Dataset": DISPLAY_NAMES[dataset], "Paper-v2": PAPER_V2[dataset],
                             "Local-A": row["A"], "Difference": row["A"] - PAPER_V2[dataset]})
    reproduction.append({"Dataset": "Mean", "Paper-v2": 66.02,
                         "Local-A": sum(r["A"] for r in rows)/8,
                         "Difference": sum(r["A"] for r in rows)/8 - 66.02})
    with (table / "v2_reproduction.csv").open("w", newline="", encoding="utf-8") as handle:
        writer=csv.DictWriter(handle, fieldnames=reproduction[0]); writer.writeheader(); writer.writerows(reproduction)
    runtime_records=[]
    for dataset in DATASETS:
        payload=json.loads((root/"eval"/dataset/"results.json").read_text(encoding="utf-8")); samples=payload.get("runtime",[])
        if not samples: continue
        avg=lambda key: sum(float(x.get(key,0)) for x in samples)/len(samples)
        ecd=lambda row: sum(float(x.get("ecd_ms",{}).get(row,0)) for x in samples)/len(samples)
        common={"dataset":DISPLAY_NAMES[dataset],"image_encoder_calls_per_image":1,
                "anchor_decoder_buckets":avg("anchor_decoder_buckets"),"extra_sam3_encoder":0,
                "peak_vram_gib":max(float(x.get("peak_vram_bytes",0)) for x in samples)/(1024**3)}
        for row in ("A","B","C","D"):
            if row=="D" and payload.get("D_status")!="ENABLED": continue
            q1=avg("q1_decoder_buckets") if row in ("C","D") else 0.;q2=avg("q2_decoder_buckets") if row in ("C","D") else 0.
            fasc=avg("fasc_ms") if row=="D" else 0.; base=avg("anchor_path_ms")
            if row in ("C","D"): base+=avg("auxiliary_and_awm_ms")
            ms=base+fasc+ecd(row)
            runtime_records.append({**common,"row":row,"q1_decoder_buckets":q1,"q2_decoder_buckets":q2,
              "fasc_overhead_ms":fasc,"ecd_overhead_ms":ecd(row),"ms_per_image":ms,"fps":1000/ms if ms>0 else None})
    if runtime_records:
        with (table/"runtime.csv").open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=runtime_records[0]);writer.writeheader();writer.writerows(runtime_records)
    result={"rows":rows,"summaries":summaries,"sign_counts":{k:{"positive":sum(x>0 for x in v),"negative":sum(x<0 for x in v),"zero":sum(x==0 for x in v)} for k,v in deltas.items()}}
    (table / "main_abcd.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result
