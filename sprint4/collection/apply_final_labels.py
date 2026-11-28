"""Write the type-blind final COMPLEXITY labels into the dataset and the private provenance files.
The first-pass labels are backed up under collection/backup_first_pass_labels/ and kept in the provenance as complexity_first_pass_digit."""
import csv, json, shutil
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parent
band = lambda d: "Low" if d <= 2 else ("Medium" if d <= 4 else "High")
bk = HERE / "backup_first_pass_labels"; bk.mkdir(exist_ok=True)
final = json.loads((HERE / "final_digits.json").read_text(encoding="utf-8"))
for role in ("train", "test"):
    blind = json.loads((HERE / f"blind_labels_{role}.json").read_text(encoding="utf-8"))
    adj = json.loads((HERE / f"adjudicated_{role}.json").read_text(encoding="utf-8"))
    for f in (ROOT / "dataset" / f"{role}.jsonl", ROOT / "audit_private" / f"provenance_{role}.jsonl", ROOT / "audit_private" / f"provenance_{role}.csv"):
        if not (bk / f.name).exists():
            shutil.copy(f, bk / f.name)
    rows = [json.loads(l) for l in (bk / f"{role}.jsonl").open(encoding="utf-8")]
    for r in rows:
        d = final[role][r["task_id"]]
        r["complexity_score"] = round(d / 6, 2); r["complexity"] = band(d)
    with (ROOT / "dataset" / f"{role}.jsonl").open("w", encoding="utf-8", newline="\n") as w:
        for r in rows: w.write(json.dumps(r, ensure_ascii=False) + "\n")
    prov = [json.loads(l) for l in (bk / f"provenance_{role}.jsonl").open(encoding="utf-8")]
    for p in prov:
        t = p["task_id"]; d = final[role][t]
        p["complexity_first_pass_digit"] = p["complexity_rubric_digit"]
        p["complexity_blind_digit"] = blind[t]
        p["complexity_rubric_digit"] = d
        p["complexity_score"] = round(d / 6, 2); p["complexity"] = band(d)
        p["complexity_label_method"] = "type-blind-reread+adjudicated" if t in adj else "type-blind-reread"
    with (ROOT / "audit_private" / f"provenance_{role}.jsonl").open("w", encoding="utf-8", newline="\n") as w:
        for p in prov: w.write(json.dumps(p, ensure_ascii=False) + "\n")
    cols = list(prov[0].keys())
    with (ROOT / "audit_private" / f"provenance_{role}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=cols); cw.writeheader(); cw.writerows(prov)
    print(role, "written", len(rows))
