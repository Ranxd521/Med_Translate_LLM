#!/usr/bin/env python3
"""End-to-end test: unseen drug names should be transliterated (Chinese) in the
live production pipeline, not copied as English. Runs entirely on the cpod host.
"""
import io, time, json, sys
import fitz, requests

BASE = "http://127.0.0.1:11009"

# (english drug, expected rule-based transliteration produced by our module)
UNSEEN = [
    ("Futibatinib", "氟替巴替尼"),
    ("sotorasib", "索酮拉西布"),
    ("adagrasib", "阿达拉西布"),
    ("Elacestrant", "琥拉司群"),
    ("capivasertib", "卡苄伐色替"),
]

# 1. build a small PDF with sentences using these unseen drugs
doc = fitz.open()
page = doc.new_page()
lines = [
    "Futibatinib is an irreversible kinase inhibitor used in cholangiocarcinoma.",
    "Patients received sotorasib 960 mg once daily in the trial.",
    "Adagrasib demonstrated clinically meaningful activity in NSCLC.",
    "Elacestrant was administered orally to postmenopausal women.",
    "The capivasertib plus fulvestrant regimen improved progression-free survival.",
]
y = 72
for ln in lines:
    page.insert_text((60, y), ln, fontsize=11)
    y += 26
pdf_bytes = doc.tobytes()
doc.close()
print(f"[1] built test PDF: {len(pdf_bytes)} bytes, {len(lines)} sentences")

# 2. upload
r = requests.post(f"{BASE}/v1/upload", files={"file": ("e2e_drug.pdf", pdf_bytes, "application/pdf")}, timeout=30)
r.raise_for_status()
upload_id = r.json()["upload_id"]
print(f"[2] uploaded: upload_id={upload_id}")

# 3. create translate task (en -> zh)
r = requests.post(f"{BASE}/v1/translate", json={"upload_id": upload_id, "lang_in": "en", "lang_out": "zh"}, timeout=30)
r.raise_for_status()
task_id = r.json()["task_id"]
print(f"[3] task created: task_id={task_id}")

# 4. poll status
status = None
for i in range(60):
    time.sleep(3)
    st = requests.get(f"{BASE}/v1/translate/{task_id}/status", timeout=15).json()
    status = st.get("status")
    print(f"    [{i*3:>3}s] status={status} progress={st.get('progress')}")
    if status in ("done", "completed", "success", "finished", "failed", "error"):
        if status in ("failed", "error"):
            print("    ERROR:", st.get("error"))
        break
if status not in ("done", "completed", "success", "finished"):
    print(f"[!] task did not finish cleanly (status={status}); will still try to fetch mono")

# 5. download mono PDF and extract text
mr = requests.get(f"{BASE}/v1/translate/{task_id}/mono", timeout=60)
if mr.status_code != 200 or not mr.content.startswith(b"%PDF"):
    print(f"[!] mono download failed: HTTP {mr.status_code}, {len(mr.content)} bytes")
    sys.exit(1)
mdoc = fitz.open(stream=mr.content, filetype="pdf")
out_text = "\n".join(p.get_text("text") for p in mdoc)
mdoc.close()
print(f"[5] mono PDF downloaded: {len(mr.content)} bytes")
print("=" * 70)
print("TRANSLATED OUTPUT TEXT:")
print(out_text.strip()[:1200])
print("=" * 70)

# 6. verdict: Chinese transliteration present? English drug name gone?
print("\n[6] VERDICT (unseen drug -> transliterated?):")
pass_n = 0
for en, zh in UNSEEN:
    zh_hit = zh in out_text
    # also accept if the stem suffix (last 2 chars) appears even if prefix differs
    stem_hit = zh[-2:] in out_text
    en_left = en.lower() in out_text.lower()
    ok = (zh_hit or stem_hit) and not en_left
    pass_n += ok
    flag = "PASS" if ok else ("PARTIAL(stem)" if stem_hit and not en_left else "CHECK")
    print(f"  {en:<14} expect~{zh:<8} zh_exact={zh_hit} stem={stem_hit} en_copied={en_left}  -> {flag}")
print(f"\nSummary: {pass_n}/{len(UNSEEN)} unseen drugs transliterated (not copied as English)")
