"""Per-word latency of the Pulli-A3 neural decoder, trie and overlays OFF.

Run on the machine the paper describes (Apple M4 Max), with the valimeli env:
  cd ~/Playspace/Gemini/pulli
  ../valimeli/valimeli-env/bin/python ~/Playspace/Claude/pulli_tools/measure_pulli_neural_latency.py
Writes benchmarks/pulli_neural_latency.json next to the data it was measured on.
Each timed call is one word, batch size 1, greedy decode, synchronised on MPS.
"""
import sys, os, csv, json, time, platform, statistics as st
import torch
REPO = os.path.expanduser("~/Playspace/Gemini/pulli")
sys.path.insert(0, os.path.join(REPO, "benchmarks")); sys.argv = ["x"]; os.chdir(REPO)
import eval_pure_neural_suite as E

CKPT = "models/multilingual_multitask_a3_best.pt"
rows = list(csv.DictReader(open("benchmarks/sheets_export/in_the_wild_golden_216_comparison.csv", encoding="utf-8")))
items = [(r["Roman_Input"].strip(), r["Lang_Code"]) for r in rows]
REPS = 5
out = {"checkpoint": CKPT, "items": "216-item audited suite inputs", "reps": REPS,
       "batch_size": 1, "decode": "greedy", "trie": "not loaded", "machine": platform.platform(),
       "processor": platform.processor(), "torch": torch.__version__, "results": {}}
devices = (["mps"] if torch.backends.mps.is_available() else []) + ["cpu"]
for devn in devices:
    dev = torch.device(devn)
    model, sv, tv = E.load_inference_model(CKPT, dev); model.eval()
    sync = torch.mps.synchronize if devn == "mps" else (lambda: None)
    ts = []
    with torch.no_grad():
        for r, l in items[:50]:
            E.transliterate_single(model, sv, tv, r, l, dev)  # warm-up
        for _ in range(REPS):
            for r, l in items:
                sync(); t = time.perf_counter()
                E.transliterate_single(model, sv, tv, r, l, dev)
                sync(); ts.append((time.perf_counter() - t) * 1000)
    ts.sort(); n = len(ts)
    res = {"n_calls": n, "mean_ms": round(st.mean(ts), 3), "sd_ms": round(st.stdev(ts), 3),
           "median_ms": round(ts[n // 2], 3), "p95_ms": round(ts[int(n * 0.95)], 3),
           "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 3)}
    out["results"][devn] = res
    print(devn, res)
json.dump(out, open("benchmarks/pulli_neural_latency.json", "w"), indent=1)
print("wrote benchmarks/pulli_neural_latency.json")
