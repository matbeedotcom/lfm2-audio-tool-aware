"""TPR + FPR measurement of the v4.1 blip detector, using the exact
coordinator detection logic (cb0[0:2] == (430, 127) over the first two
audio tokens). TPR over tool_match rows; FPR over non_tool + tool_miss
+ tool_result_speak rows. CPU, greedy audio top-k as configurable."""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from smoke_inference import generate_one, load_finetuned, load_wav  # type: ignore

BLIP_PREFIX = (430, 127)

def cb0_of(tok):
    try:
        arr = tok.detach().cpu().numpy().squeeze().reshape(-1)
        return int(arr[0])
    except Exception:
        return None

def is_blip_prefix(seq):
    return len(seq) >= 2 and int(seq[0]) == BLIP_PREFIX[0] and int(seq[1]) == BLIP_PREFIX[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finetuned-dir", type=Path, required=True)
    ap.add_argument("--eval-jsonl", type=Path, required=True)
    ap.add_argument("--n-tool", type=int, default=8)
    ap.add_argument("--n-nontool-per-class", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--base-model", default="LiquidAI/LFM2.5-Audio-1.5B")
    ap.add_argument("--audio-top-k", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    rows = [json.loads(l) for l in a.eval_jsonl.read_text().splitlines() if l.strip()]
    rng = random.Random(a.seed)
    tool = [r for r in rows if r["class"] == "tool_match"]
    nontool_classes = ["non_tool", "tool_miss", "tool_result_speak"]
    picked = []
    picked += [(r, "TPR") for r in rng.sample(tool, min(a.n_tool, len(tool)))]
    for c in nontool_classes:
        rs = [r for r in rows if r["class"] == c]
        picked += [(r, "FPR") for r in rng.sample(rs, min(a.n_nontool_per_class, len(rs)))]
    rng.shuffle(picked)
    print(f"rows: {len(picked)} tool+non-tool", flush=True)
    t0 = time.time()
    print(f"loading model from {a.finetuned_dir} on {a.device} ...", flush=True)
    model, processor = load_finetuned(a.base_model, a.finetuned_dir, a.device)
    print(f"model loaded in {time.time() - t0:.0f}s", flush=True)
    results = []
    for i, (row, direction) in enumerate(picked, 1):
        wav_path = a.eval_jsonl.parent / row["user_audio_path"]
        rec = {"i": i, "direction": direction, "class": row["class"], "scenario": row.get("scenario"), "query": row["user_query"][:60]}
        if not wav_path.exists():
            rec["outcome"] = "missing_audio"; results.append(rec); continue
        user_wav, sr = load_wav(wav_path)
        ts = time.time()
        try:
            _t, _nt, _na, audio_tokens = generate_one(
                model, processor, system_prompt=row["system_prompt"], user_wav=user_wav,
                sample_rate=sr, max_new_tokens=a.max_new, audio_temperature=1.0,
                audio_top_k=a.audio_top_k, collect_audio=True)
        except Exception as e:
            rec.update(outcome="error", error=str(e)[:120]); results.append(rec)
            print(f"  [{i:>2}/{len(picked)}] ERROR {e}", flush=True); continue
        cb0 = [cb0_of(t) for t in audio_tokens[:4]]
        rec["cb0_first4"] = cb0
        rec["gen_s"] = round(time.time() - ts, 1)
        if len([c for c in cb0 if c is not None]) < 2:
            rec.update(outcome="no_audio", blip=False)
        else:
            hit = is_blip_prefix(cb0[:2])
            rec.update(outcome="checked", blip=bool(hit))
        verdict = "hit" if rec.get("blip") else "miss"
        print(f"  [{i:>2}/{len(picked)}] {direction} {row['class'][:18]:<18} cb0[:2]={cb0[:2]} -> {verdict} ({rec.get('gen_s', 0):.0f}s)", flush=True)
        results.append(rec)
    checked = [r for r in results if r.get("outcome") == "checked"]
    tpr_rows = [r for r in checked if r["direction"] == "TPR"]
    fpr_rows = [r for r in checked if r["direction"] == "FPR"]
    tpr = sum(1 for r in tpr_rows if r["blip"]) / max(len(tpr_rows), 1)
    fpr = sum(1 for r in fpr_rows if r["blip"]) / max(len(fpr_rows), 1)
    summary = {
        "n_tool_checked": len(tpr_rows), "n_tool_blips": sum(1 for r in tpr_rows if r["blip"]), "TPR": tpr,
        "n_nontool_checked": len(fpr_rows), "n_nontool_blips": sum(1 for r in fpr_rows if r["blip"]), "FPR": fpr,
        "detector": "cb0[0:2] == (430, 127)", "audio_top_k": a.audio_top_k, "device": a.device,
        "total_s": round(time.time() - t0, 1),
        "rows": results,
    }
    print("=" * 70)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    if a.out:
        a.out.write_text(json.dumps(summary, indent=2))
        print(f"wrote {a.out}")

if __name__ == "__main__":
    main()
