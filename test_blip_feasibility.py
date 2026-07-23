"""
Feasibility test for the "Mimi-encoded blip as tool-invocation cue" idea
(v5 audio-trigger token variant).

Two questions this script answers:

  1. What does a candidate "tool-being-invoked" UI sound look like in
     raw audio? (pure synthesis — listen and judge.)
  2. Can the LFM2-Audio Mimi codec round-trip the blip without
     destroying it? (codec capacity — if the round-tripped version
     sounds like the original, then a v5 dataset can use those exact
     codewords as the prefix of tool_match audio targets, and the
     audio model can learn to emit them.)

If round-trip preserves the blip, v5 training data construction is:
    audio_target[tool_match] = blip_codes + ack_audio_codes

The model learns to emit the blip-codeword prefix when a tool is
needed, the coordinator detects that codeword pattern in the audio
stream, fires the classifier, and the ack audio (which follows the
blip in the same generation) keeps playing for the user.

No model retraining is required for this test. It only verifies that
the Mimi codec can encode/decode the blip cleanly. Runs on CPU so it
doesn't compete with other GPU work.

Run:
    python tools/lfm2_tool_aware/test_blip_feasibility.py \\
        --out-dir /tmp/blip_test

Outputs per candidate:
    {name}_orig.wav        — the synthesized blip at 24kHz
    {name}_roundtrip.wav   — same blip after Mimi encode → decode
    summary.txt            — frame counts, RMS diff, peak diff
"""

from __future__ import annotations

import argparse
import logging
import sys
import wave as wavefile  # avoid name collision with local `wave` variables
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger("blip_feasibility")

SR = 24000  # LFM2-Audio operates at 24 kHz


# ── Blip synthesis ────────────────────────────────────────────────────


def _envelope(n: int, attack: float = 0.005, release: float = 0.020) -> np.ndarray:
    """Short attack/release envelope to avoid clicks at the edges."""
    env = np.ones(n)
    a = int(attack * SR)
    r = int(release * SR)
    if a > 0:
        env[:a] = np.linspace(0, 1, a)
    if r > 0:
        env[-r:] = np.linspace(1, 0, r)
    return env


def blip_tone(freq: float, dur: float, amp: float = 0.30) -> np.ndarray:
    """Single sine tone with brief envelope."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    wave = np.sin(2 * np.pi * freq * t)
    return (wave * _envelope(n) * amp).astype(np.float32)


def blip_two_tone(f1: float, f2: float, dur1: float, dur2: float,
                  amp: float = 0.30) -> np.ndarray:
    """Two-pitch 'do-do' pattern, classic UI invocation cue."""
    return np.concatenate([blip_tone(f1, dur1, amp), blip_tone(f2, dur2, amp)])


def blip_chirp(f0: float, f1: float, dur: float,
               amp: float = 0.30) -> np.ndarray:
    """Linear-frequency chirp from f0 to f1."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    inst_freq = f0 + (f1 - f0) * t / dur
    phase = 2 * np.pi * np.cumsum(inst_freq) / SR
    wave = np.sin(phase)
    return (wave * _envelope(n) * amp).astype(np.float32)


def blip_noise_click(dur: float = 0.025, amp: float = 0.20) -> np.ndarray:
    """Brief filtered noise burst — UI 'tap' feel."""
    n = int(dur * SR)
    # Bandpass-flavored noise (simple low-pass for a duller click).
    raw = np.random.RandomState(7).randn(n).astype(np.float32)
    # 2nd-order one-pole low-pass at ~3kHz
    alpha = 0.35
    out = np.zeros_like(raw)
    out[0] = raw[0]
    for i in range(1, n):
        out[i] = alpha * raw[i] + (1 - alpha) * out[i - 1]
    return (out * _envelope(n) * amp).astype(np.float32)


CANDIDATES: dict[str, np.ndarray] = {
    # Single tones — vary pitch and duration.
    "tone_600hz_50ms":  blip_tone(600, 0.050),
    "tone_880hz_30ms":  blip_tone(880, 0.030),
    "tone_440hz_80ms":  blip_tone(440, 0.080),
    # Two-pitch UI cues — classic "ding-dong" / "do-do" shape.
    "two_tone_low_high": blip_two_tone(523, 784, 0.040, 0.060),  # C5 → G5
    "two_tone_high_low": blip_two_tone(784, 523, 0.040, 0.060),  # G5 → C5
    # Chirp — fast ascending feel ("activating").
    "chirp_up_80ms":    blip_chirp(400, 1200, 0.080),
    # Noise — UI "tap".
    "noise_click_25ms": blip_noise_click(0.025),
}


# ── Mimi roundtrip ────────────────────────────────────────────────────


def load_mimi(device: str):
    from liquid_audio import LFM2AudioProcessor
    logger.info("loading processor (CPU-safe)…")
    processor = LFM2AudioProcessor.from_pretrained(
        "LiquidAI/LFM2.5-Audio-1.5B", device=device
    ).eval()
    return processor.mimi


def write_wav(path: Path, waveform: np.ndarray) -> None:
    """Write float32 [-1,1] waveform as int16 WAV at 24kHz."""
    pcm = np.clip(waveform, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wavefile.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def roundtrip_one(mimi, name: str, blip: np.ndarray) -> dict:
    """Encode + decode a single blip; return measurement dict."""
    # Mimi expects [batch, channels, samples]
    wav_t = torch.from_numpy(blip).float().unsqueeze(0).unsqueeze(0)
    wav_t = wav_t.to(next(mimi.buffers()).device)

    with torch.no_grad():
        codes = mimi.encode(wav_t)              # [1, codebooks, frames]
        decoded = mimi.decode(codes)            # [1, 1, samples_out]

    decoded_np = decoded.squeeze().detach().cpu().float().numpy()
    # Align lengths for diff (decoded may be slightly longer due to padding).
    n = min(len(blip), len(decoded_np))
    orig = blip[:n]
    rt = decoded_np[:n]

    rms_orig = float(np.sqrt(np.mean(orig ** 2)))
    rms_diff = float(np.sqrt(np.mean((orig - rt) ** 2)))
    peak_diff = float(np.max(np.abs(orig - rt)))
    snr_db = 20.0 * np.log10(rms_orig / max(rms_diff, 1e-9))

    return {
        "name":         name,
        "samples_in":   len(blip),
        "duration_ms":  1000.0 * len(blip) / SR,
        "codebooks":    int(codes.shape[1]),
        "frames":       int(codes.shape[2]),
        "frames_ms":    1000.0 * codes.shape[2] / 12.5,   # Mimi = 12.5 Hz
        "rms_orig":     rms_orig,
        "rms_diff":     rms_diff,
        "peak_diff":    peak_diff,
        "snr_db":       snr_db,
        "codes":        codes.detach().cpu().numpy(),
        "decoded":      decoded_np,
    }


# ── Driver ────────────────────────────────────────────────────────────


def run(args: argparse.Namespace) -> None:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    mimi = load_mimi(device)
    logger.info("Mimi loaded on %s", next(mimi.buffers()).device)

    summary_lines: list[str] = []
    summary_lines.append(
        f"{'name':<22s} {'dur_ms':>7s} {'frames':>7s} {'frame_ms':>9s} "
        f"{'snr_db':>7s} {'peak_diff':>10s}"
    )

    for name, blip in CANDIDATES.items():
        orig_path = out_dir / f"{name}_orig.wav"
        write_wav(orig_path, blip)

        m = roundtrip_one(mimi, name, blip)

        rt_path = out_dir / f"{name}_roundtrip.wav"
        write_wav(rt_path, m["decoded"])

        codes_path = out_dir / f"{name}_codes.npy"
        np.save(codes_path, m["codes"])

        line = (
            f"{name:<22s} {m['duration_ms']:>7.1f} {m['frames']:>7d} "
            f"{m['frames_ms']:>9.1f} {m['snr_db']:>7.1f} {m['peak_diff']:>10.4f}"
        )
        summary_lines.append(line)
        print(line)

    summary_path = out_dir / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print()
    print(f"wrote candidates + round-trips + summary to {out_dir}")
    print()
    print("Listen with:  aplay <file>.wav   (or open in any audio player)")
    print()
    print("Interpretation:")
    print("  snr_db > 15  : round-trip is faithful — Mimi handles this blip cleanly.")
    print("  snr_db 5-15  : audible degradation but recognisable.")
    print("  snr_db < 5   : Mimi smeared the blip — pick a different design.")
    print()
    print("  frames       : how many Mimi frames the blip occupies (each = 80 ms).")
    print("  A 1-2 frame blip is ideal — minimal latency overhead before ack audio.")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/blip_test"))
    ap.add_argument("--device", default="cpu",
                    help="cpu (default — avoids contending with GPU training) "
                         "or cuda:N")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
