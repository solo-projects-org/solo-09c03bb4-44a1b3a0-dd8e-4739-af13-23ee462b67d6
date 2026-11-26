"""Generate small, audible numbered stereo WAV samples for the web demo.

Run from the repository root:
    python scripts/generate_samples.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.audio import encode_wav_pcm16  # noqa: E402

SAMPLE_RATE = 16_000
HOP = 8_000
BLOCK_LENGTH = 3 * HOP


def speech_like_voice(
    total_samples: int,
    fundamental: float,
    syllable_hz: float,
    seed: int,
    phase: float = 0.0,
) -> np.ndarray:
    """Create a harmonic, syllable-modulated signal that resembles speech."""

    rng = np.random.default_rng(seed)
    t = np.arange(total_samples, dtype=np.float64) / SAMPLE_RATE

    vibrato = 1.0 + 0.006 * np.sin(2.0 * np.pi * 5.2 * t + phase)
    phase_fundamental = 2.0 * np.pi * fundamental * np.cumsum(vibrato) / SAMPLE_RATE

    signal = np.zeros(total_samples, dtype=np.float64)
    for harmonic, amplitude in ((1, 1.0), (2, 0.48), (3, 0.30), (4, 0.18), (6, 0.10), (8, 0.06)):
        signal += amplitude * np.sin(harmonic * phase_fundamental + harmonic * phase * 0.3)

    # Pulsed syllable envelope plus a slower phrase shape.  The floor keeps
    # overlaps informative even during nominal closure portions.
    syllable_wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * syllable_hz * t + phase)
    syllables = 0.18 + 0.82 * np.power(np.clip(syllable_wave, 0.0, 1.0), 0.65)
    phrase = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.43 * t + phase * 1.7)
    breath = 1.0 + 0.025 * rng.standard_normal(total_samples)
    signal *= syllables * phrase * breath

    # A simple formant-ish resonance by emphasizing a shifted harmonic region.
    formant = np.sin(2.0 * np.pi * (fundamental * 5.0) * t + phase) * 0.08
    signal += formant * syllables

    peak = float(np.max(np.abs(signal))) or 1.0
    return 0.62 * signal / peak


def write_block(path: Path, left_source: np.ndarray, right_source: np.ndarray, swap: bool) -> None:
    left = left_source.astype(np.float64, copy=False)
    right = right_source.astype(np.float64, copy=False)
    stereo = np.stack([right, left], axis=1) if swap else np.stack([left, right], axis=1)
    path.write_bytes(encode_wav_pcm16(stereo, SAMPLE_RATE))


def generate_clear_demo() -> None:
    n_blocks = 8
    total_samples = (n_blocks - 1) * HOP + BLOCK_LENGTH
    speaker_a = speech_like_voice(total_samples, 128.0, 3.6, seed=101, phase=0.4)
    speaker_b = speech_like_voice(total_samples, 205.0, 4.4, seed=202, phase=2.1)

    # First block remains the reference.  The solver should recover exactly.
    swaps = [0, 0, 1, 1, 0, 1, 0, 0]
    out_dir = ROOT / "samples" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.wav"):
        old.unlink()

    for i, swap in enumerate(swaps):
        start = i * HOP
        end = start + BLOCK_LENGTH
        write_block(out_dir / f"block_{i:03d}.wav", speaker_a[start:end], speaker_b[start:end], bool(swap))

    (out_dir / "KNOWN_ORDERS.txt").write_text(
        "Known reference orders (0=keep, 1=swap):\n" + ", ".join(map(str, swaps)) + "\n",
        encoding="utf-8",
    )


def generate_tie_demo() -> None:
    n_blocks = 6
    total_samples = (n_blocks - 1) * HOP + BLOCK_LENGTH
    speaker_a = speech_like_voice(total_samples, 145.0, 3.9, seed=303, phase=1.2)
    speaker_b = speech_like_voice(total_samples, 232.0, 4.8, seed=404, phase=2.8)

    # Block 3 collapses to identical dual-mono channels.  Same/opposite
    # costs involving it are exactly tied, so its order is not unique until
    # the editor chooses it.
    swaps = [0, 1, 0, 0, 1, 0]
    ambiguous_block = 3
    out_dir = ROOT / "samples" / "tie-ambiguous"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.wav"):
        old.unlink()

    for i, swap in enumerate(swaps):
        start = i * HOP
        end = start + BLOCK_LENGTH
        if i == ambiguous_block:
            mono = 0.5 * (speaker_a[start:end] + speaker_b[start:end])
            left = right = mono
            swap = False
        else:
            left = speaker_a[start:end]
            right = speaker_b[start:end]
        write_block(out_dir / f"block_{i:03d}.wav", left, right, bool(swap))

    (out_dir / "KNOWN_ORDERS.txt").write_text(
        "All blocks except block 3 are unique. Block 3 is dual-mono and intentionally ambiguous.\n"
        "Known orders for other blocks (0=keep, 1=swap):\n"
        + ", ".join(map(str, swaps))
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    generate_clear_demo()
    generate_tie_demo()
    print("Generated samples in", ROOT / "samples")


if __name__ == "__main__":
    main()
