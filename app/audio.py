"""PCM WAV loading, numbered-file ordering, and weight-normalized mixing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import io
import os
from pathlib import Path
import re
import wave

import numpy as np

from .solver import default_hop


@dataclass
class BlockSet:
    blocks: np.ndarray  # float64, shape (n, length, 2), range [-1, 1]
    sample_rate: int
    numbers: list[int]
    names: list[str]
    hop: int

    @property
    def n(self) -> int:
        return int(self.blocks.shape[0])

    @property
    def block_length(self) -> int:
        return int(self.blocks.shape[1])

    @property
    def total_samples(self) -> int:
        if self.n == 0:
            return 0
        return (self.n - 1) * self.hop + self.block_length

    @property
    def duration_seconds(self) -> float:
        return self.total_samples / float(self.sample_rate)


def extract_number(filename: str) -> int:
    """Extract the integer index used to order a numbered WAV file."""

    stem = Path(filename).stem
    matches = re.findall(r"\d+", stem)
    if not matches:
        matches = re.findall(r"\d+", filename)
    if not matches:
        raise ValueError(f"文件名中没有编号: {filename}")
    return int(matches[0])


def _decode_pcm(raw: bytes, sample_width: int, channels: int) -> np.ndarray:
    frame_width = sample_width * channels
    if frame_width <= 0 or len(raw) % frame_width != 0:
        raise ValueError("PCM 数据长度与采样位宽/声道数不一致")

    if sample_width == 1:
        values = np.frombuffer(raw, dtype=np.uint8).astype(np.float64)
        values = (values - 128.0) / 128.0
    elif sample_width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float64)
        values /= 32768.0
    elif sample_width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        values /= 2147483648.0
    elif sample_width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        low = packed[:, 0].astype(np.int32)
        mid = packed[:, 1].astype(np.int32) << 8
        high = packed[:, 2].astype(np.int8).astype(np.int32) << 16
        values = (low | mid | high).astype(np.float64)
        values /= 8388608.0
    else:
        raise ValueError(f"暂不支持的 PCM 位宽: {sample_width * 8} bit")

    return values.reshape(-1, channels)


def read_wav(source: str | os.PathLike[str] | bytes | io.BytesIO) -> tuple[np.ndarray, int]:
    """Read a stereo PCM WAV into float64 ``(samples, 2)`` and sample rate."""

    if isinstance(source, (str, os.PathLike)):
        wav_file = wave.open(os.fspath(source), "rb")
    elif isinstance(source, bytes):
        wav_file = wave.open(io.BytesIO(source), "rb")
    else:
        wav_file = wave.open(source, "rb")

    try:
        if wav_file.getcomptype() != "NONE":
            raise ValueError("只支持未压缩 PCM WAV")
        channels = wav_file.getnchannels()
        if channels != 2:
            raise ValueError(f"必须是双声道 WAV；当前为 {channels} 声道")
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    finally:
        wav_file.close()

    samples = _decode_pcm(raw, sample_width, channels)
    if samples.shape[0] == 0:
        raise ValueError("WAV 没有采样帧")
    return samples, int(sample_rate)


def build_block_set(items: list[tuple[str, bytes | str | os.PathLike[str]]]) -> BlockSet:
    """Load ``(filename, path_or_bytes)`` items and order them by filename number."""

    numbered: list[tuple[int, str, bytes | str | os.PathLike[str]]] = []
    seen: dict[int, str] = {}
    for filename, payload in items:
        number = extract_number(filename)
        if number in seen:
            raise ValueError(f"编号 {number} 重复: {seen[number]} 与 {filename}")
        seen[number] = filename
        numbered.append((number, filename, payload))

    numbered.sort(key=lambda item: item[0])
    if not numbered:
        raise ValueError("没有找到 WAV 文件")

    arrays: list[np.ndarray] = []
    sample_rate: int | None = None
    length: int | None = None
    names: list[str] = []
    numbers: list[int] = []

    for number, filename, payload in numbered:
        samples, current_rate = read_wav(payload)
        if sample_rate is None:
            sample_rate = current_rate
        elif current_rate != sample_rate:
            raise ValueError(
                f"采样率不一致: {filename} 为 {current_rate} Hz，首块为 {sample_rate} Hz"
            )

        current_length = int(samples.shape[0])
        if length is None:
            length = current_length
        elif current_length != length:
            raise ValueError(
                f"块长度不一致: {filename} 为 {current_length} 样点，首块为 {length} 样点"
            )

        arrays.append(samples)
        names.append(Path(filename).name)
        numbers.append(number)

    assert sample_rate is not None and length is not None
    blocks = np.stack(arrays, axis=0).astype(np.float64, copy=False)
    hop = default_hop(length)
    return BlockSet(
        blocks=blocks,
        sample_rate=sample_rate,
        numbers=numbers,
        names=names,
        hop=hop,
    )


def load_directory(directory: str | os.PathLike[str]) -> BlockSet:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"目录不存在: {directory}")

    paths = sorted(
        [p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".wav"],
        key=lambda p: extract_number(p.name),
    )
    if not paths:
        raise FileNotFoundError(f"目录中没有编号 WAV 文件: {directory}")

    return build_block_set([(p.name, p) for p in paths])


def linear_fade_window(length: int, fade_samples: int) -> np.ndarray:
    """Symmetric linear fade with small positive endpoint weights.

    Positive endpoints avoid a zero-weight output sample.  After all active
    windows are normalized sample-by-sample, their weights sum to one.
    """

    if length <= 0:
        raise ValueError("length 必须为正")
    fade = max(1, int(fade_samples))
    positions = np.arange(length, dtype=np.float64)
    edge_distance = np.minimum(positions, float(length - 1) - positions)
    window = np.clip((edge_distance + 1.0) / float(fade), 0.0, 1.0)
    return window


def mix_tracks(
    blocks: np.ndarray,
    orders: list[int] | Sequence[int],
    hop: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Overlap-add routed blocks with normalized linear crossfade weights.

    The returned array has shape ``(total_samples, 2)``.  At every output
    sample, the normalized weights of all contributing block channels sum to
    one (up to floating-point rounding).
    """

    data = np.asarray(blocks, dtype=np.float64)
    if data.ndim != 3 or data.shape[2] != 2:
        raise ValueError("blocks 必须是形状 (块数, 块长, 2) 的数组")
    n, length, _ = data.shape
    if len(orders) != n:
        raise ValueError("orders 长度必须等于块数")
    order_values = [int(x) for x in orders]
    if any(x not in (0, 1) for x in order_values):
        raise ValueError("orders 只能包含 0 或 1")

    if hop is None:
        hop = default_hop(length)
    hop = int(hop)
    total_samples = 0 if n == 0 else (n - 1) * hop + length

    mixed = np.zeros((total_samples, 2), dtype=np.float64)
    raw_weight_sum = np.zeros(total_samples, dtype=np.float64)
    window = linear_fade_window(length, hop)

    for i, order in enumerate(order_values):
        start = i * hop
        end = start + length
        routed = data[i][:, [order, 1 - order]]
        weighted_window = window[:, np.newaxis]
        mixed[start:end, :] += routed * weighted_window
        raw_weight_sum[start:end] += window

    if np.any(raw_weight_sum <= 0.0):
        raise RuntimeError("合成权重和为零；淡入淡出窗实现异常")

    mixed /= raw_weight_sum[:, np.newaxis]

    # Independently accumulate normalized weights to verify sum == 1.
    normalized_weight_sum = np.zeros(total_samples, dtype=np.float64)
    for i in range(n):
        start = i * hop
        end = start + length
        normalized_weight_sum[start:end] += window / raw_weight_sum[start:end]
    weight_sum_error = float(np.max(np.abs(normalized_weight_sum - 1.0))) if total_samples else 0.0

    if not np.all(np.isfinite(mixed)):
        raise RuntimeError("合成结果包含非有限采样值")

    info = {
        "total_samples": int(total_samples),
        "hop": hop,
        "fade_samples": hop,
        "weight_sum_error": weight_sum_error,
        "min_weight_sum": float(np.min(normalized_weight_sum)) if total_samples else 1.0,
        "max_weight_sum": float(np.max(normalized_weight_sum)) if total_samples else 1.0,
    }
    return mixed, info


def encode_wav_pcm16(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono or stereo float ``[-1, 1]`` audio as browser-safe PCM16 WAV."""

    samples = np.asarray(audio, dtype=np.float64)
    if samples.ndim == 1:
        channels = 1
        samples = samples[:, np.newaxis]
    elif samples.ndim == 2 and samples.shape[1] in (1, 2):
        channels = int(samples.shape[1])
    else:
        raise ValueError("audio 必须是一维或 (样点, 1/2) 二维数组")

    samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    samples = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(samples * 32767.0).astype("<i2")

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm.tobytes())
    return buffer.getvalue()
