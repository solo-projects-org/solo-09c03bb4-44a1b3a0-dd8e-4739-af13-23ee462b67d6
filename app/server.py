"""Flask web application for correcting stereo track swaps between blocks."""

from __future__ import annotations

import os
from pathlib import Path
import re
import threading
import uuid

from flask import Flask, Response, jsonify, render_template, request

from .audio import (
    BlockSet,
    build_block_set,
    encode_wav_pcm16,
    load_directory,
    mix_tracks,
)
from .solver import EdgeCost, compute_edges, solve_global_orders

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLES_DIR = BASE_DIR / "samples"
MOUNTED_DIR = Path(os.environ.get("AUDIO_DIR", "/data/numbered"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_BYTES", 200 * 1024 * 1024))

JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
MAX_JOBS = max(1, int(os.environ.get("MAX_JOBS", "20")))


def _pair_dicts(edges: list[EdgeCost], orders: list[int]) -> list[dict]:
    pairs = []
    for edge in edges:
        candidate_uses_same = orders[edge.i] == orders[edge.j]
        pairs.append(
            {
                "i": edge.i,
                "j": edge.j,
                "gap": edge.gap,
                "overlap": edge.overlap,
                "same_cost": edge.same_order,
                "opposite_cost": edge.opposite_order,
                "candidate_relation": "same" if candidate_uses_same else "opposite",
                "candidate_cost": edge.same_order if candidate_uses_same else edge.opposite_order,
            }
        )
    return pairs


def _resolve_job(job: dict, raw_overrides: list[object] | None) -> dict:
    block_set: BlockSet = job["block_set"]
    if raw_overrides is None:
        overrides = [None] * block_set.n
    else:
        overrides = raw_overrides

    result = solve_global_orders(block_set.n, job["edges"], overrides)

    # Normalize the stored manual controls.  The solver has already validated.
    normalized_overrides: list[int | None] = []
    for i in range(block_set.n):
        value = result.possible_orders[i]
        # A manually fixed block has exactly one possible order.  Distinguish
        # manual from automatic-unique using raw_overrides below.
        if i == 0:
            normalized_overrides.append(0)
        elif raw_overrides is not None and raw_overrides[i] not in (None, "auto"):
            normalized_overrides.append(int(value[0]))
        else:
            normalized_overrides.append(None)

    job["overrides"] = normalized_overrides
    job["result"] = result
    job["revision"] = int(job.get("revision", 0)) + 1

    if result.all_determined:
        mixed, mix_info = mix_tracks(block_set.blocks, result.orders, hop=block_set.hop)
        job["mixed"] = mixed
        job["mix_info"] = mix_info
        job["track_wavs"] = [
            encode_wav_pcm16(mixed[:, 0], block_set.sample_rate),
            encode_wav_pcm16(mixed[:, 1], block_set.sample_rate),
        ]
    else:
        job["mixed"] = None
        job["mix_info"] = None
        job["track_wavs"] = None

    return _job_state(job, include_pairs=True)


def _job_state(job: dict, include_pairs: bool = True) -> dict:
    block_set: BlockSet = job["block_set"]
    result = job["result"]
    job_id = job["id"]
    revision = job["revision"]

    track_urls: list[str] = []
    if result.all_determined and job.get("track_wavs") is not None:
        track_urls = [
            f"/api/jobs/{job_id}/track/0.wav?rev={revision}",
            f"/api/jobs/{job_id}/track/1.wav?rev={revision}",
        ]

    state = {
        "job_id": job_id,
        "dataset": job.get("dataset"),
        "source_label": job.get("source_label"),
        "n_blocks": block_set.n,
        "sample_rate": block_set.sample_rate,
        "block_length": block_set.block_length,
        "hop": block_set.hop,
        "total_samples": block_set.total_samples,
        "duration_seconds": block_set.duration_seconds,
        "numbers": block_set.numbers,
        "names": block_set.names,
        "overrides": [None if x is None else int(x) for x in job.get("overrides", [])],
        "audio_available": result.all_determined and job.get("track_wavs") is not None,
        "track_urls": track_urls,
        "block_urls": [
            f"/api/jobs/{job_id}/block/{i}.wav?rev={revision}" for i in range(block_set.n)
        ],
        "revision": revision,
    }
    state.update(result.public_dict())
    if include_pairs:
        state["pairs"] = _pair_dicts(job["edges"], result.orders)
    if job.get("mix_info") is not None:
        state["mix_info"] = job["mix_info"]
    return state


def _create_job(block_set: BlockSet, dataset: str, source_label: str) -> str:
    # Compute pair costs once; recalculation only reruns the tiny DP.
    edges, hop = compute_edges(block_set.blocks, hop=block_set.hop)
    if hop != block_set.hop:
        block_set.hop = hop

    job_id = uuid.uuid4().hex
    job = {
        "id": job_id,
        "block_set": block_set,
        "edges": edges,
        "dataset": dataset,
        "source_label": source_label,
        "overrides": [None] * block_set.n,
        "result": None,
        "revision": 0,
        "track_wavs": None,
        "mixed": None,
        "mix_info": None,
    }
    _resolve_job(job, [None] * block_set.n)
    with JOBS_LOCK:
        JOBS[job_id] = job
        while len(JOBS) > MAX_JOBS:
            JOBS.pop(next(iter(JOBS)))
    return job_id


def _get_job(job_id: str) -> dict | None:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id or ""):
        return None
    return JOBS.get(job_id)


def available_datasets() -> list[dict]:
    datasets: list[dict] = []
    if SAMPLES_DIR.is_dir():
        for child in sorted(SAMPLES_DIR.iterdir(), key=lambda p: p.name):
            has_wav = child.is_dir() and any(
                p.is_file() and p.suffix.lower() == ".wav" for p in child.iterdir()
            )
            if has_wav:
                datasets.append(
                    {
                        "name": child.name,
                        "label": f"内置样例：{child.name}",
                        "type": "sample",
                    }
                )
    if MOUNTED_DIR.is_dir() and any(
        p.is_file() and p.suffix.lower() == ".wav" for p in MOUNTED_DIR.iterdir()
    ):
        datasets.append(
            {
                "name": "mounted",
                "label": f"挂载编号目录：{MOUNTED_DIR}",
                "type": "mounted",
            }
        )
    return datasets


def _dataset_path(name: str) -> tuple[Path, str]:
    if name == "mounted":
        if not MOUNTED_DIR.is_dir():
            raise FileNotFoundError(f"挂载目录不存在: {MOUNTED_DIR}")
        return MOUNTED_DIR, "挂载编号 WAV 目录"

    if not re.fullmatch(r"[A-Za-z0-9_-]+", name or ""):
        raise ValueError("样例名只能包含字母、数字、下划线和连字符")
    root = SAMPLES_DIR.resolve()
    path = (root / name).resolve()
    if root not in path.parents or not path.is_dir():
        raise FileNotFoundError(f"样例不存在: {name}")
    return path, f"内置样例 {name}"


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.get("/healthz")
def healthz() -> Response:
    return jsonify({"ok": True})


@app.get("/api/datasets")
def api_datasets() -> Response:
    return jsonify({"datasets": available_datasets(), "audio_dir": str(MOUNTED_DIR)})


@app.post("/api/jobs/from-dataset")
def api_from_dataset() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True) or {}
    name = str(payload.get("name") or "demo")
    try:
        path, label = _dataset_path(name)
        block_set = load_directory(path)
        job_id = _create_job(block_set, dataset=name, source_label=label)
        job = _get_job(job_id)
        assert job is not None
        return jsonify(_job_state(job)), 201
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # Defensive API boundary.
        return jsonify({"error": f"载入样例失败: {exc}"}), 500


@app.post("/api/jobs/from-directory")
def api_from_directory() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True) or {}
    directory = str(payload.get("path") or os.environ.get("AUDIO_DIR") or "").strip()
    if not directory:
        return jsonify({"error": "请提供包含编号 WAV 的服务器目录路径"}), 400

    try:
        path = Path(directory).expanduser().resolve()
        block_set = load_directory(path)
        job_id = _create_job(block_set, dataset="directory", source_label=str(path))
        job = _get_job(job_id)
        assert job is not None
        return jsonify(_job_state(job)), 201
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"载入目录失败: {exc}"}), 500


@app.post("/api/jobs/upload")
def api_upload() -> tuple[Response, int] | Response:
    files = request.files.getlist("wavs")
    if not files:
        files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "请选择至少一个带编号的双声道 PCM WAV 文件"}), 400

    items: list[tuple[str, bytes]] = []
    try:
        for file_storage in files:
            filename = file_storage.filename or ""
            if not filename:
                raise ValueError("存在没有文件名的上传内容")
            items.append((filename, file_storage.read()))
        block_set = build_block_set(items)
        job_id = _create_job(block_set, dataset="upload", source_label="网页上传")
        job = _get_job(job_id)
        assert job is not None
        return jsonify(_job_state(job)), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"读取上传 WAV 失败: {exc}"}), 500


@app.get("/api/jobs/<job_id>")
def api_job(job_id: str) -> tuple[Response, int] | Response:
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "任务不存在或服务已重启，请重新载入"}), 404
    return jsonify(_job_state(job))


@app.post("/api/jobs/<job_id>/resolve")
def api_resolve(job_id: str) -> tuple[Response, int] | Response:
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "任务不存在或服务已重启，请重新载入"}), 404

    payload = request.get_json(silent=True) or {}
    overrides = payload.get("overrides")
    if overrides is None:
        overrides = payload.get("orders")
    if not isinstance(overrides, list):
        return jsonify({"error": "请求必须包含 overrides 数组"}), 400
    if len(overrides) != job["block_set"].n:
        return (
            jsonify({"error": f"overrides 长度应为 {job['block_set'].n}"}),
            400,
        )

    try:
        with JOBS_LOCK:
            state = _resolve_job(job, overrides)
        return jsonify(state)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/jobs/<job_id>/block/<int:index>.wav")
def api_block_wav(job_id: str, index: int) -> Response | tuple[Response, int]:
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "任务不存在"}), 404
    block_set: BlockSet = job["block_set"]
    if not 0 <= index < block_set.n:
        return jsonify({"error": "块编号越界"}), 404
    wav_bytes = encode_wav_pcm16(block_set.blocks[index], block_set.sample_rate)
    return Response(wav_bytes, mimetype="audio/wav", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/<job_id>/track/<int:track>.wav")
def api_track_wav(job_id: str, track: int) -> Response | tuple[Response, int]:
    job = _get_job(job_id)
    if job is None:
        return jsonify({"error": "任务不存在"}), 404
    if track not in (0, 1):
        return jsonify({"error": "只存在声轨 0 和 1"}), 404

    result = job.get("result")
    wav_tracks = job.get("track_wavs")
    if result is None or not result.all_determined or wav_tracks is None:
        return (
            jsonify(
                {
                    "error": "仍有块的轨序在并列最优解中不唯一；全部确定后才生成试听音轨",
                    "ambiguous_indices": result.ambiguous_indices if result else [],
                }
            ),
            409,
        )

    return Response(
        wav_tracks[track],
        mimetype="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, threaded=True, debug=False)
