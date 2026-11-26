/* Global state and rendering for the block-order correction UI. */

let currentJob = null;
let draftOverrides = [];
let resolveSequence = 0;

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function orderLabel(order) {
  return Number(order) === 0 ? "保持" : "交换";
}

function formatDuration(seconds) {
  return `${Number(seconds).toFixed(2)} 秒`;
}

function formatInteger(value) {
  return Number(value).toLocaleString("zh-CN");
}

function formatCost(value) {
  const number = Number(value || 0);
  if (number !== 0 && (Math.abs(number) >= 1e7 || Math.abs(number) < 1e-4)) {
    return number.toExponential(4);
  }
  return number.toLocaleString("zh-CN", { maximumFractionDigits: 3 });
}

function showError(message) {
  const box = $("formError");
  if (!message) {
    box.hidden = true;
    box.textContent = "";
    return;
  }
  box.hidden = false;
  box.textContent = message;
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    throw new Error(payload?.error || `请求失败：HTTP ${response.status}`);
  }
  return payload;
}

function setButtonsBusy(busy) {
  document.querySelectorAll("button").forEach((button) => {
    if (button.id === "recalculateButton" && busy) {
      button.disabled = true;
      button.textContent = "重算中…";
    } else if (button.id === "recalculateButton") {
      button.disabled = false;
      button.textContent = "按当前人工指定重算";
    }
  });
}

async function loadDatasets() {
  try {
    const payload = await fetchJson("/api/datasets");
    const list = $("datasetList");
    list.innerHTML = "";
    (payload.datasets || []).forEach((dataset) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button";
      button.textContent = dataset.label;
      button.addEventListener("click", () => loadDataset(dataset.name));
      list.appendChild(button);
    });
  } catch (error) {
    $("healthBadge").textContent = "服务异常";
    $("healthBadge").className = "hero-badge bad";
    showError(error.message);
  }
}

async function loadDataset(name) {
  showError("");
  setButtonsBusy(true);
  try {
    const state = await fetchJson("/api/jobs/from-dataset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    acceptState(state);
  } catch (error) {
    showError(error.message);
  } finally {
    setButtonsBusy(false);
  }
}

async function loadDirectory(path) {
  showError("");
  setButtonsBusy(true);
  try {
    const state = await fetchJson("/api/jobs/from-directory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    acceptState(state);
  } catch (error) {
    showError(error.message);
  } finally {
    setButtonsBusy(false);
  }
}

async function uploadWavs(form) {
  showError("");
  setButtonsBusy(true);
  try {
    const formData = new FormData(form);
    const state = await fetchJson("/api/jobs/upload", {
      method: "POST",
      body: formData,
    });
    acceptState(state);
    form.reset();
  } catch (error) {
    showError(error.message);
  } finally {
    setButtonsBusy(false);
  }
}

function acceptState(state) {
  currentJob = state;
  draftOverrides = (state.overrides || []).map((value, index) => {
    if (index === 0) return "0";
    return value === null || value === undefined ? "auto" : String(value);
  });
  render();
}

async function resolveOrders() {
  if (!currentJob) return;
  showError("");
  const sequence = ++resolveSequence;
  setButtonsBusy(true);
  try {
    const overrides = draftOverrides.map((value, index) => {
      if (index === 0) return 0;
      return value === "auto" ? null : Number(value);
    });
    const state = await fetchJson(`/api/jobs/${currentJob.job_id}/resolve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ overrides }),
    });
    if (sequence === resolveSequence) acceptState(state);
  } catch (error) {
    showError(error.message);
  } finally {
    if (sequence === resolveSequence) setButtonsBusy(false);
  }
}

function renderMetrics(state) {
  const pending = state.ambiguous_indices?.length || 0;
  const metrics = [
    ["块数", formatInteger(state.n_blocks)],
    ["采样率", `${formatInteger(state.sample_rate)} Hz`],
    ["块长 / 步长", `${formatInteger(state.block_length)} / ${formatInteger(state.hop)} 样点`],
    ["合成总时长", formatDuration(state.duration_seconds)],
    ["全局最小误差", formatCost(state.cost)],
    ["相交块对", `${formatInteger(state.edge_count)} 对`],
    ["DP 耗时", `${Number(state.elapsed_ms).toFixed(2)} ms`],
    ["待定轨序块", pending ? `${pending} 块` : "0 块（全确定）"],
  ];

  $("metrics").innerHTML = metrics
    .map(
      ([label, value]) => `
      <div class="metric">
        <span class="label">${escapeHtml(label)}</span>
        <span class="value" title="${escapeHtml(label === "全局最小误差" ? state.cost : value)}">${value}</span>
      </div>`,
    )
    .join("");
}

function renderAudio(state) {
  const panel = $("audioPanel");
  panel.hidden = false;

  if (!state.audio_available) {
    const indices = (state.ambiguous_indices || []).map((i) => `#${i}`).join("、");
    panel.className = "panel audio-panel locked";
    panel.innerHTML = `
      <h2>只有轨序全确定后才生成试听音轨</h2>
      <div class="lock-message">
        <span class="lock-icon" aria-hidden="true">🔒</span>
        <div>
          当前全局最优解存在并列情况，不唯一的块为 <strong>${escapeHtml(indices || "未知")}</strong>。
          请在下方把这些块（或任意首块以外的块）指定为“保持”或“交换”，系统将按人工约束重算。
          后端试听接口此刻会返回 <code>409 Conflict</code>，不会生成音轨。
        </div>
      </div>`;
    return;
  }

  const weightError = state.mix_info?.weight_sum_error;
  const weightText =
    weightError === undefined || weightError === null
      ? ""
      : `权重和校验最大误差：${Number(weightError).toExponential(2)}`;

  panel.className = "panel audio-panel ready";
  panel.innerHTML = `
    <h2>两条当前试听音轨</h2>
    <p class="hint">${escapeHtml(weightText)}。重叠区线性淡入淡出，并已按样点归一化。</p>
    <div class="audio-grid">
      ${[0, 1]
        .map(
          (track) => `
        <div class="track-card">
          <h3>声轨 ${track === 0 ? "A" : "B"}</h3>
          <audio controls preload="metadata" src="${escapeHtml(state.track_urls[track])}"></audio>
          <a href="${escapeHtml(state.track_urls[track])}" download="track_${track === 0 ? "A" : "B"}.wav">下载 WAV</a>
        </div>`,
        )
        .join("")}
    </div>`;
}

function renderBlocks(state) {
  const panel = $("blocksPanel");
  panel.hidden = false;
  const grid = $("blockGrid");

  grid.innerHTML = Array.from({ length: state.n_blocks }, (_, i) => {
    const unique = Boolean(state.unique[i]);
    const manual = state.overrides[i] !== null && state.overrides[i] !== undefined;
    const candidate = state.orders[i];
    const possibilities = state.possible_orders[i] || [candidate];
    const number = state.numbers?.[i];
    const filename = state.names?.[i] || `block_${i}.wav`;
    const selectValue = draftOverrides[i] ?? "auto";
    const cardClass = `block-card ${unique ? "unique" : "ambiguous"} ${manual ? "manual" : ""}`;

    const options =
      i === 0
        ? `<select disabled aria-label="首块为基准">
             <option value="0" selected>基准：保持 ch0/ch1</option>
           </select>`
        : `<select data-block-index="${i}" aria-label="指定块 ${i} 的轨序">
             <option value="auto" ${selectValue === "auto" ? "selected" : ""}>自动（全局求解）</option>
             <option value="0" ${selectValue === "0" ? "selected" : ""}>保持：本地 ch0→A</option>
             <option value="1" ${selectValue === "1" ? "selected" : ""}>交换：本地 ch1→A</option>
           </select>`;

    return `
      <article class="${cardClass}">
        <div class="block-title">
          <h3>块 #${i} · ${escapeHtml(orderLabel(candidate))}</h3>
          <span class="block-number">文件编号 ${number === undefined ? "?" : escapeHtml(number)}</span>
        </div>
        <p class="filename" title="${escapeHtml(filename)}">${escapeHtml(filename)}</p>
        <audio controls preload="none" src="${escapeHtml(state.block_urls[i])}"></audio>
        <div class="order-line">
          <span class="badge ${candidate === 0 ? "keep" : "swap"}">候选：${escapeHtml(orderLabel(candidate))}</span>
          ${
            unique
              ? '<span class="badge unique">轨序唯一</span>'
              : `<span class="badge ambiguous">并列：${possibilities.map(orderLabel).join(" / ")}</span>`
          }
          ${manual ? '<span class="badge manual">人工约束</span>' : ""}
        </div>
        <label class="select-label">
          人工轨序
          ${options}
        </label>
        ${i === 0 ? '<p class="first-note">首块是参考轨序，固定为“保持”，不能在此修改。</p>' : ""}
      </article>`;
  }).join("");

  grid.querySelectorAll("select[data-block-index]").forEach((select) => {
    select.addEventListener("change", (event) => {
      const index = Number(event.target.dataset.blockIndex);
      draftOverrides[index] = event.target.value;
      resolveOrders();
    });
  });
}

function renderPairs(state) {
  $("pairsPanel").hidden = false;
  const body = $("pairsBody");
  body.innerHTML = (state.pairs || [])
    .map((pair) => {
      const chosenClass = pair.candidate_relation;
      const chosenText = pair.candidate_relation === "same" ? "采用同序" : "采用反序";
      return `
        <tr>
          <td>#${pair.i} ↔ #${pair.j}</td>
          <td>${pair.gap}</td>
          <td>${formatInteger(pair.overlap)}</td>
          <td title="${pair.same_cost}">${formatCost(pair.same_cost)}</td>
          <td title="${pair.opposite_cost}">${formatCost(pair.opposite_cost)}</td>
          <td><span class="badge ${chosenClass === "same" ? "keep" : "swap"}">${chosenText}</span></td>
        </tr>`;
    })
    .join("");
}

function render() {
  if (!currentJob) return;
  const state = currentJob;
  $("summaryPanel").hidden = false;
  renderMetrics(state);
  renderAudio(state);
  renderBlocks(state);
  renderPairs(state);
}

document.addEventListener("DOMContentLoaded", async () => {
  $("uploadForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const input = $("wavFiles");
    if (!input.files || input.files.length === 0) {
      showError("请先选择至少一个 WAV 文件");
      return;
    }
    uploadWavs(event.target);
  });

  $("directoryForm").addEventListener("submit", (event) => {
    event.preventDefault();
    const path = $("directoryPath").value.trim();
    if (!path) {
      showError("请输入服务器上的 WAV 目录");
      return;
    }
    loadDirectory(path);
  });

  $("recalculateButton").addEventListener("click", resolveOrders);

  document.querySelectorAll("[data-dataset]").forEach((button) => {
    button.addEventListener("click", () => loadDataset(button.dataset.dataset));
  });

  try {
    const health = await fetchJson("/healthz");
    const badge = $("healthBadge");
    if (health.ok) {
      badge.textContent = "Flask 服务在线";
      badge.className = "hero-badge ok";
    }
  } catch {
    const badge = $("healthBadge");
    badge.textContent = "服务异常";
    badge.className = "hero-badge bad";
  }

  await loadDatasets();
  const params = new URLSearchParams(window.location.search);
  const serverDirectory = params.get("dir");
  const datasetName = params.get("dataset");
  if (serverDirectory) {
    $("directoryPath").value = serverDirectory;
    await loadDirectory(serverDirectory);
  } else if (datasetName) {
    await loadDataset(datasetName);
  } else {
    await loadDataset("demo");
  }
});
