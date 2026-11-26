# 双人播客分块轨序校正台

用 Flask + NumPy 实现的网页工具：按编号载入一组等长、同采样率的双声道 PCM WAV（每个 WAV 是语音分离模型输出的一个块），自动校正块间互换的声道顺序。

## 已实现功能

- **按编号载入**
  - 网页多选上传编号 WAV，按文件名中的整数排序；
  - 从服务器目录按编号载入；
  - Docker Compose 自动挂载 `./audio-data` 到 `/data/numbered`；
  - 内置两个可直接试听/验证的样例：`demo`（轨序唯一）和 `tie-ambiguous`（并列最优，需要人工指定一个块）。
- **严格校验**：必须是双声道未压缩 PCM WAV；采样率、块长、编号一致性都会检查并在页面显示中文错误。
- **全局轨序求解**
  - 步长 `H = floor(L / 3)`，块 `i` 放在时间线 `iH`；
  - 计算每对正相交块在重叠样点上的两轨平方差；
  - 用有界状态动态规划求全局最小误差，而不是逐块贪心；
  - 当 `L = 3H` 时每块只与间隔 1、2 的块相交，边数约为 `2n - 3`，DP 每层最多 4 个状态，DP 开销为 `O(n)`。
- **并列最优识别**：前向 DP + 后向 DP 找出所有处于最优路径上的轨序；若一个块在不同的全局最优解中可为“保持”也可为“交换”，页面标记为“轨序不唯一/待定”。
- **人工约束与重算**：除首块作为基准固定为“保持”外，任意块都可选择“自动 / 保持 / 交换”，修改后立即带约束重算。
- **音轨生成门禁**：只要还有一个块的轨序不唯一，页面不出现试听播放器，`GET /api/jobs/<id>/track/<0|1>.wav` 直接返回 `409 Conflict`；全部确定后服务端才合成并缓存两条 PCM16 WAV 试听轨。
- **淡入淡出与权重归一化**：重叠区使用线性边缘淡入淡出窗，再按每个输出样点的原始权重和归一化，因此同一样点所有贡献块的混合权重之和为 1（实测浮点误差约 `2.2e-16`）。
- **网页可核对**：显示总误差、块数、块长/步长、时长、相交块对数、DP 耗时、每个块的原始 WAV 播放器、候选轨序、唯一性/人工标记，以及每对相交块的同序/反序误差表。

## 误差定义

设块 `i` 的双声道采样为 `x_i[p, c]`，轨序 `s_i ∈ {0,1}` 中 `0` 表示保持、`1` 表示交换。

若块 `i,j` 的编号间隔为 `g = j-i` 且 `gH < L`，重叠长度为：

```text
M = L - gH
```

块 `i` 使用尾部区间 `[gH, L)`，块 `j` 使用头部区间 `[0, M)`。

两种相对关系的代价为：

```text
C_same(i,j) = Σ ((x_i0 - x_j0)^2 + (x_i1 - x_j1)^2)
C_opposite(i,j) = Σ ((x_i0 - x_j1)^2 + (x_i1 - x_j0)^2)
```

若 `s_i = s_j` 使用 `C_same`，否则使用 `C_opposite`。总误差是所有相交块对的代价之和。

## 线性求解与并列判定

`H ≈ L/3` 时最大编号间隔是常数（整除三时为 2；很短或有余数时最多也是小常数）。DP 状态只保留最近 `G` 个轨序：

```text
state = (s_(i-G+1), ..., s_i)
```

每层状态数不超过 `2^G`，每个状态只尝试 `s_(i+1)=0/1`，所以块数增长时 DP 时间和状态数均为线性。重叠代价计算的采样量为 `O(nL)`；固定块长时同样随块数线性增长。

并列识别不是把每个块分别强制后重跑 `n` 次 DP，而是：

1. 前向 DP 得到每个状态的最小前缀代价；
2. 后向 DP 得到每个状态的最小后缀代价；
3. 若 `prefix(state) + suffix(state) == 全局最优代价`，该状态位于某条全局最优路径上；
4. 同一层的最优状态末位同时出现 `0` 和 `1`，则该块轨序不唯一。

测试中还用 `2^n` 枚举暴力解对 80 组随机构图验证了最优值和并列集合。

## 混合权重

块内位置 `p` 到最近端点的距离为 `d_p = min(p, L-1-p)`，原始线性窗为：

```text
w(p) = min(1, (d_p + 1) / H)
```

输出样点 `t` 上，对所有覆盖 `t` 的块累加 `w_i(t)` 得到 `S(t)`，实际权重为：

```text
w_i_hat(t) = w_i(t) / S(t)
```

所以：

```text
Σ_i w_i_hat(t) = 1
```

这也保证路由后的 `[-1,1]` 采样不会因重叠相加而产生总体增益或削波。

## Docker Compose 启动

```bash
docker compose up --build
```

打开：

```text
http://localhost:8000
```

如宿主机 8000 端口被占用，可用 `WEB_PORT=8010 docker compose up --build` 改到 `8010`。

进入页面后会自动载入 `demo` 样例并显示两条试听音轨。第二个内置样例 `tie-ambiguous` 会演示并列最优和人工指定后的解锁过程。

使用自己的 WAV：

1. 把编号 WAV 放入 `./audio-data/`；
2. 启动 Compose；
3. 在“从服务器目录按编号载入”中使用默认路径 `/data/numbered`，或直接点击下方出现的挂载目录按钮。

也可以不使用挂载，直接在网页中多选上传。

## 本地开发运行

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

# 仓库中已经生成样例；修改生成脚本后可重新生成
python scripts/generate_samples.py

PORT=8000 python -m app.server
# 或：PORT=8000 python wsgi.py
```

## 主要 HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 健康检查 |
| `GET` | `/api/datasets` | 列出内置样例和存在的挂载目录 |
| `POST` | `/api/jobs/from-dataset` | JSON：`{"name":"demo"}` |
| `POST` | `/api/jobs/from-directory` | JSON：`{"path":"/data/numbered"}` |
| `POST` | `/api/jobs/upload` | `multipart/form-data`，字段名 `wavs` 或 `files` |
| `POST` | `/api/jobs/<id>/resolve` | JSON：`{"overrides":[0,null,1,...]}` |
| `GET` | `/api/jobs/<id>/block/<i>.wav` | 编码后的原始双声道块 |
| `GET` | `/api/jobs/<id>/track/<0|1>.wav` | 全确定后生成的单声道试听轨；否则 `409` |

任务状态保存在单个 Flask/Gunicorn 进程的内存中；Compose 中 Gunicorn 固定为 1 个 worker。服务重启后需要重新载入/上传。

## 自测结果

已执行：

```bash
PYTHONPATH=/tmp/pylibs:/workspace python3 -m unittest discover -s /workspace/tests
node --check /workspace/app/static/app.js
python3 scripts/benchmark_linear.py
```

结果：

- `15` 个自动化测试全部通过；
- 覆盖样例恢复、并列识别、人工约束、首块保护、权重和、WAV 读写、上传/目录 API、音轨 `409` 门禁；
- 80 组随机 DP 与暴力枚举的最优值/并列集合一致；
- `demo` 样例恢复轨序 `[0,0,1,1,0,1,0,0]`，总误差为 `0`；
- `tie-ambiguous` 准确标出块 `3` 不唯一，人工选择后接口从 `409` 变为 `200`；
- 实测混合权重和最大误差约 `2.22e-16`；
- 真实启动 Flask 后用 HTTP 验证了健康检查、样例载入、WAV 下载和锁定接口；
- 基准中边数随块数近似 `2n-3`：例如 `n=800` 时 `1597` 对，`n=1600` 时 `3197` 对。

## 目录结构

```text
app/
  audio.py          # PCM WAV 读取、编号排序、淡入淡出与权重归一化
  solver.py         # 平方差代价、线性 DP、前向/后向并列判定
  server.py         # Flask 路由和内存任务
  templates/        # 网页
  static/           # 原生 JS/CSS，无外部前端依赖
samples/
  demo/             # 轨序唯一的可试听样例
  tie-ambiguous/    # 双单声道块导致并列最优的样例
scripts/
  generate_samples.py
  benchmark_linear.py
tests/
Dockerfile
docker-compose.yml
```

## 限制

- 为避免多 worker 内存状态不一致，Compose 使用 1 个 Gunicorn worker + 多线程；适合剪辑师本地/单机工具，不是多实例无状态云部署。
- 上传任务保存在内存中，服务重启后失效；内置样例不受影响。
- WAV 读取支持常见 8/16/24/32-bit 整数 PCM；输出统一为浏览器兼容性最好的 PCM16。不支持压缩格式或浮点 WAV。
- 块长不能被 3 整除时，步长取 `floor(L/3)`，样例块长均为 3 的倍数。
- 内置音频是用 NumPy 合成的语音风格谐波/音节包络信号，不是真人录音；但双说话人音高、节奏不同，且确实可听、可验证交换恢复。
