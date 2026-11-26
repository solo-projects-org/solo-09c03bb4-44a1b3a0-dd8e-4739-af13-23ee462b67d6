把你自己的编号双声道 PCM WAV 放到这个目录，例如：

    block_000.wav
    block_001.wav
    block_002.wav

要求：

- 文件名中必须有整数编号，系统按编号排序；
- 所有 WAV 等长、采样率相同；
- 均为未压缩双声道 PCM WAV；
- 块长的三分之一为合成步长（非 3 的倍数时向下取整）。

执行 `docker compose up --build` 后，在网页中点击“载入挂载编号目录”。
该目录在容器内为 `/data/numbered`，以只读方式挂载。
