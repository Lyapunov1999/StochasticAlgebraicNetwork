# CelebA32 · 解析联合特征函数与随机求和

先看 [中文实验报告](REPORT.md)、[原始精度汇总](runs/results.csv) 和 [固定种子网格](runs/all_fixed.png)。本项目仅在本机作研究；请遵循 [CelebA 使用条件](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)。勿发布真实图像、数据缓存或含真实邻居的网格。

## 复现

以下命令在项目根目录、Windows PowerShell、Python 3.12 和一张 CUDA GPU 上运行。默认输出目录不可已有；请在**新的复现目录**使用代码，保留现有 runs。原压缩包已解到 [original](original/)，工作区顶层两份原件均未改动。实验导入顶层 [原型](cf_random_sum_cnn.py)，不能只复制 experiment 目录。

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
. .\.venv\Scripts\Activate.ps1
python cf_random_sum_cnn.py check
New-Item -ItemType Directory -Force data, runs
curl.exe -fsSL --retry 2 -o data/celeba.zip https://www.kaggle.com/api/v1/datasets/download/jessicali9530/celeba-dataset
python -u prepare.py --origin https://www.kaggle.com/api/v1/datasets/download/jessicali9530/celeba-dataset
python prepare.py --verify
python -m experiment.check
python dcgan.py --check
python -u -m experiment.train A
python -u -m experiment.sample runs/A/best.pt runs/A/last.pt
python -u -m experiment.train B
python -u dcgan.py
python -u -m experiment.train R
python -u -m experiment.train D
python -u -m experiment.train E
python -u -m experiment.sample runs/B/last.pt runs/C/last.pt runs/D/last.pt runs/E/last.pt runs/R/last.pt
python evaluate.py --check
python -u evaluate.py reference A/best A/last B/last C/last D/last E/last R/last
python -u -m experiment.diagnostics
python -m experiment.summary
python -m experiment.replay
```

实际复用了本机 `C:\Users\peter\Documents\code\ASE-SDA\.venv\Scripts\python.exe`（不改动其包）；Clean-FID 以 `uv pip install --target .deps --no-deps clean-fid==0.1.35` 单独安装，绘图库和依赖在 .report。全新环境用上述 requirements 即可，无需这两个目录。运行环境见 [env.txt](runs/env.txt) 与 [评测配置](runs/external.json)。评测器在根目录找 NVIDIA 权重，缺失则自动下载并核对 SHA-256。官方数据也可用 `python prepare.py --source data/img_align_celeba.zip --partition data/list_eval_partition.txt` 或传入解压的图像目录，不必再下镜像。处理有审计日志，支持 --subset（本次未用）。

## 使用已有检查点

```powershell
# 独立采样，无需数据，固定预览与评测各有随机流，输出目录须未占用
python -m experiment.sample runs/A/best.pt --out runs/new_draw --seed 319 --n 1024
# 从第 7500 步继续到 10000，保存新分支，不改 A；同目录须保留 best.pt
python -m experiment.train A --resume runs/A/best.pt --out runs/A_resume
# 计划中断的短段与续跑示例；--stop 不缩短 8000 步退火
python -m experiment.train B --stop 500 --out runs/segment
python -m experiment.train B --resume runs/segment/last.pt --out runs/continued
# DCGAN：--steps 是累计终点，断点应来自未完成的训练段
python dcgan.py --steps 500 --out runs/C_segment
python dcgan.py --steps 10000 --resume runs/C_segment/last.pt --out runs/C_continued
```

- [模型](experiment/model.py) 只改连乘执行顺序；[训练器](experiment/train.py) 把解析 CF 和反传封装在 CUDA Graph，随机抽样、有限检查、裁剪和 Adam 在图外；--eager 可关掉图捕获。A/B/D/E/R 配置集中于 VARIANTS。B、D 对应原型 --extra 0（无 logit、第二份概率严格为零）。D、E 对应 --drop 0。R 仅改低端功率。C 是 [独立 DCGAN](dcgan.py)。
- 每个版本的 config.json 和 metrics.csv 给出参数、种子、时间及验证；数据分区清单在 data 下，同名 txt 与 npy 行对应，哈希见 [audit.json](data/audit.json)。A 等的 pairs.npz 为标定索引和平方距离。best 排除 step 0，不使用测试分数。last.pt 含权重、Adam 和随机状态；本次完整训练未中断。分段恢复时新日志从恢复点记起，原段仍在原目录。
- [采样](experiment/sample.py) 的 fixed / fresh 是 seed 117 / 317 单批 64，first 是评测流 217 的前 64。images.npy 为全部 10k 量化 NCHW；raw.npy 只保留前 256 个未截断 float32，对应 png/0000.png 至 0255.png。后缀 _3x 仅最近邻放大。固定网格与训练时逐像素比对。图像均无挑选。
- [评测](evaluate.py) 按协议与输入哈希缓存特征，runs/features 下另存每次 KID。可分批追加已训练版本，例如 `python evaluate.py B/last`。不要并发写同一结果表。[诊断](experiment/diagnostics.py) 计算新方向解析 CF、像素统计、全训练集最近邻，并检查全部保存的单图和权重哈希。最近邻网格在 runs/nearest_local/，每对左为查询、右为最近训练图。仅限本地查看。
- [汇总](experiment/summary.py) 读各实验日志、external.csv、diagnostics.csv 重建曲线和总表，不需重新训练。总表空格表示不适用；训练时间只计每个 run 一次，不重复归给 best。跨 GPU、驱动和库版本不保证逐位复现。
- [续训回归](experiment/replay.py) 在临时目录实际复跑 A 到 100 步并重载到 500 步，核对完整训练的日志和网格。为避免改变选模集合，非 500 倍数的停止点只保存 last，不竞争 best。
- 本机运行 `python -m experiment.package` 生成交付包并检查 ZIP 完整性，目标包已存在时拒绝覆盖。包内不含真实图片、真实近邻图、预训练 Inception 权重、缓存特征或虚拟环境。解包后可直接复核表格、重建曲线与采样；若要恢复真实数据，请在空目录用上述准备命令生成，再核对哈希。重跑训练请另用干净目录。
