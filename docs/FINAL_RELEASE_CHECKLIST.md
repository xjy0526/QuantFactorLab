# QuantFactorLab 最终发布审计

审计日期：2026-08-26  
审计分支：`upgrade/quantfactorlab-v1`  
审计范围：当前 Git 发布候选文件，不包含被 `.gitignore` 排除的本地行情、Token、缓存和私有运行目录。

## 发布结论

| 目标 | 结论 | 说明 |
|---|---|---|
| 公开工程 Demo | 条件通过 | 安装、测试、CLI、Streamlit、SDK、API、Docker 和完整合成 Demo 可运行；公开前仍需处理软件许可证与人工材料复核。 |
| 简历工程/产品经历 | 通过 | 可引用因子、页面、接口、测试和覆盖率等工程数字，必须注明课程拓展来源和 Demo 性质。 |
| 简历真实量化表现 | 不通过 | Real run 的复权/收益标签一致性审计失败，收益、RankIC、IR、回撤和模型排名均不可引用。 |
| 立即切换 Public | 不建议 | 发布分支已提交且远端 CI 通过，但仍有 4 项人工复核；本审计没有修改仓库可见性。 |

## 干净环境复现

审计阶段为覆盖当时尚未提交的发布候选，先把 `git ls-files --cached --others --exclude-standard` 列出的文件写入隔离临时 Git 快照，再从该快照执行本地 clone。该过程不会复制 `.venv`、`output/`、私有 Real artifacts 或本地行情。

环境：macOS arm64、Python 3.9.6、pip 26.0.1、Docker 29.7.2。

```bash
git clone <RELEASE_CANDIDATE> QuantFactorLab
cd QuantFactorLab
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev,app,report,service]"
.venv/bin/python scripts/generate_synthetic_market.py \
  --output-dir data/demo-clean --stocks 80 --days 360 --seed 20260826
.venv/bin/python -m quantfactorlab \
  --config configs/demo.yaml \
  --data-dir data/demo-clean \
  --output-dir output/release-audit \
  --run-id clean-release-audit-final \
  --backtest-mode realistic
.venv/bin/python -m pytest --cov=quantfactorlab --cov-report=term-missing --cov-fail-under=55
```

实际结果：

- clone、虚拟环境和可编辑安装成功。
- `python code.py --help` 与 `python -m quantfactorlab --help` 均返回 0。
- 生成 80 只虚拟股票、360 个交易日、28,363 条记录；metadata 明确为 `synthetic_demo`、`demo_only=true`。
- 完整 Demo 从数据字典运行到 artifact/report 完成，耗时 70.81 秒；manifest 为 `status=completed`、`demo_only=true`、`is_real_data=false`。
- Demo 运行后隔离候选的 `git status` 仍为空，证明运行过程不会覆盖策展后的仓库级报告、模型卡或简历证据。
- 报告主流程只生成 DOCX，不再等待 Office GUI 导出 PDF。
- Demo 日志另有 126 条 sklearn Ridge 矩阵运算 warning 和 2 条可选字段降级 warning；分数、预测指标和模型比较表均未出现非缺失的非有限值。该数值环境问题保留在 `KNOWN_ISSUES.md`，Demo 表现不得用于结论。
- 83 项测试全部通过；pytest 汇总的 7 条 warning 均来自测试刻意覆盖的缺失字段降级路径。
- 总体 coverage 为 59.15%，CI 指定核心模块 coverage 为 84%。

## 运行入口审计

| 对象 | 实际检查 | 结果 | 备注 |
|---|---|---|---|
| 兼容 CLI | `python code.py --help` | 通过 | 输出废弃提示，原参数保留。 |
| 包 CLI | `python -m quantfactorlab --help` | 通过 | 推荐入口。 |
| Demo 生成 | `scripts/generate_synthetic_market.py` | 通过 | 完全合成，固定种子。 |
| Demo 主流程 | fixed split + realistic | 通过 | 结果只用于功能验证。 |
| Streamlit | `/_stcore/health` | 通过 | 7 页，从 artifact 读取。 |
| SDK | pytest integration | 通过 | 与 API 共用研究逻辑。 |
| FastAPI | `/health`、`/openapi.json` | 通过 | Python 3.9 类型兼容已修复，OpenAPI 含 9 个业务路径。 |
| Word 报告 | 主流程生成 `report.docx` | 通过 | PDF 依赖本机 Office/转换器，不作为 CI 硬要求。 |

## 测试与 CI

```bash
python -m ruff check .
python -m ruff format --check src tests app service scripts code.py
python -m mypy
python -m pytest --cov=quantfactorlab --cov-report=term-missing --cov-report=xml --cov-fail-under=55
python -m coverage report \
  --include='*/data/schema.py,*/data/mapping.py,*/data/filters.py,*/factors/core.py,*/factors/alignment.py,*/factors/preprocess.py,*/factors/registry.py,*/backtest/metrics.py,*/backtest/costs.py,*/backtest/realistic.py,*/models/base.py,*/models/baseline.py,*/models/linear.py,*/models/nonlinear.py,*/models/leakage.py' \
  --fail-under=75
```

- Ruff check：通过。
- Ruff format check：127 个文件格式一致。
- mypy：53 个渐进式类型检查目标通过。
- pytest：83 passed。
- 总 coverage：59.15%，超过 55% 门槛。
- 核心 coverage：84%，超过 75% 门槛。
- GitHub Actions 的 Ruff、测试和入口检查覆盖 Python 3.9 与 3.11；mypy 以最低支持版本 Python 3.9 作为单一类型门禁，避免不同 pandas-stubs 解析结果制造不一致。Demo 与 Docker 另有独立检查。
- 远端发布分支 CI 已通过，包括 Python 3.11 完整 Demo、Docker 构建、容器 CLI 和 Streamlit 健康检查。

## Docker

```bash
docker build --tag quantfactorlab:release-audit .
docker run --rm quantfactorlab:release-audit python -m quantfactorlab --help
docker compose config --quiet
```

- 镜像构建通过，Docker context 约 1.23 MB，不包含本地数据和 artifacts。
- 容器用户为 `uid=10001(quantfactorlab)`，不是 root。
- CLI 通过。
- Streamlit 容器健康检查返回 `ok`。
- 挂载公开 `data/demo` 后，容器内完整 realistic Demo 在约 45 秒内完成。
- Compose 配置解析通过。

## 数据、隐私与大文件

- `.gitignore` 排除 `/量化课程数据/`、`/output/`、大部分 `/artifacts/`、`.env*`、缓存和模型文件。
- `.dockerignore` 排除 data、artifacts、output、tests、docs、Git 元数据和私有目录；Demo 通过只读 volume 挂载。
- 公开扫描覆盖 303 个 Git 已跟踪或未忽略的未跟踪文件，结果为 0 个阻塞项、4 个人工复核项；没有发现阻塞级 Token、私有绝对路径、原始行情或超限二进制。
- 发布候选最大文件为 `docs/report.pdf` 约 2.62 MB，其次是合成 `data/demo/market_daily.parquet` 约 2.53 MB；没有超过 10 MB 的候选文件。
- API、SDK 和 manifest 使用逻辑 artifact URI 或脱敏路径，不返回 Token、服务器真实路径或原始 OHLCV。

## Demo/Real 与研究证据

- `data/demo/metadata.json` 明确 `data_mode=synthetic_demo`、`demo_only=true`；自定义 Demo 目录也依据 marker 识别，不再依赖目录名。
- 公开 `demo-showcase` 只证明 32 个可用因子、三类模型、回测和报告链路可运行。任何 Demo 收益、IR、RankIC 或模型排名均禁止进入简历。
- 本地 Real run `20260826T072608-local-realistic-fixed` 完成 2010-01-04 至 2018-12-28 的数据处理，但 `return_label_adjustment_consistency` 为 fail：5,214 条 forward label 与源收益差异超过 5%。
- Real run 还记录缺少可验证复权因子、部分交易状态字段降级和一个 legacy/realistic 方向差异。修复、干净提交和重跑前，所有真实绩效均为未验证。

## 报告、许可与已知限制

- `reports/quantfactorlab_research_report.md` 明确标记 Demo，不填入模拟绩效。
- `docs/report.pdf` 是二进制历史材料，标准库扫描无法确认全部文本、元数据和图片来源，公开前必须人工检查。
- `docs/results/` 与 `docs/figures/` 含历史 Real 聚合材料，复权审计尚未关闭；保留时只能标为历史诊断，并需确认数据许可。
- 仓库根目录没有软件 `LICENSE`。许可证需要仓库所有者选择，不能由自动审计替代法律判断。
- 基础依赖使用最低版本范围，Python 3.9 与 Docker Python 3.11 可能解析到不同 sklearn 版本并产生不同 Demo 排名；正式数值 run 必须绑定 manifest，发布真实研究前应增加锁文件。
- 完整限制见 `docs/KNOWN_ISSUES.md`。

## 公开发布前必须人工完成

1. 选择并添加软件 LICENSE，同时单独说明 Demo 与真实数据许可。
2. 人工检查或移除 `docs/report.pdf` 中的个人信息、私有路径和非授权内容。
3. 决定是否保留 `docs/results/` 与 `docs/figures/` 的历史 Real 聚合材料；不得把它们当作已验证业绩。
4. 确认 Git 历史中的作者邮箱可公开，必要时按 GitHub 官方流程处理。
5. 修复真实数据复权/收益口径，在干净 commit 和固定依赖下重跑，再更新研究报告与简历证据。

## 最终判断

当前版本达到“可演示、可测试、可追溯的工程作品集候选”标准，也达到不依赖收益数字的产品/工程简历使用标准；在软件许可证及二进制/历史结果人工复核完成前，不建议直接改为 Public。真实量化绩效尚不达到简历使用标准。
