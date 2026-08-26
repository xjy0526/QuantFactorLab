# 第 1 阶段：行为等价模块化记录

执行分支：`upgrade/quantfactorlab-v1`  
执行原则：先搬迁、后优化；本阶段不修改因子公式、时间切分、标签定义、`shift(1)` 或模型默认参数。

## 1. 新目录结构

```text
configs/
├── default.yaml
└── demo.yaml
src/quantfactorlab/
├── __init__.py
├── __main__.py
├── api.py
├── cli.py
├── config.py
├── exceptions.py
├── data/
│   ├── __init__.py
│   ├── schema.py
│   ├── loader.py
│   ├── mapping.py
│   ├── preprocess.py
│   └── filters.py
├── factors/
│   ├── __init__.py
│   ├── base.py
│   ├── registry.py
│   ├── price_volume.py
│   ├── preprocess.py
│   └── 兼容因子家族模块
├── backtest/
│   ├── __init__.py
│   ├── grouped.py
│   ├── metrics.py
│   ├── costs.py
│   └── 兼容实现 grouping.py、plots.py
├── models/
│   ├── __init__.py
│   ├── baseline.py
│   ├── linear.py
│   ├── nonlinear.py
│   └── 兼容实现 base.py
├── evaluation/
│   ├── __init__.py
│   ├── reporting.py
│   ├── plots.py
│   └── 兼容实现 labels.py、single_factor.py、model_comparison.py、report.py
└── utils/
    ├── __init__.py
    ├── io.py
    └── logging.py
tests/
├── fixtures/
│   ├── baseline_expected.json
│   └── synthetic_data.py
├── unit/
└── integration/
```

旧实现文件暂时保留，是为了让原导入路径、课程报告脚本和 notebook 不失效。新规范模块优先作为稳定入口，后续只有在黄金回归测试保护下才继续收缩兼容层。

## 2. 搬迁函数映射

| 原职责/入口 | 新规范入口 | 本阶段方式 |
|---|---|---|
| `main` | `quantfactorlab.cli.main` | 已作为唯一主流程入口 |
| 根目录 `code.py` | `quantfactorlab.cli.main` | 保留 API 重导出，执行时显示迁移提示 |
| 模块运行 | `quantfactorlab.__main__` | 新增 `python -m quantfactorlab` |
| 配置常量和 CLI | `quantfactorlab.config`、`configs/*.yaml` | 加入 YAML 和环境变量覆盖，默认值不变 |
| `FieldMap`、文件角色和字段常量 | `data.schema` | 类型和常量兼容导出 |
| `infer_column_mapping`、`infer_field_map`、字段校验 | `data.mapping` | 新规范入口调用已审计实现 |
| 文件发现、数据字典、主辅数据读取 | `data.loader` | 已按职责保留 |
| 日频处理、收益和标签 | `data.preprocess` | 算法原样保留 |
| `build_sample_filter` | `data.filters` | 新规范入口调用已审计实现 |
| `FactorSpec` | `factors.base` | 类型兼容导出 |
| `FACTOR_DEFINITIONS`、`get_factor_specs` | `factors.registry` | 因子顺序和元数据不变 |
| `compute_price_volume_factors` | `factors.price_volume` | 原公式函数原样调用 |
| 因子 `shift(1)`、MAD、z-score、中性化 | `factors.preprocess` | 原实现和签名保留 |
| 分组和单因子回测 | `backtest.grouped` | 新入口重导出原实现 |
| 年化、IR、最大回撤 | `backtest.metrics` | 原实现保留 |
| 换手、成本和剔小盘 | `backtest.costs` | 新入口重导出稳健性实现 |
| 等权分数、样本准备、预测指标 | `models.baseline` | 新入口重导出原实现 |
| Ridge | `models.linear` | 原算法保留 |
| LightGBM/sklearn fallback | `models.nonlinear` | 原算法和参数网格保留 |
| 报告和检查清单 | `evaluation.reporting` | 新入口重导出原报告能力 |
| 研究图表 | `evaluation.plots` | 汇总原回测和稳健性绘图入口 |
| 输出目录和路径 | `utils.io` | 统一 `pathlib.Path` 入口 |
| 日志 | `utils.logging` | 保留原 logger 名称和文件名 |

## 3. 配置优先级

当前优先级为：

```text
CLI > QUANTFACTORLAB_* 环境变量 > YAML > Config 程序默认值
```

`configs/default.yaml` 保存冻结默认值；它采用 JSON-compatible YAML，因此基础环境不强制依赖 PyYAML。安装 PyYAML 后也可读取常规 YAML。Tushare 凭据仍只接受 CLI 或环境变量，不写入 YAML。

默认研究口径保持：2010-2018、训练 2010-2015、验证 2016、测试 2017-2018、20 组、因子滞后 1 日、未来 1 日标签、Ridge 原 alpha 网格、非线性原参数网格、5/10/20 bps 成本。

## 4. Synthetic 回归基线

测试数据由确定性公式生成，不包含真实证券行情。`baseline_expected.json` 固定以下结果：

- 15 个字段映射结果；
- 交易样本过滤后的有效数量；
- 36 个注册因子及 8 个原始因子探针值；
- `shift(1)`、MAD 和 z-score 后的 8 个有效因子探针值；
- 未来一日标签探针值；
- 20 组最高组、最低组和 7 个核心指标；
- 等权、Ridge、非线性模型的输出维度和三段样本数；
- 因子、模型和单因子回测的 CSV、Parquet、PNG 文件名。

浮点比较使用 `rtol=1e-8`、`atol=1e-10`。这比二进制相等更适合 pandas、NumPy 和 sklearn 跨补丁版本验证，但仍足以识别公式、窗口、分组和指标漂移。

## 5. 检查结果

| 检查 | 结果 |
|---|---|
| `python code.py --help` | PASS，保留旧参数并显示兼容提示 |
| `python -m quantfactorlab --help` | PASS |
| Pytest | PASS，14 项 |
| 旧 unittest | PASS，5 项 |
| Ruff | PASS |
| Mypy | PASS，17 个新入口和配置源文件 |
| demo CLI smoke | PASS，退出码 0 |
| 真实数据完整运行 | 本阶段未执行 |

demo smoke 只读取仓库内 12 行合成样例，并使用 `--max-load-files 0` 验证发现文件、数据字典、字段映射、Markdown、DOCX/PDF 和最终检查清单输出。

## 6. 行为变化判断

研究默认行为未发生变化。因子公式、标签公式、`shift(1)` 位置、日期切分、20 组方向、基准、模型默认参数和输出主文件名均保持原值。

可观察的工程变化只有：新增模块 CLI、YAML/环境变量配置入口、可显式关闭行业市值中性化、成本参数配置化，以及旧 `code.py` 的迁移提示。这些新增能力在默认配置下不改变既有研究结果。

## 7. 未完成迁移和已知旧行为

1. `grouping.py`、`core.py`、`base.py`、`report.py` 等已审计实现仍作为兼容实现存在；新规范文件当前是稳定入口层，尚未删除旧路径。
2. `data.loader` 仍包含字段映射底层实现，`data.mapping` 先提供规范入口；继续物理搬迁要等真实数据黄金结果可用。
3. `evaluation.labels`、因子筛选和模型比较属于现有研究流程，目标目录未为它们指定独立新文件，因此本阶段保留原模块。
4. `preprocess_daily_data` 固定生成未来 1 日 `label_ret_fwd1`；历史 `label_horizon_days` 配置只有在缺少现成标签的备用函数中生效。默认值为 1，当前结果不受影响。本阶段按要求记录但不修改。
5. `winsor_lower/winsor_upper` 是历史配置字段，主因子预处理使用固定 `median ± 5*MAD`，并不读取这两个分位参数。本阶段不改变该规则。
6. 独立调用者仍可能先调用 `lag_factors_for_prediction`，再调用 `preprocess_factors` 而造成二次滞后；主 CLI 只滞后一次。本阶段未改变公开签名。
7. Mypy 暂只覆盖新入口和配置类；旧实现的完整类型债务留待工程质量阶段。
8. 没有使用真实行情重跑全流程，因此本阶段只能声明 synthetic 核心结果等价，不能声明所有真实数据产物逐字节一致。
