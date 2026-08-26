# 课程研究与提交说明

## 1. 项目来源

QuantFactorLab 源于量化投资课程的 A 股本地日频价量多因子研究。原课程范围包括：

- 研究区间 2010-01-01 至 2018-12-31。
- 训练集 2010-2015、验证集 2016、测试集 2017-2018。
- 30 个以上价量因子。
- 每日截面 20 组单因子回测。
- 等权多因子、Ridge 和非线性模型比较。
- 因子滞后一日、样本过滤、稳健性检验和 Word/PDF 报告。

后续模块化、数据契约、因子注册、现实约束回测、artifact 追溯、测试、CI、Docker 和 Streamlit 工作台属于课程要求之外的工程与产品扩展。

## 2. 正式研究运行

正式课程研究默认使用本地日频数据，Tushare 不自动启用：

```bash
python code.py --data-dir "./量化课程数据/data/日行情" --strict-data-range
```

若数据根目录同时包含日频主行情和市值、行业等辅助表，可扫描完整根目录；分钟目录会默认排除，辅助表会按文件角色单独加载：

```bash
python code.py --data-dir "./量化课程数据/data" --strict-data-range
```

运行前应确认本地数据许可和字段定义。真实数据不应提交到 Git。

## 3. 报告生成

安装报告依赖：

```bash
python -m pip install -r requirements-optional.txt
```

生成脱敏报告时，姓名和学号默认留空；本地提交版可以通过参数临时注入，不写死在仓库中：

```bash
python scripts/build_report_docx.py --author-name "姓名" --student-id "学号"
```

输出位于 `output/report.docx`，本机存在可用转换器时同时生成 PDF。

## 4. 提交前检查

```bash
python scripts/final_checklist.py
```

检查结果写入 `output/final_submission_checklist.txt`。提交前还应人工核对：

- 报告中的数据区间、图表和结论对应同一个已完成 run。
- 因子方向来自训练/验证期，测试集未参与筛选或调参。
- 报告保留 AI 辅助说明。
- 姓名、学号和课程信息仅出现在本地提交版报告中。
- 不提交原始行情、Token、完整 `output/`、缓存或模型文件。

课程要求的最终目录结构为：

```text
学号+姓名/
├── report.docx 或 report.pdf
└── code.py 或 code.ipynb
```

模块化项目实际还依赖 `src/quantfactorlab/`、配置和依赖文件。若课程平台只允许提交单个 `code.py`，应先在干净目录验证该提交形式是否满足课程环境；公开 GitHub 版本以完整仓库复现为准。

## 5. AI 辅助说明

本文代码框架和部分函数实现曾使用 AI 工具辅助生成，但所有研究设计、参数选择、结果解释和最终代码均由作者检查、修改和确认。回测中特别对因子滞后和样本外测试进行了处理，以降低未来信息风险。
