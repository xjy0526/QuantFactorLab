# QuantFactorLab 面试指南

使用原则：先讲研究口径和证据边界，再讲工程规模。公开 Demo 只能证明功能；当前 Real run 的复权/收益标签审计未通过，不能引用其绩效数字。

## 1. 两分钟项目介绍

**推荐回答：**QuantFactorLab 是一个由量化投资课程研究扩展而来的 A 股多因子研究与策略评估平台。它从本地数据字典和质量检查开始，注册 36 个价量因子，通过唯一的信号滞后层避免日期错位，保留 20 组分层基线并增加换手、成本和可交易约束，再比较等权、Ridge 与非线性模型。每次运行由 run_id 关联配置、数据指纹、审计、表格和图形，并通过 7 页 Streamlit、Python SDK 和 9 个 API 接口对外展示。公开仓库只使用合成 Demo，真实绩效仍待复权审计修复后重跑。

**追问：**最有价值的升级是什么？回答“把结论绑定到证据和审计，而不只是多写几个因子”。

**证据文件：**`README.md`、`docs/CURRENT_ARCHITECTURE.md`、`artifacts/demo-showcase/manifest.json`。

**不应如何回答：**不要说“做出了高收益策略”或“已用于实盘”。

## 2. 五分钟项目介绍

**推荐回答：**按五段展开：第一，数据侧用契约、字段映射和时点辅助表合并控制输入；第二，因子侧用 Registry 管理公式、依赖、窗口和方向；第三，回测侧明确 T 日信息、T+1 收益、20 组分层、换手和成本；第四，模型侧固定训练/验证/测试边界，并记录 LightGBM Fallback；第五，产品侧由 artifact 驱动 Streamlit、SDK 和 API。最后主动说明真实 run 因复权口径审计失败而没有进入简历数字。

**追问：**哪一层最容易出错？回答“日期对齐和数据口径，比模型选择更危险”。

**证据文件：**`docs/DATA_CARD.md`、`docs/BACKTEST_METHODOLOGY.md`、`docs/MODEL_CARD.md`。

**不应如何回答：**不要逐个念 36 个因子，也不要回避失败审计。

## 3. 十分钟深挖讲解

**推荐回答：**先画数据流：本地/合成数据到字段标准化、PIT 合并、预处理、raw factor、唯一 lag、截面处理、训练验证筛选、测试评价、artifact。再用一只股票的 alignment audit 解释日期；用一个 20 组回测说明 RankIC、Top-Bottom、换手和成本；用统一 AlphaModel 说明 Ridge 与 Fallback；最后展示 run_id、manifest、QuantEvidence 和数字校验。结尾区分数据支持、合理推测和未验证假设。

**追问：**如何现场证明不是未来函数？打开 `alignment_audit.csv` 与 point-in-time 单测。

**证据文件：**`docs/BACKTEST_METHODOLOGY.md`、`tests/unit/test_point_in_time.py`、`tests/unit/test_signal_alignment.py`。

**不应如何回答：**不要用架构图代替具体日期样例。

## 4. 为什么选择多因子模型

**推荐回答：**单因子容易暴露于单一市场状态，多因子用于整合互补的动量、反转、波动率、流动性、量价和日内结构信息。等权是透明基线，Ridge 处理共线性并提供方向可解释系数，树模型只用于捕捉交互和非线性。是否更好必须在相同测试股票池、成本和时序下比较，不能预设答案。

**追问：**为什么不加深度学习？样本结构、可解释性和课程目标不足以证明复杂度收益。

**证据文件：**`docs/MODEL_CARD.md`、`src/quantfactorlab/models/`。

**不应如何回答：**不要说“多因子一定比单因子稳定”。

## 5. 因子如何构造

**推荐回答：**36 个注册因子分为六类，均按股票内历史窗口计算，明确依赖字段、窗口、公式和异常处理。raw factor 不直接回测；在唯一 alignment 层滞后一日，再做每日截面 MAD、填充、z-score，以及可选行业/市值中性化和残差再标准化。Demo 缺少 turnover，因此只计算 32 个，不静默伪造字段。

**追问：**举一个例子。`mom_5 = adj_close / adj_close.shift(5) - 1`，随后统一 lag 一日。

**证据文件：**`docs/FACTOR_CATALOG.md`、`src/quantfactorlab/factors/registry.py`。

**不应如何回答：**不要把训练验证期确定的方向说成因子公式本身。

## 6. 如何防止未来信息

**推荐回答：**raw 因子只使用截至 T 日的行情，统一在 SignalAlignmentPolicy 执行一次股票内 `shift(1)`；T 日截面使用 T-1 及以前形成的有效因子，对应 T 到 T+1 的 forward label。行业/市值按可得日 backward as-of；因子筛选和方向只用训练/验证；模型调参只看验证；测试集只做最终评价。单测还验证修改未来记录不会改变过去输出。

**追问：**为什么还不能宣称零泄漏？供应商字段语义和复权口径仍需人工验证。

**证据文件：**`docs/BACKTEST_METHODOLOGY.md`、`tests/unit/test_point_in_time.py`、`tests/unit/test_model_robustness.py`。

**不应如何回答：**不要只说“做了 shift(1)”而不解释 shift 在哪一层。

## 7. 为什么用 20 组分层

**推荐回答：**20 组能比五组或十组更细地观察横截面单调性和极端组差异，是课程固定基线。每天按因子从高到低分组，第 1 组最高；不足 20 组、样本太少或重复值导致分组不完整时整日跳过并记录。它是研究诊断，不保证每组都有现实容量。

**追问：**小样本为什么不降成 10 组？legacy 口径要求固定 20 组；若做敏感性应生成独立 run，不能事后替换主结果。

**证据文件：**`src/quantfactorlab/backtest/grouping.py`、`docs/BACKTEST_METHODOLOGY.md`。

**不应如何回答：**不要说 20 是统计上唯一最优。

## 8. RankIC 和 ICIR 是什么

**推荐回答：**每日 RankIC 是因子排序与下一期收益排序的 Spearman 相关，衡量横截面排序能力。RankIC mean 是时间均值，RankIC IR 通常是均值除以时间标准差并按交易日年化。它不等于收益；覆盖率、交易成本、回撤和有效日数必须一起看。

**追问：**负 RankIC 怎么办？方向只能在训练/验证阶段确定并固定到测试集，不能看测试结果翻转。

**证据文件：**`src/quantfactorlab/backtest/metrics.py`、`output/tables/factor_direction.csv` 的本地运行版本。

**不应如何回答：**不要把相关性说成因果关系。

## 9. Ridge 与 LightGBM 如何比较

**推荐回答：**二者使用相同的方向统一特征、标签、时间切分和测试回测。Ridge 的 alpha 只由验证集选择，提供标准化系数；LightGBM 捕捉非线性和交互，缺失时确定性降级为 HistGradientBoosting，并在 manifest 记录。主要比较 RankIC、分层收益、回撤、换手、成本后表现和年度稳定性，MSE 只是辅助诊断。

**追问：**为什么不同环境 Demo 排名可能变化？依赖版本和树模型实现会影响拟合；Demo 只验证链路，正式数字必须绑定 manifest 版本。

**证据文件：**`src/quantfactorlab/models/linear.py`、`src/quantfactorlab/models/nonlinear.py`、`docs/KNOWN_ISSUES.md`。

**不应如何回答：**不要把特征重要性解释成因果贡献。

## 10. 为什么不能只看年化收益

**推荐回答：**年化收益受样本短、复利、极端日和换手影响，可能掩盖不稳定性。项目同时检查 RankIC、IR、最大回撤、胜率、单调性、年度表现、有效交易日、覆盖率和成本侵蚀。异常高收益会触发标签、复权、权重和成本审计。

**追问：**最优模型怎么选？先过审计和稳定性，再在预先定义指标上比较，不能只挑最高收益。

**证据文件：**`src/quantfactorlab/evaluation/experiment.py`、`docs/BACKTEST_METHODOLOGY.md`。

**不应如何回答：**不要用一个 Sharpe/IR 覆盖所有风险。

## 11. 如何处理交易成本

**推荐回答：**realistic 模式先根据等权持仓变化计算单边和双边换手，再按佣金、滑点和卖出印花税配置计算日成本，输出毛收益、净收益和成本侵蚀。标准稳健性展示 0、5、10、20 bps；新成本必须生成新 run，不在前端修改历史结果。

**追问：**是否包含冲击成本？没有，当前只是线性 bps 模型，容量和订单簿冲击仍是限制。

**证据文件：**`src/quantfactorlab/backtest/realistic.py`、`src/quantfactorlab/backtest/costs.py`。

**不应如何回答：**不要把 Top-Bottom 扣线性成本后的结果称为可直接实盘收益。

## 12. 如何处理停牌和涨跌停

**推荐回答：**预处理优先使用显式 `is_suspended`、`limit_up`、`limit_down`；字段缺失时记录 warning，并可用零成交或收益阈值近似。realistic 模式将停牌和触及涨跌停的处理写入策略配置，对无法成交的目标持仓按 carry 或 ignore 规则处理，并记录审计证据。

**追问：**跌停能否卖出？日频模型不能模拟排队和成交概率，因此只能用透明的保守策略近似。

**证据文件：**`docs/BACKTEST_METHODOLOGY.md`、`src/quantfactorlab/data/preprocess.py`。

**不应如何回答：**不要说收盘触及限价就一定能成交。

## 13. 如何避免幸存者偏差

**推荐回答：**股票池按每个交易日可得记录动态形成，不要求证券在样本结束时仍然存在；不会因为尾部缺失而删除其历史。上市日期只用于当时的新股过滤，辅助信息按 backward as-of 合并。仍需承认：若供应商原始文件本身只含当前存续股票，代码无法凭空消除源数据幸存者偏差。

**追问：**如何进一步验证？需要带退市证券的历史全量证券主表和供应商口径说明。

**证据文件：**`tests/unit/test_point_in_time.py`、`docs/DATA_CARD.md`。

**不应如何回答：**不要声称动态过滤自动解决所有幸存者偏差。

## 14. 项目中最严重的失败

**推荐回答：**最近一次 Real run 虽完成 2010-2018 全流程，但复权/收益标签一致性审计失败：缺少可验证 `adj_factor`，且 5,214 条 forward label 与源收益差异超过 5%。我没有选择展示高收益，而是把真实绩效全部撤出公开结论，保留失败证据并要求修复复权口径后在干净 commit 上重跑。

**追问：**为什么之前没发现？早期流程能计算并出图，但缺少结果异常门禁；后来增加了 return adjustment audit 才把口径问题升级为 fail。

**证据文件：**`docs/KNOWN_ISSUES.md`；本地 `artifacts/<REAL_RUN_ID>/result_anomaly_audit.csv`。

**不应如何回答：**不要淡化为“只是一个 warning”，也不要引用该 run 的绩效。

## 15. 哪些结果不稳定

**推荐回答：**目前没有可发布的真实稳定性结论。Demo 中非线性模型的分组有效日和排名会随 scikit-learn 版本变化；成本、小市值过滤和交易约束也会改变结果。真实 run 还出现 legacy 与 realistic 对单个方向因子的符号差异，需要先解释持仓延续、可成交约束和收益对齐。

**追问：**如何处理版本漂移？manifest 记录依赖版本，正式研究应补锁文件并在固定环境重跑。

**证据文件：**`docs/KNOWN_ISSUES.md`、每个 run 的 `manifest.json`。

**不应如何回答：**不要用“固定随机种子”声称跨版本数值完全一致。

## 16. 项目如何产品化

**推荐回答：**研究内核保持确定性，耗时任务由 CLI 或未来任务队列生成 artifact；Streamlit 只负责查询和解释；SDK/API 返回统一证据对象。上线前需要完成许可证、真实数据授权、认证、异步任务、对象存储、权限隔离、监控和审计日志，而不是直接把当前 Demo 服务暴露公网。

**追问：**当前最先做什么？先关闭真实数据复权审计并冻结依赖，再做认证和作业队列。

**证据文件：**`docs/PRODUCT_SPEC.md`、`docs/FINAL_RELEASE_CHECKLIST.md`。

**不应如何回答：**不要说“加一台服务器就能上线”。

## 17. 如何与 PortfolioPilot 整合

**推荐回答：**PortfolioPilot 管持仓、RAG、LLM 表达和人工审核；QuantFactorLab 管行情校验、因子、回测、模型评分和证据。PortfolioPilot 通过 SDK 或 API 请求结果，LLM 只能引用 QuantEvidence 中存在的指标；单位、区间、基准、成本或 run_id 不一致时校验器拒绝确定性结论。

**追问：**为什么不让 LLM 直接算？复杂量化计算需要确定性、测试和审计，语言模型只负责基于证据组织表达。

**证据文件：**`docs/PORTFOLIOPILOT_INTEGRATION.md`、`src/quantfactorlab/sdk/`、`service/`。

**不应如何回答：**不要声称另一个仓库已经完成接入。

## 18. 哪些部分由 AI 工具辅助

**推荐回答：**AI 辅助了代码骨架、部分函数实现、测试样例和文档初稿；我负责需求拆解、研究口径与参数选择、数据运行、错误排查、结果边界和最终确认。Real run 审计失败后没有沿用历史高收益数字，就是人工审核覆盖自动生成结论的例子。

**追问：**如何保证能维护 AI 代码？通过静态检查、单元/集成测试、干净环境和逐项证据审阅，并能现场解释关键模块。

**证据文件：**`README.md` 的 AI 说明、`tests/`、`docs/FINAL_RELEASE_CHECKLIST.md`。

**不应如何回答：**不要说“AI 只改了格式”，也不要说“全部代码完全独立手写”。

## 19. 个人真正完成了什么

**推荐回答：**在本项目中，我完成并确认了研究问题与边界、数据接入和质量检查、因子与日期对齐口径、回测和模型比较设计、Demo/Real 隔离、运行审计及产品接口；AI 提供了实现辅助。个人贡献应以自己能现场解释、修改和复现的提交为准，无法证明的团队协作或生产影响不写入简历。

**追问：**请现场改一个因子或解释一个失败。优先演示 Registry、alignment audit 或真实收益审计，而不是背诵 README。

**证据文件：**Git diff/commit、`docs/CURRENT_ARCHITECTURE.md`、`docs/KNOWN_ISSUES.md`。

**不应如何回答：**不要声称“主导上线”“服务真实客户”或“每行代码均手写”。

## 20. 项目下一步如何上线

**推荐回答：**分四步：第一，选择软件许可证并清理历史 PDF/Real 图表和 Git 作者隐私；第二，补齐复权数据与授权证明，在固定依赖和干净 commit 上重跑 Real 研究；第三，为 API 增加认证、异步任务、限流、对象存储和监控；第四，在 PortfolioPilot 中接入 QuantEvidence，并设置人工审核与数字一致性门禁。只有审计全过后才发布真实表现。

**追问：**上线验收是什么？可复现 run、零高危秘密、数据许可明确、审计通过、API 权限隔离、监控和回滚均有证据。

**证据文件：**`docs/FINAL_RELEASE_CHECKLIST.md`、`docs/PORTFOLIOPILOT_INTEGRATION.md`、`docs/REFACTOR_PLAN.md`。

**不应如何回答：**不要把当前同步 Demo API 描述为生产级量化服务。
