# Disease Analyze

阿尔茨海默病关联基因优先排序课程设计。已开展数据清洗和 Entrez 映射，尚未训练模型。

## Windows 环境

在 Miniconda Prompt 中进入项目目录，首次运行以下命令。

```shell
conda create -n alzheimer python=3.11 pip -y
conda activate alzheimer
python -m pip install -r requirements.txt
python -m pip check
```

在 VS Code 中选择 alzheimer 解释器。将本地原始文件放入项目根目录的 `实验数据/`，支持嵌套目录。路径和默认参数见 `config.yaml`。

```shell
python -m pytest -q
python main.py
```

脚本不联网。日志写入 `logs/setup.log`，发现文件后会生成 `results/figures/inventory.png`。图中仅显示文件大小，内容核查留到下一阶段。

## 数据准备

- `实验数据/01_DISEASES/human_disease_textmining_full.tsv`
- `实验数据/02_STRING/9606.protein.links.v11.5.txt.gz`
- `实验数据/03_GEO/` 下的 GSE33000_series_matrix.txt 和 GPL4372.txt
- `实验数据/04_GO/goa_human.gaf.gz`

将 [NCBI 人类基因表](https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz) 和 [STRING 11.5 蛋白质表](https://stringdb-downloads.org/download/protein.info.v11.5/9606.protein.info.v11.5.txt.gz) 分别保存为 `data/mapping/gene_info.gz` 和 `data/mapping/string_info.gz`。

另将 [NCBI 历史编号](https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_history.gz) 和 [样本 SOFT](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM1423780&targ=self&form=text&view=full) 保存到 `data/mapping/`，文件名分别为 `gene_history.gz` 和 `GSM1423780.soft`。

在项目根目录执行 `python prepare.py` 重建 `data/processed/`。inventory.csv 保存文件校验值，summary.json 记录各步骤计数。核对映射时查看 mapping_audit.csv 和 unmapped.csv。官方基因符号优先，别名仅接受唯一匹配。STRING 使用 preferred_name，GO 使用注释符号，均为间接映射。GPL4372 接受有效 Entrez ID 及 NCBI 明确给出的合并后继编号。

网络全集保留低分边过滤后孤立的基因，重复边取最大值。GO 仅用非否定的人类 BP 注释。表达矩阵仅保留 AD 和非痴呆组，对同基因多探针取均值。expression.pkl 是本地中间结果，尚未换算 log2FC。negative_pool 表示可抽样集合，尚未生成负标签。

原始数据、课程文件、本地输出和编辑器配置默认不进入版本库。后续阶段仅发布经检查的结果。

## 差异分析和后续输入

完成 prepare.py 后运行 `python expression_qc.py`。只读本项目生成的 expression.pkl。两个脚本按顺序运行，更新原始文件或对照表后需重新运行两者。固定数据版本可参照 inventory.csv 中的 SHA-256。

样本顺序和首个样本的表达向量与 GEO 记录核对。GSM1423780 的 VALUE 是 log10(Cy5/Cy3)，Cy5 为受试者，Cy3 为参考池。对同基因探针取均值后乘 log2(10)，组间差按 AD 减非痴呆对照计算。逐基因排除缺失观测，不填补表达值。sample_qc.csv 和 cohort.csv 保留质控及分组结果。

- differential_expression.csv 包含全部可测基因的有效样本数、log2 尺度组均值、双侧 Welch 检验和 BH 校正。adjusted 系列为含截距、疾病指示、年龄和性别的线性回归，使用常规标准误并单独做 BH 校正。
- gene_inputs.csv 覆盖整个网络，保留未筛选的表达特征及覆盖标记。expression_features.csv 是主实验两列表达特征，原始 p≥0.05 或无测量时填零。两表按 entrez 连接，勿依赖行号。
- ppi_edges.csv 和 gene_universe.csv 一起使用以保留孤立节点。gene_go_bp.csv 只存术语关系，计算相似度时只用相应训练折正例并排除自身。
- positive、negative_pool、覆盖标记、基因标识及 Symbol 不进入七维模型。保留 ad_evidence.csv 以便改变阈值时重新定义正例和负例候选。

## 网络拓扑特征

在项目根目录使用 alzheimer 环境。运行 `python -m pytest -q` 验证小图和本地子图。运行 `python -m src.features.network --benchmark` 测量随机起点的耗时，抽样值仅用于估时。正式命令为 `python -m src.features.network`。同一时刻仅启动一个实例。

输入为 data/processed 下的 gene_universe.csv、ppi_edges.csv 和 summary.json。图无向、无权，置信分只用于筛选。全部 N 个节点参与归一化，孤点四项均为 0。度除以 N−1，未标准化无向介数乘 2/[(N−1)(N−2)]。紧密中心性采用 Wasserman–Faust 修正，等于可达其他节点数的平方除以 (N−1) 与距离和的乘积。局部聚类系数对度小于 2 的节点取 0。

日志见 `logs/network.log`。仅在 `data/features/network_status.json` 的 state 为 completed 时读取以下同目录结果。异常退出可能留下 running 状态，可结合 PID 判断进程是否仍存活。

- network_features.csv 为 Entrez ID 及四项精确特征，后续按 entrez 与 expression_features.csv 一对一合并。
- network_nodes.csv 保存原始度数、所在连通分量大小、可达距离和，仅用于核查。
- network_summary.json 保存网络规模、运行耗时、校验量及文件哈希。校验包括介数总和等于所有可达无序点对的距离减一之和。

精确计算按阶段缓存在 data/cache/network 下，输入、配置、代码或 igraph 版本改变后重新计算。中断后再次启动可复用已完成的阶段。数据、日志和缓存仅保存在本地。

## 样本划分与 GO 特征

执行 `python -m src.dataset`，再执行 `python -m pytest -q`。种子、测试比例和折数来自 config.yaml。改变负采样、划分或正例阈值后必须重新构建对应 GO 特征。

- data/features/go_incidence.npz 的行列依次对应 go_gene_index.csv 和 go_term_index.csv 的文件顺序。没有 BP 注释的基因与任意基因的相似度按零处理。正例若属于参考集，则同时从分子和分母排除自身。
- 调参只读 data/splits/cv_go.csv。验证折 k 使用 valid_fold 等于 k 的行，其余行训练。该轮训练和验证均只选 go_fold_k 这一列作为第七个特征。按 entrez 一对一关联六项基础特征，不能直接把整表交给 GridSearchCV。
- 参数确定后才使用 data/splits/outer_go.csv，按 split 区分训练和测试。go_similarity 只使用独立训练集内的正例。所有标准化步骤均仅在对应训练部分拟合。

## 七维特征融合

网络和 GO 步骤完成后运行 `python -m src.features.fusion`，随后运行 `python -m pytest -q`。按 entrez 对齐各表。

- `data/features/base_features.csv` 包含全体基因的六维基础特征。交叉验证使用 src.features.fusion 的 read 读取此表和 cv_go.csv，调用 cv_fold(base, cv, k) 取得当前折的训练和验证数据。
- `data/features/features.csv` 为课程要求的七维特征与标签表。仅按 outer_go.csv 的既定切分使用，禁止在该表上重新随机划分或直接进行交叉验证。
- `results/tables/` 中 dataset_summary.csv 包括独立划分和各折计数，其余统计仅用训练样本。相关性采用 Spearman，正负组比较采用双侧 Mann–Whitney U，Cliff's delta 为正表示正例倾向于更大。两张检验表各自进行 BH 校正。GO 相似度依赖训练正例，相关检验只作探索性描述。缺失统计将无注释、表达未达阈值、孤点及其他零值分列。

## 训练集基线

在特征融合完成后运行 `python -m src.baselines` 获取三个诊断对照及四个初始模型，运行 `python -m src.baselines --search` 做 55 组参数的五折网格搜索。两次分别写入 results/baselines 下的 initial 和 tuned 目录，同类任务不要并发。模型选择按平均 AUROC、平均 AP 降序，再按网格顺序。LR 和 SVM 在每折内部标准化。覆盖对照为仅输入有无网络连接、GO 注释、表达数据的逻辑回归。SVM 使用决策值。

确认 status.json 的 state 为 completed 后再使用 summary.csv 和 fold_metrics.csv。search.csv 逐组保存，oof.csv 为所选参数的折外评分。各指标按折等权平均，SD 为样本标准差，Hits@20 对并列名次折算。PR 梯形面积与 AP 分列，离散评分尤其要注意二者差异。调参用过的折外成绩存在选择偏差，不能充当独立测试。运行 `python -m pytest -q` 复核已生成的折外预测。

## 训练折网络传播与评分融合

网格搜索完成后执行 `python -m src.propagation_cv` 试跑，执行 `python -m src.propagation_cv --full` 正式运行。两者分别在 results/propagation/pilot 和 full 写入结果。每种校正每折分别置换 50、200 次，主重启概率为 0.5，0.3 和 0.7 仅用于原始 RWR 敏感性分析。status.json 显示 completed 后再使用 summary.csv、fold_metrics.csv、diagnostics.csv 和 oof.csv，并执行 `python -m pytest -q`。

固定全图，传播只使用当前拟合折的正例作种子。条件置换仅在拟合折内进行，分别按度数及度数与 GO BP 术语数联合分层，分界点为 1、5、16、64。校正分是实际传播值相对于置换分布的中秩百分位，无显著性或概率含义。diagnostics 中 frozen_layers 是标签单一的层数，fixed_seeds 为其中无法置换的正例数。

在每个验证折内将 LR 或 XGB 的折外评分与传播值分别转为中秩百分位并等权平均。原始传播没有可达种子时只用分类器百分位，校正融合在真实和置换传播均不可达时同样回退。low_auroc 对应度 1–15，high_auroc 对应度至少 16，孤点单列并记录各折规模。这是已知网络上的回顾性验证，分类器沿用训练集网格搜索参数，不读取独立测试标签。

## 置换稳定性与探索性部分校正

两次传播任务都完成后执行 `python -m src.correction_analysis`，输出在 results/propagation/comparison。stability.csv 为逐折 Spearman、前 20 名重合比例和指标变化的五折平均，边界同分均分席位。两次实验共用种子，部分置换相同，只反映置换次数敏感性。

partial.csv 比较 0、0.1、0.25、0.5、0.75、1 六个校正权重。RWR 组在原始与校正网络百分位间线性插值。LR 和 XGB 组在相应的两个融合端点间插值，保留各端点既有的不可达回退。weight=0.5 且两端可达时，分类器占 50%，原始传播与校正传播各占 25%。该网格在试跑后增加，属于探索分析。

paired_auc.csv 针对相同基因的固定折外评分，按折、标签分层有放回重采样 2,000 次，对五折平均 AUROC 差值取 2.5% 和 97.5% 分位数。区间未包含重新调参、权重筛选、网络相关性或多重比较的影响。不要将这些区间解释为独立验证的显著性检验。

## 七组特征消融

执行 `python -m src.ablation` 固定使用七维模型最优参数，执行 `python -m src.ablation --retune` 在每种特征组合上重新搜索各模型的相同参数网格。N 代表四项网络特征，E 代表两项表达特征，G 代表对应训练折 GO 相似度。两轮的 LR 和 XGB 使用相同的五折划分。results/ablation 下 fixed 与 retuned 分别保存搜索记录、各折成绩、汇总和折外预测。status.json 中 state 为 completed 后再读取，difference_from_all 为该组合减全特征的平均 AUROC。运行 `python -m pytest -q` 可重新验证。

## 大候选集与稳健性实验

1. 正式传播完成后运行 `python -m src.recovery`。每折以留出基因和未入选主实验的 12,393 个基因共同排名。按 ID 排除该折拟合基因及独立测试基因，传播仍使用完整无标签图结构。只用拟合折正例构建 GO 与网络传播，在扩大后的集合内重新计算百分位。沿用开发集调参结果。results/recovery 下 candidates_0.csv 至 candidates_4.csv 记录各折排名输入和评分，summary.csv 为五折等权平均。未标记项只作竞争背景，评估目标是找回隐藏的关联记录。各折共享背景，不能将五折命中合并视作独立验证。并列跨越 K 时按名额比例折算。预期随机命中数为 K 乘隐藏正例比例。
2. `python -m src.expression_sensitivity` 在相同五折和固定参数下替换表达特征。absolute 取效应绝对值，fdr_mask 用 BH 校正值筛选但保留原 p 的负对数，age_sex 同时替换回归系数与 p 值，age_sex_fdr 再以其校正值筛选。结果见 results/expression_sensitivity。
3. 确认 recovery 完成后执行 `python -m src.robustness`。permutation 以 3 个独立新种子重复每折 200 次条件置换，固定大候选集和分类器。negative 保持原验证折、正例、模型和置换种子不变，每折使用 10 个新种子重新抽取等量训练负例并重建特征；这些负例可能来自扩展背景，因此只在平衡验证折评价。两组的绝对命中数和 AP 不能直接横比。spearman 和 overlap20 相对各自原始实验计算。results/robustness 中 fold_metrics.csv 为逐折记录，by_seed.csv 为五折均值，summary.csv 为跨种子汇总。确认 status.json 为 completed 后再使用最终结果。

## 独立测试

在开发实验完成后先运行 `python -m src.holdout --freeze`，核对 results/holdout/protocol.json 中的数据、源代码校验值、软件版本、参数及主要比较。随后执行一次 `python -m src.holdout`。该目录保留首次运行记录，程序拒绝重复启动或覆盖。复现实验使用另一个干净的工作副本，保持既定数据和切分不变。

1. 训练使用 cv_go.csv 全部 4,624 个基因，按训练正例重算 GO 特征并与 outer_go.csv 交叉核验。所有测试基因都排除在模型拟合、传播种子和置换池外。基因间的无标签网络关系仍可用。程序保存四个七维分类器，重新载入并校验预测，写出无标签 predictions.csv，登记 sealed.json 后才读取测试标签评价。
2. status.json 为 completed 后读取 summary.csv。auprc 为梯形面积，ap 为平均精确率。Precision、Recall、F1 和混淆矩阵统一按当前候选集评分的中秩百分位 ≥ 0.5 计算，并列保留，供平衡测试集排序比较。native_thresholds.csv 另列分类器默认阈值。排名分数不能解释为致病概率。subgroups.csv 中样本单一类别的组留空。diagnostics.csv 给出传播收敛与回退情况。
3. paired_auc.csv 的 primary 行比较部分联合校正与原始 XGBoost + RWR 融合。按类别分层，同一组基因权重用于各方法，对固定评分重采样 5,000 次，取 AUROC 差值的百分位区间。共享网络产生的基因相关性和重训变异未包含在内。其他比较仅作辅助解释。按课程规则在四个七维分类器中按测试 AUROC 选择 trained_model.pkl，区分测试择优和预先指定的拓展模型。运行 `python -m pytest -q` 复核文件和主要统计结果。

## 最终拓展模型 V7

完成上述首次独立评价后，以下命令可以复现开发集上的四轮分析。已固定最终配置时可直接跳至最后一条命令。

```powershell
python -m src.refine --screen
python -m src.refine
python -m src.weighted
python -m src.adaptive
python -m src.round4
python -m src.final_model
```

前三轮依次比较连续度数校正与融合权重、STRING 边权与重启率、负例集成与分组融合。第四轮在三组五折内比较 27 组融合参数，另设 5、10、20 次集成等固定对照。每次只使用当前拟合基因构建 GO 参考、传播种子和置换池。开发结果按顺序保存在 results 下的 refinement、weighted、adaptive、round4 目录。

最终方案采用第四轮 bags20 配置，20 个负例重抽分类器使用相同正例，线性 STRING 权重，重启率 0.5，200 次分层置换。分组逻辑融合的输入包括集成评分、除以度数平方根的传播评分、联合校正评分和直接正例邻居数除以度数平方根。四个分量转为正态分位，网络信息缺失时相应输入置零。分组切点为 1 和 16，收缩强度为 10。四折交叉拟合得到融合系数。

results/final_v7 保存单独的拓展模型及原测试集补充评价，首次结果保留在 results/holdout。运行脚本拒绝覆盖已有方案。补充评价沿用原测试基因，不能作为新的独立验证。程序先核对模型重载和排名，再按原顺序配对评价。summary.csv 分列 AUROC、梯形 AUPRC 和 AP，paired_auc.csv 记录 5,000 次分层配对重采样的 AUROC 差值区间。

仅加载可信的本地模型。模型包包含分类器、系数、训练参考 ID、固定网络中未拟合节点的特征与原始传播分量。调用时传入完整候选集合，集合变化会改变排名分位，不能分批独立打分再拼接。下例复现补充评价的预测。

```python
import pickle
from src.final_model import FILE, OUT, predict
from src.features.fusion import read

with FILE.open("rb") as f:
    model = pickle.load(f)
scores = predict(model, read(OUT / "predictions.csv").index)
```

执行 `python -m pytest -q` 检查输出。数据、模型包和日志只保存在本地。
