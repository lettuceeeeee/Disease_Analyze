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
