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
