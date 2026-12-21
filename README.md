# Disease Analyze

阿尔茨海默病关联基因优先排序课程设计。阶段 0 完成环境配置与本地文件清点，尚未训练模型。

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

- DISEASES 文本挖掘 full 版。已有 filtered 版需核对。
- STRING 人类互作网络 v11.5。
- GEO GSE33000 表达矩阵及 GPL4372 平台注释。
- GO 人类功能注释 goa_human.gaf.gz。

原始数据、课程文件、本地输出和编辑器配置默认不进入版本库。后续阶段仅发布经检查的结果。
