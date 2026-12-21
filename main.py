"""阶段 0：验证环境、数据路径和图形输出，不训练模型。"""
import logging
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent


def inventory(folder):
    """递归查找文件，兼容解压后文件夹与文件同名的情况。"""
    return sorted(p for p in folder.rglob("*") if p.is_file())


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    for name in ("logs", "data/processed", "results/figures", "results/models",
                 "results/tables", "results/predictions", "report"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            ROOT / "logs/setup.log", encoding="utf-8")])
    files = inventory(ROOT / cfg["raw"])
    if not files:
        logging.warning("No local data found. See README.md.")
        return
    for p in files:
        logging.info("%s: %d bytes", p.relative_to(ROOT), p.stat().st_size)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    ax.barh([str(p.relative_to(ROOT / cfg["raw"])) if p.name != p.parent.name
             else p.name for p in files], [p.stat().st_size / 1e6 for p in files],
            color="#237778")
    ax.set(xlabel="File size (MB)", title="Local data inventory")
    fig.savefig(ROOT / "results/figures/inventory.png")
    plt.close(fig)
    logging.info("Stage 0 complete: %d files", len(files))


if __name__ == "__main__":
    main()
