# Clustering Algorithm Comparison

Compare four clustering algorithms on built-in datasets or your own CSV data.

## Install

```bash
pip install -r requirements.txt
```

## Run

Run all algorithms or one algorithm:

```bash
python evaluate_all_models.py
python evaluate_mw_kmeans.py
python evaluate_classic_kmeans.py
python evaluate_dca.py
python evaluate_gk_rdca.py
```

Built-in datasets: Iris, Wine, Breast Cancer, and Yeast. The first Yeast run
downloads data from [OpenML](https://www.openml.org/d/181) and requires internet.
Use `--dataset iris` (or `wine`, `cancer`, `yeast`, `all`) to select data.

## Evaluate a CSV

```bash
python evaluate_all_models.py --dataset-url "https://example.com/data.csv" --target-column class
python evaluate_all_models.py --dataset-url "https://example.com/data.csv" --no-target --n-clusters 3
python evaluate_gk_rdca.py --dataset-file data\bankVN80k.csv --target-column cluster_group
```

All evaluators accept a local file via `--dataset-file` (`--data-file` alias)
or a direct CSV URL. The last column is the target by default; for unlabeled
data, use `--no-target --n-clusters`. CSV, TSV, semicolon, and pipe delimiters
are supported. Numeric values are median-imputed, categorical values are
mode-imputed and one-hot encoded, and features are scaled to `[0, 1]`.

## Results

The combined evaluator saves `results/all_models_results.csv` and
`results/all_models_results.png`. Use `--name` to change both names, or
`--output` and `--plot` to set paths individually.

Silhouette is reported for all datasets. When labels are available, Accuracy,
Precision, Recall, and F1 are also reported. Silhouette uses a reproducible
sample of 2,000 rows for larger datasets. Algorithm initializations are chosen
by their clustering objective, not by the labels. Use `--n-init` to set the
number of IP-DCA restarts.

## Research sources and benchmark datasets

The built-in datasets above are separate from the benchmark datasets reported
in the papers. Dataset notation is `objects x features / clusters`.

- **bankVN80k:** Adapted from the
  [Synthetic Banking Customer Dataset (80,000 Records)](https://github.com/lykhai2512/AI_Visualization_Helper/blob/main/AI_Vis_Helper/src/data/About-Dataset.txt).
  The upstream [CSV](https://github.com/lykhai2512/AI_Visualization_Helper/blob/main/AI_Vis_Helper/src/data/bank_churn_dataset_80k.csv)
  is documented as synthetic and generated programmatically; this project uses
  a reduced version for clustering with the `cluster_group` label.
- **IP-DCA, GK-DCA, and GK-RDCA:** Le Thi Hoai An, Le Hoai Minh, and Pham
  Dinh Tao, "New and efficient DCA based algorithms for minimum sum-of-squares
  clustering," *Pattern Recognition* 47 (2014), 388-401,
  [doi:10.1016/j.patcog.2013.07.012](https://doi.org/10.1016/j.patcog.2013.07.012).
  Benchmarks: Pima 768x8/2, Yeast 1484x8/10, ADN 3186x60/3, Vote 435x16/2,
  Lympho 148x18/4, Waveform 5000x40/3, Papillon 23x4/4, Iris 150x4/3,
  Ionosphere 315x34/3, Wine 178x13/3, Breast 683x9/2, Statlog 4435x36/6,
  Glass 214x10/6, and Comp 3891x10/3. The paper's table lists 14 datasets.
- **MSSC by DC programming and DCA:** Le Thi Hoai An and Pham Dinh Tao,
  "Minimum Sum-of-Squares Clustering by DC Programming and DCA," ICIC 2009,
  LNAI 5755, 327-340. Benchmarks: Papillon 23x4/5, Iris 150x4/3,
  Gene 384x17/5, Vote 435x16/2, ADN 3186x60/3, Yeast 2945x15/16,
  Serum 517x12/8, and Human Cancer 60x768/9.
- **MW-K-means:** YanPing Zhao and XiaoLai Zhou, "K-means Clustering Algorithm
  and Its Improvement Research," *Journal of Physics: Conference Series*
  1873 (2021), 012074,
  [doi:10.1088/1742-6596/1873/1/012074](https://doi.org/10.1088/1742-6596/1873/1/012074).
  Benchmarks: Iris 150x4/3, Wine 178x13/3, and Haberman 306x3/2.
