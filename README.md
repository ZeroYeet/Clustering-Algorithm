# Clustering Algorithm Comparison

This project compares four clustering algorithms on built-in datasets or your
own tabular CSV data.

## Install

```bash
pip install -r requirements.txt
```

## Run benchmarks

Run all algorithms or a single one:

```bash
python evaluate_all_models.py
python -m evaluate_mw_kmeans
python -m evaluate_classic_kmeans
python -m evaluate_dca
python -m evaluate_gk_rdca
```

The built-in datasets are Iris, Wine, Breast Cancer Wisconsin, and Yeast.
Yeast is downloaded from OpenML on the first run, so an internet connection is
required.

Select one dataset with `--dataset`:

```bash
python evaluate_all_models.py --dataset iris
python -m evaluate_classic_kmeans --dataset wine
```

## Use your own CSV

Provide a local file or a direct HTTP(S) download URL:

```bash
python evaluate_all_models.py --dataset-file data/my_data.csv --target-column class
python evaluate_all_models.py --dataset-url "https://example.com/data.csv" --target-column class
```

The URL option also accepts `--data-url`. By default, the last column is used
as the target; select another column by name or zero-based index with
`--target-column`. For data without labels, use `--no-target` and set the
cluster count with `--n-clusters`:

```bash
python evaluate_all_models.py --dataset-file data/my_data.csv --no-target --n-clusters 3
```

CSV, TSV, semicolon, and pipe delimiters are supported. Numeric features are
median-imputed; categorical features are mode-imputed and one-hot encoded.
Features are scaled to `[0, 1]`, and columns clearly named as IDs are excluded.
Use `--no-header` for headerless files if automatic detection is ambiguous.
Excel files, archives, and images are not supported.

## Results

The combined evaluator writes `results/all_models_results.csv` and
`results/all_models_results.png` by default. Use `--name` to choose both names,
or `--output` and `--plot` to set their paths individually. Missing output
directories are created automatically.

Silhouette is the primary clustering score and does not require labels. It is
computed on the full dataset up to 2,000 rows, and on a fixed sample for larger
datasets. When labels are available, Accuracy, Precision, Recall, and F1 are
also reported; these are blank for unlabeled data. ARI and NMI are not reported.

## Algorithm notes

- MW-K-means uses `MinPts = ceil(beta * N)`; `theta` scales neighborhood radius
  `epsilon`. It treats low-density points as noise unless configured otherwise.
- IP-DCA supports multiple restarts via `--n-init` and keeps the run with the
  lowest DCA-penalized objective.
- GK-RDCA implements the Gaussian-kernel DCA approach.
- Classic K-means uses the project's implementation and defaults to 10
  initializations.

Initializations are selected using each algorithm's clustering objective, not
ground-truth labels; a better objective does not guarantee a better Silhouette
score or accuracy.

## Data sources and references

Built-in datasets: [Iris](https://archive.ics.uci.edu/dataset/53/iris),
[Wine](https://archive.ics.uci.edu/dataset/109/wine),
[Breast Cancer Wisconsin](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic),
and [Yeast](https://www.openml.org/d/181) (OpenML dataset 181).

The local `bankVN80k` dataset is excluded from external-source citations.

1. Le Thi Hoai An and Pham Dinh Tao. “Minimum Sum-of-Squares Clustering by DC
   Programming and DCA.” *Emerging Intelligent Computing Technology and
   Applications*, 2009. [doi:10.1007/978-3-642-04020-7_35](https://doi.org/10.1007/978-3-642-04020-7_35)
2. Le Thi Hoai An, Le Hoai Minh, and Pham Dinh Tao. “New and efficient DCA
   based algorithms for minimum sum-of-squares clustering.” *Pattern
   Recognition*, 2014. [doi:10.1016/j.patcog.2013.07.012](https://doi.org/10.1016/j.patcog.2013.07.012)
3. YanPing Zhao and XiaoLai Zhou. “K-means Clustering Algorithm and Its
   Improvement Research.” *Journal of Physics: Conference Series*, 2021.
   [doi:10.1088/1742-6596/1873/1/012074](https://doi.org/10.1088/1742-6596/1873/1/012074)
