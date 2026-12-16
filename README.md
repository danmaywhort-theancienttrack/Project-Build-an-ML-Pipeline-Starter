# Predicting nightly Airbnb prices in New York City

[GitHub repository](https://github.com/danmaywhort-theancienttrack/Project-Build-an-ML-Pipeline-Starter) · [Weights & Biases project](https://wandb.ai/danmaywhort-western-governors-university/nyc_airbnb) · [Release 1.0.1](https://github.com/danmaywhort-theancienttrack/Project-Build-an-ML-Pipeline-Starter/releases/tag/1.0.1)

A property manager receiving weekly batches of listings needs a repeatable way to estimate nightly prices. This pipeline validates each batch before training a random forest on comparable NYC listings. The selected model's predictions differed from listed prices by **$33.85 per night on average** on the first sample's held-out test set.

The target is the advertised nightly price in USD. The model does not estimate occupancy or revenue. The workflow supports weekly retraining and runs on demand.

## Pipeline and data quality

[![W&B lineage from raw listings through cleaning, validation, splitting, training and held-out evaluation](images/pipeline_lineage.png)](images/pipeline_lineage.png)

*Select the graph to see the full-size W&B lineage for the original production model.*

MLflow orchestrates the steps in separate Conda environments. Hydra reads [config.yaml](config.yaml) and accepts command-line overrides. Weights & Biases (W&B) tracks run metrics and versions the datasets and models.

| Step | Processing and output |
|---|---|
| Download | Register the selected CSV as `sample.csv`. See the [exploratory notebook](src/eda/eda.ipynb) for data exploration. |
| Clean | Use pandas to retain prices from $10 through $350, parse review dates and, from 1.0.1 onward, filter coordinates. Save `clean_sample.csv`. |
| Validate | Six [pytest checks](src/data_check/test_data.py) cover column names and order, boroughs, coordinates, borough distribution, row count and prices. A failure stops the pipeline before splitting. |
| Split | Reserve 20% as `test_data.csv`. Save the remaining 80% as `trainval_data.csv`. Training reserves 20% of that file for validation. Both splits use borough stratification and seed 42. |
| Train | Fit a scikit-learn pipeline that handles missing values, encodes room type and borough, and extracts TF-IDF features from listing titles. Export preprocessing and the fitted regressor together as `random_forest_export` in MLflow format. |
| Evaluate manually | After model selection, evaluate the version marked `prod` against its held-out test set. This step is excluded from the default run. |

## Model selection on `sample1.csv`

I compared the baseline with four Hydra search runs using the same validation split. Mean absolute error (MAE) measures the average size of a pricing error in dollars. Lower is better. R² measures the proportion of price variation explained by the model.

| W&B run | Maximum depth | Trees | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|
| **[young-sound-6](https://wandb.ai/danmaywhort-western-governors-university/nyc_airbnb/runs/mhjx8r4j)** | **15** | **100** | **$34.1276** | **0.5519** |
| faithful-fire-10 | 50 | 200 | $34.1843 | 0.5506 |
| woven-pond-9 | 50 | 100 | $34.1963 | 0.5501 |
| prime-energy-8 | 10 | 200 | $34.4046 | 0.5463 |
| generous-plasma-7 | 10 | 100 | $34.4319 | 0.5456 |

The baseline had the lowest validation MAE, beating the runner-up by about six cents per night with half as many trees. I retained depth 15 and 100 trees as defaults and assigned the `prod` alias to `random_forest_export:v0`.

| Evaluation | MAE | R² |
|---|---:|---:|
| Validation | $34.13 | 0.5519 |
| [Held-out test](https://wandb.ai/danmaywhort-western-governors-university/nyc_airbnb/runs/0wlfsj5x) | $33.85 | 0.5641 |

The test MAE was $0.28 lower than validation MAE. The small gap suggests comparable performance on this split. Performance on future weeks and listings outside the training price range remains unverified.

## What changed with the second batch

[Release 1.0.0](https://github.com/danmaywhort-theancienttrack/Project-Build-an-ML-Pipeline-Starter/releases/tag/1.0.0) stopped on `sample2.csv` when `test_proper_boundaries` found one out-of-bounds listing. The other five checks passed.

[Release 1.0.1](https://github.com/danmaywhort-theancienttrack/Project-Build-an-ML-Pipeline-Starter/releases/tag/1.0.1) added a filter in [basic cleaning](src/basic_cleaning/run.py) for longitude −74.25 to −73.50 and latitude 40.50 to 41.20, inclusive. All six existing checks passed on the cleaned batch. The [new training run](https://wandb.ai/danmaywhort-western-governors-university/nyc_airbnb/runs/lsn5gj4v) recorded **$32.42 validation MAE and 0.5799 R²**. The new validation set contains different listings, so these scores alone cannot establish that the new model is better.

## Run the project

Use Git, Conda and a W&B account with write access to your own project. I ran the pipeline on Ubuntu under WSL. The [environment](environment.yml) specifies Python 3.13.

```bash
git clone https://github.com/danmaywhort-theancienttrack/Project-Build-an-ML-Pipeline-Starter.git
cd Project-Build-an-ML-Pipeline-Starter
conda env create -f environment.yml
conda activate nyc_airbnb_dev
wandb login
```

### First run in a fresh W&B project

Start with the default `sample1.csv`. The distribution check needs a reference artifact before the remaining steps can run.

```bash
mlflow run . -P steps=download,basic_cleaning
```

In W&B, open **Artifacts → clean_sample → clean_sample.csv** and add the alias `reference` to the cleaned first sample. Keep it on this version when processing later batches. The check requires borough distribution KL divergence below 0.2 bits relative to this reference.

```bash
mlflow run . -P steps=data_check,data_split,train_random_forest
```

After setup, `mlflow run .` runs all five default steps. To repeat the four-run search, use the first sample's training split.

```bash
mlflow run . -P steps=train_random_forest \
  -P hydra_options="modeling.random_forest.max_depth=10,50 modeling.random_forest.n_estimators=100,200 -m"
```

### Evaluate the selected model

Sort training runs by ascending validation MAE. Open the winning run's output artifact and add the alias `prod`. Run the evaluation **before switching batches** because the default test input is `test_data.csv:latest`.

```bash
mlflow run . -P steps=test_regression_model
```

If a later batch has already updated `latest`, use the matching test version. For the original model in this project's W&B history, that version is `test_data.csv:v0`.

```bash
mlflow run . -P steps=test_regression_model \
  -P hydra_options="artifacts.test_input=test_data.csv:v0"
```

### Reproduce the release comparison

Use the same W&B project and first-sample reference for both commands. The first command is expected to stop at the geographic check.

```bash
mlflow run https://github.com/danmaywhort-theancienttrack/Project-Build-an-ML-Pipeline-Starter.git \
  -v 1.0.0 -P hydra_options="etl.sample='sample2.csv'"
```

Run the patched release separately to validate the cleaned data and train a new model.

```bash
mlflow run https://github.com/danmaywhort-theancienttrack/Project-Build-an-ML-Pipeline-Starter.git \
  -v 1.0.1 -P hydra_options="etl.sample='sample2.csv'"
```

## Future improvements

- Log counts and reasons for excluded listings so a large increase in rejected records triggers investigation.
- Compare MAE by borough, room type and price band to identify where the average hides larger errors.
- Evaluate successive weekly batches in chronological order and compare the forest with a simple median-price baseline.
- Record the matching test artifact version with each model so repeat evaluations remain tied to the original split.

## Acknowledgments and license

Built from [Udacity's ML pipeline starter project](https://github.com/udacity/Project-Build-an-ML-Pipeline-Starter). See [LICENSE.txt](LICENSE.txt).

