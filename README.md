<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./.github/images/cover-dark.png">
  <img src="./.github/images/cover-light.png" alt="Whale LTV Transformer · Python and PyTorch" width="100%">
</picture>
</p>

How much can the first 14 days of order data tell us about 90-day spending?

**Whale LTV Transformer** explores customer lifetime value prediction with the [Olist Brazilian e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). A shared transformer estimates spending and the probability that a record falls in the top 5% by spend.

[Read the report](notebooks/whale_ltv_transformer_report.ipynb) · [Model](src/models/transformer.py) · [Baselines](src/models/baselines.py) · [Configuration](configs/transformer.yaml)

## What the targets mean

- **Input.** Up to three events in the first 14 days, starting at the first purchase. Each event records item price plus freight, days since the first purchase and position in the sequence.
- **Spend.** Total value through day 90, including the initial 14 days. This is a fixed window and includes spend already visible to the model.
- **High value.** The label is positive at or above the 95th percentile of spend in the prepared dataset.

The [preparation code](src/data_prep.py) groups by `customer_id`, which [Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) assigns separately to each order. Repeat purchases by the same shopper have a shared `customer_unique_id`. The current grouping therefore misses repeat orders, and joining items to payments can count some items more than once. Treat the results as an experiment with order data.

## Run a short training pass

From a terminal on macOS or Linux, start with Python 3.11.

```sh
git clone https://github.com/juanfranceschini/whale-ltv-transformer.git
cd whale-ltv-transformer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
```

Extract the [Olist CSVs](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/`. The sequence builder needs the customers, orders, order items and order payments files with their original names.

```sh
python -m src.data_prep
python -m src.train training.accelerator=cpu training.max_epochs=1 data.num_workers=0 evaluation.run_baselines=false
```

The first command writes `data/processed/customer_sequences.parquet`. The second trains for one epoch and runs evaluation. Look in `models/checkpoints/` for saved weights and `models/test_results.yaml` for the evaluation output.

## Explore the experiment

- Run `python -m src.train` for the full configuration, including baseline comparisons.
- [The data module](src/models/datamodule.py) builds the train, validation and test splits. [The training loop](src/train.py) sets up loss monitoring, checkpoints and early stopping.
- Run `python -m pytest` for the [tests](tests). The [installation guide](INSTALLATION.md) also covers editable installs and notebooks.

[MIT license](LICENSE) · [More projects by Juan Franceschini](https://github.com/juanfranceschini)
