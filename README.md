# GPU job scheduling: ML vs heuristic vs hybrid

Final-year project. Simulates GPU jobs from Microsoft's Philly trace and compares how long they wait under different schedulers.

## Run it

```
pip install pandas numpy scikit-learn pyarrow matplotlib jupyter
python -m experiments.compare
python -m analysis.model_comparison
python -m experiments.threshold_sweep
```

Then run `analysis/figures.ipynb` to draw the figures.

The data is already in `data/`, so there is nothing to download. `analysis/explore.ipynb` cleans the raw trace and exports these parquet files.

To re-run `analysis/explore.ipynb`, download the raw trace from the [Microsoft Philly traces](https://github.com/msr-fiddle/philly-traces) repo and extract it into `trace-data/`. The notebook reads `trace-data/cluster_job_log` and `trace-data/cluster_machine_list`. Nothing else needs the raw trace.

## Data credit

Raw trace from the [Microsoft Philly traces](https://github.com/msr-fiddle/philly-traces) (CC BY 4.0, see `LICENSE`).
