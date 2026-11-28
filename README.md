# NYC taxi fare ANN

This project uses the ANN and preprocessing approach in `NYC taxi.ipynb`. The target is `fare_amount`, the historical base fare.

## Run the Streamlit app in VS Code

Use the Python 3.12 virtual environment configured for this workspace:

```powershell
.\.venv312\Scripts\Activate.ps1
python --version
python -m pip install -r requirements.txt
```

In VS Code, select `.venv312` as the notebook kernel. The trained files are already in `ann_output_comple1`. To regenerate them, run the data preparation and ANN cells in `NYC taxi.ipynb` through its ANN evaluation, then run the new **Save the ANN model and preprocessing pipeline for Streamlit** cell at the bottom. You can skip the later Optuna/XGBoost comparison cells for this app. That cell saves:

- `ann_output_comple1/taxi_fare_ann.keras` — the Keras neural network
- `ann_output_comple1/preprocessing_pipeline.pkl` — the fitted sklearn `ColumnTransformer` pipeline
- `ann_output_comple1/metrics.json` — held-out test metrics
- `ann_output_comple1/feature_metadata.json` — target and feature names

The model in this folder was trained using the notebook's 500,000-row sampling and cleaning workflow, the notebook's feature columns and one-hot preprocessing, and its four-hidden-layer ANN with early stopping. The sample was drawn in chunks to avoid loading the entire 1.85 GiB CSV into memory; it is a seeded sample without replacement, though it may not select the exact same row indices as `DataFrame.sample` in the notebook.

Then start the app from the VS Code terminal:

```powershell
python -m streamlit run app.py
```

The app predicts base fare only. It needs an estimated trip duration and both pickup and drop-off coordinates. The model was trained on January 2015 data, so treat estimates as a project demonstration rather than current official taxi prices.
