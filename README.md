# Traffic Accident Analysis Pipeline

This repository contains a traffic accident data analysis and modeling pipeline built with Python. It includes data preparation, exploratory analysis, model training, and a Streamlit application for interactive use.

## Repository Structure

- `app/`
  - `app.py` - Streamlit app entry point for the traffic analysis interface.
- `data/`
  - `raw/` - Raw traffic accident dataset(s).
  - `processed/` - Prepared data files used for training, validation, and testing.
- `models/`
  - Stored model metadata and artifacts.
- `notebooks/`
  - `01_eda.ipynb` - Exploratory data analysis.
  - `02_data_preparation.ipynb` - Data cleaning and preprocessing pipeline.
  - `03_model_training.ipynb` - Model training and evaluation.
- `src/`
  - `data/traffic_data_prep_pipeline.py` - Data preparation pipeline code.
  - `eda/traffic_eda_pipeline.py` - EDA pipeline code.
  - `models/traffic_model_pipeline.py` - Training and model pipeline code.
- `requirements.txt` - Python dependencies.

## Setup

1. Create a Python virtual environment:

   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Run the Streamlit app

```bash
streamlit run app\app.py
```

### Run the notebooks

Open the notebooks in `notebooks/` using Jupyter or VS Code:

- `01_eda.ipynb`
- `02_data_preparation.ipynb`
- `03_model_training.ipynb`

## Notes

- Keep `data/` and `models/` under version control only if the files are required for reproducibility.
- Use `.gitignore` to avoid committing local environment files and generated artifacts.

## License

This project does not include a license file. Add one if you plan to share or distribute the code.
