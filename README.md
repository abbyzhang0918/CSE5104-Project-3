# CSE 5104 Project 3 Execution Instructions

Use Python 3.11 and run the commands from the project folder. The notebook reads the included `data/winequality-red.csv`. On Mac, install the OpenMP runtime for XGBoost with `brew install libomp`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
python -m jupyterlab Project_3_Wine_Quality.ipynb
```
