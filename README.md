# SlotSense AI
Educational appointment no-show risk prototype. Uses the booking-only model pipeline developed in Google Colab.

## Setup
1. Copy your trusted `slotsense_model.pkl` and `slotsense_threshold.pkl` exports into this folder (never load arbitrary pickle files).
2. Match scikit-learn, numpy, scipy, pandas and joblib versions to the Colab training environment by running the following in Colab:

```python
from importlib.metadata import version
for package in ['scikit-learn','numpy','scipy','pandas','joblib']:
    print(f'{package}=={version(package)}')
```
Replace the corresponding lines in requirements.txt with the printed versions. Use the same Python minor version where feasible.
3. Local run: `python -m pip install -r requirements.txt` then `python -m streamlit run app.py`.
4. Or upload the folder contents and model exports to a GitHub repository and deploy `app.py` using https://share.streamlit.io/.

The overview contains only aggregate statistics computed from the supplied CSV using the cleaning rules from the notebook. No patient-level dataset is needed for deployment. Do not use real patient information in this public demo. Scores and intervention recommendations are not clinically validated. Business impact estimates are hypothetical.
