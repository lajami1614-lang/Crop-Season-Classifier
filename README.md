# Crop Season Classifier

A machine learning web app that predicts the Indian crop season (**Kharif**, **Rabi**, or **Zaid**) from monthly weather readings.

## Data Source
Daily weather data (2005–2024) from the [NASA POWER](https://power.larc.nasa.gov/) API (`community=AG`) for Nagpur, Pune, Indore, Lucknow, Ludhiana, and Jaipur.

## How to Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```
