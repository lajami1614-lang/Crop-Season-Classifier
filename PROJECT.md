Crop season classifier (Kharif/Rabi/Zaid) from monthly weather. College mini project.
Python: pandas, scikit-learn, requests, joblib, matplotlib, streamlit.

Data: real only, NASA POWER daily point API (community=AG, format=JSON), 2005-2024.
Cities: Nagpur, Pune, Indore, Lucknow, Ludhiana, Jaipur.
Parameters: T2M, T2M_MAX, T2M_MIN, PRECTOTCORR, RH2M. Treat -999 as missing.
Labels: Kharif = Jun-Oct, Rabi = Nov-Mar, Zaid = Apr-May.
Never use month, date, year or city as model features (data leakage).

Rules: do only the step I ask. Short, simple code. No tests, no extra files
or features. Do not run code or open a browser; give me the command.
Reply in under 5 lines.