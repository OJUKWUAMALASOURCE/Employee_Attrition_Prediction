## Employee attrition risk app

An interactive Streamlit app built from the project's final model. It shows which employees may be at risk of leaving and what is driving the risk.

**Live app:** [paste your Streamlit link here](https://your-app-name.streamlit.app)

### What you can do

- **Check one employee:** answer a short form and see a Low, Medium or High risk result, the main reasons behind it, and a "what if" test (for example, no overtime).
- **Check many employees:** upload a CSV, get a ranked list, and download the results.
- **What the data shows:** compare attrition rates by group and see how well the model works.

### Run it on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app needs the dataset in the `data/` folder (`WA_Fn-UseC_-HR-Employee-Attrition.csv`). If it is missing, the app shows an upload box.

### Files

| File | Purpose |
|---|---|
| `app.py` | The Streamlit app |
| `requirements.txt` | Python packages to install |
| `.streamlit/config.toml` | Colours and theme |
| `data/` | The IBM HR attrition dataset |

### About the model

- Logistic Regression classifier with class weights, trained when the app starts using the same steps as the notebook (80/20 stratified split, random state 42).
- High risk means a score of 0.58 or more, the cut-off chosen in the notebook.
- On the held-out test set: ROC-AUC about 0.82, 30 of 47 leavers caught, 46% of flagged employees really left.

### Limitations

- The dataset is fictional (IBM's sample HR data), so the app demonstrates a method, not real company behaviour.
- The score is a ranking, not the exact chance that someone will leave.
- It shows patterns, not causes.
- About half of the employees flagged as high risk would have stayed anyway.
- Do not use a score alone to make decisions about a person.
