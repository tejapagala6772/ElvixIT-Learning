# Instagram Fake Message Detection & Auto-Moderation (Streamlit + VS Code)

This starter shows how to:
- Train a lightweight text classifier (`TF-IDF + LogisticRegression`) for fake/spam message detection.
- Run an interactive Streamlit app to test single or bulk messages.
- (Optional) Use Instagram Graph API to **hide or delete comments** on your own posts (Business/Creator accounts).

> **Note:** Instagram does **not** currently allow deleting other people's Direct Messages via API. You *can* moderate comments via the Graph API. Keep automations compliant with Meta's policies & your local laws.

## Project Structure
```
ig_fake_msg_project/
├── app/
│   ├── ig_api.py
│   └── streamlit_app.py
├── config/
│   └── config.yaml
├── data/
│   └── sample_messages.csv
├── models/                # saved model/vectorizer go here
├── outputs/               # metrics and logs
├── src/
│   └── train.py
├── requirements.txt
└── README.md
```

## Quickstart
1) Create & activate a virtual env (Python 3.10+ recommended) and install deps:
   ```bash
   pip install -r requirements.txt
   ```
2) Train the baseline model:
   ```bash
   python src/train.py
   ```
   This saves `models/model.pkl` and `models/vectorizer.pkl`.
3) Run the Streamlit app:
   ```bash
   streamlit run app/streamlit_app.py
   ```
4) (Optional) Instagram Comment Moderation
   - Set an environment variable `IG_ACCESS_TOKEN` (long‑lived Page token with `instagram_manage_comments`).
   - In the app, go to the "Instagram Moderation" section and paste a **comment_id** to hide/delete.

## Data Format
The training script expects a CSV with columns:
- `text` (the message)
- `label` (values: `real` or `fake`)

See `data/sample_messages.csv` for an example.