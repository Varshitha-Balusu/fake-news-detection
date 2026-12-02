# Fake News Detection with Self-Training

A small demonstration project that classifies news article text as **fake** or **real** using TF-IDF features and logistic regression. The training script hides part of the labeled training set, adds high-confidence pseudo-labels in two rounds, and reports validation performance. A Streamlit app lets a user paste text and see the model prediction.

> This is a text classifier, not a fact-checking system. Its predictions reflect patterns in its dataset and do not establish whether a claim is true.

## Run locally

1. Create a `data` folder and put `trainingdata.csv`, `validation.csv`, and `test.csv` inside it. Each CSV needs `text` and `label` columns. Labels must be `fake` or `real`.
2. Create and activate a virtual environment, then install dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Train and launch the app:

   ```bash
   python train.py
   streamlit run app.py
   ```

4. To evaluate once on the held-out test set:

   ```bash
   python evaluate.py
   ```

## Results from this run

- Validation accuracy: **98.4%** (6,639 articles)
- Test accuracy: **98.9%** (6,641 articles)
- Test confusion matrix, rows actual and columns predicted (`fake`, `real`):

  | Actual \ Predicted | Fake | Real |
  |---|---:|---:|
  | Fake | 3,377 | 51 |
  | Real | 23 | 3,190 |

These figures describe performance on this dataset split. Similarity between examples or source-related patterns in the dataset can make scores look stronger than performance on new, current news.

## Deploy

See [DEPLOY.md](DEPLOY.md) for GitHub and Streamlit Community Cloud steps. Include `app.py`, `requirements.txt`, and `artifacts/fake_news_model.joblib` in the deployment repository. Do not upload the CSV data or `.venv`.
