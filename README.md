# Listening at Scale: Detecting Customer Dissatisfaction in Fashion E-Commerce Reviews

An end-to-end NLP pipeline, built in a Jupyter Notebook, that flags unhappy customers from their written clothing reviews and shows what they are unhappy about.

## Problem
Online fashion companies receive far more reviews than staff can read. Complaints are often noticed only after returns and refund requests arrive. This project predicts whether a customer is dissatisfied from the review title and text, so the customer-experience team can respond early.

## Dataset
Women's E-Commerce Clothing Reviews (Kaggle):
https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

- 23,486 reviews and 10 columns in the raw file
- 22,636 reviews after removing missing text and duplicates
- Label: dissatisfied = the customer did not recommend the product (18.1% of reviews)
- The notebook downloads the data automatically with `kagglehub`, so you do not need to download it yourself.

## Pipeline
1. Data collection and cleaning
2. Text normalisation (keeps negation words such as "not" and "never")
3. Feature engineering: word and character TF-IDF combined with `FeatureUnion`
4. Model comparison with 5-fold cross-validation: Dummy baseline, Complement Naive Bayes, Logistic Regression, Linear SVM
5. Decision-threshold tuning (0.313) to improve recall on dissatisfied customers
6. Evaluation on a held-out 20% test set
7. Model interpretation and error analysis
8. Aspect analysis (fit, fabric, quality, style, price) and a reusable `analyse_review` function

## Results (held-out test set)
| Model | Recall | F1 | ROC-AUC |
|---|---|---|---|
| Linear SVM (tuned threshold 0.313) | 0.826 | 0.769 | 0.955 |

Quality and fabric problems appear most strongly in dissatisfied reviews.

## How to run
1. Clone the repository:
   ```
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Start Jupyter and open `SAINADH.ipynb`:
   ```
   jupyter notebook
   ```
4. Run all cells (Kernel > Restart & Run All). A fixed random seed (42) keeps results repeatable.

The notebook also runs in Google Colab.

## Files
- `SAINADH.ipynb`: full pipeline, from data download to the final prediction function
- `requirements.txt`: Python libraries needed

## Limitations
- One retailer, one product category and one language
- Labels come from the "recommend" flag, which can be noisy
- Keyword-based aspect tags have not been manually validated
- Evaluated on a single train/test split

## Author
SAINADH
