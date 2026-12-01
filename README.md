# Customer Intelligence & Predictive Marketing Analytics (2015–2017)

## Historical professional case study
AIG · APAC. Original technologies: IBM SPSS Statistics and SPSS Modeler.

Customer segmentation using K-means and hierarchical clustering; predictive modelling for purchase, cross-sell/upsell, churn, campaign response and lifetime value; product-channel sequencing aligned with customer segments. Results supported customer targeting, campaigns, product development and pricing in collaboration with Sales, CRM and Product Towers.

Source: author’s résumé and retrospective confirmation, December 2026. Original code, data, model outputs and exact deployment dates are unavailable. The period is the employment period, not a verified go-live date. No historical accuracy or commercial uplift is asserted.

## Architecture
Historical conceptual flow: Customer data → SPSS segmentation and predictive models → product-channel sequencing → commercial decisions.

Modern independent reference: Synthetic customer features → train/test split → clustering and predictive models → SHAP, gains and transition analysis → targeting explorer.

## Run
```bash
python -m pip install -r requirements.txt
python demo/analysis.py
python -m unittest discover -s demo -v
```
Open `notebooks/reference.ipynb` in Jupyter (install Jupyter separately). Generated CSVs and `results.json` are included. [Interactive demonstration](https://desmondjialiangloh.github.io/customer-intelligence-demo.html).

## Evaluation and limitations
2,400 synthetic customers; 1,800 train and 600 held out using a random customer split. Features precede simulated outcomes conceptually; no actual longitudinal validation. Scaling, PCA and clustering fit on training only. Ward is training-only; K-means assigns held-out customers. Four binary targets use logistic and XGBoost; CLV is a synthetic regression target, not a discounted actuarial lifetime value. SHAP uses 100 held-out records, mean absolute raw model contributions (log-odds for classifiers). Transition probabilities are descriptive training-only sequences, not causal recommendations. No calibration, fairness or production suitability claim.

| Target | Logistic ROC AUC | XGBoost ROC AUC |
|---|---:|---:|
| purchase | 0.803 | 0.790 |
| cross_sell | 0.752 | 0.730 |
| churn | 0.818 | 0.808 |
| response | 0.817 | 0.798 |
