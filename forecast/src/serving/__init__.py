"""
Model serving: train/persist a signal model and serve it over HTTP.

This packages the same scikit-learn direction model used by the backtest
strategies (``src.ml``) behind a small FastAPI app, so a trained model can be
queried as a service. It does not change or improve the model — it ships it.

Modules:
    model_store -- train, save, load, and predict-from-prices
    app         -- FastAPI application (/health, /predict, /model)
"""
