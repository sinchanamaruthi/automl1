import os, pandas as pd
BASE = os.path.dirname(__file__)
SAMPLE_REGISTRY = [
    {"id":"iris", "title":"Iris (Classification)", "short":"Classic iris flower dataset", "local":"demo_datasets/iris.csv", "type":"tabular"},
    {"id":"diabetes", "title":"Diabetes (Regression)", "short":"Diabetes dataset as regression demo", "local":"demo_datasets/diabetes.csv", "type":"tabular"},
    {"id":"mnist", "title":"MNIST (Image)", "short":"Handwritten digits (image classification demo)", "local":None, "type":"image"}
]

def load_sample(sample_id):
    ent = next((s for s in SAMPLE_REGISTRY if s["id"]==sample_id), None)
    if ent is None:
        raise ValueError("Unknown sample id")
    if ent["local"] is None:
        return ent["id"]
    path = os.path.join(BASE, ent["local"])
    return pd.read_csv(path)
