import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc
import streamlit as st

def plot_conf_mat(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4,4))
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig

def plot_roc_curve(y_true, y_proba):
    # y_proba can be shape (n,) or (n,2) - handle both
    if y_proba is None:
        fig = plt.figure(); plt.text(0.5,0.5,"No probability scores available", ha="center"); return fig
    if hasattr(y_proba[0], "__len__") and len(y_proba.shape) == 2 and y_proba.shape[1] > 1:
        scores = y_proba[:,1]
    else:
        scores = y_proba
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0,1],[0,1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig

def display_score(score, name="Score"):
    st.metric(label=name, value=f"{score:.4f}" if isinstance(score, float) else str(score))
