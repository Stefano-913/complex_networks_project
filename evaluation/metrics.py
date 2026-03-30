import pandas as pd
import numpy as np

from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from scipy.stats import bootstrap

def calculate_accuracy(predictions, labels):

    predictions = pd.Series(predictions)
    labels = pd.Series(labels)

    accuracy = accuracy_score(y_pred = predictions, y_true=labels, normalize=True)

    conf_interval_acc = bootstrap((predictions,labels),
                           lambda x,y : np.mean(x==y),
                           method="percentile",
                           paired=True,
                           vectorized=False).confidence_interval
    
    return {"metric":accuracy, "confidence":conf_interval_acc._asdict()}

def calculate_avg_f1(predictions, labels):

    predictions = pd.Series(predictions)
    labels = pd.Series(labels)

    average_f1 = f1_score(labels, predictions, average = 'weighted')

    conf_interval_f1=bootstrap((predictions,labels),
                                lambda x,y :f1_score(x,y,average='weighted'),
                                method="percentile",
                                paired=True,
                                vectorized=False).confidence_interval
    
    return {"metric":average_f1, "confidence":conf_interval_f1._asdict()}


def calculate_singular_f1s(predictions, labels):

    predictions = pd.Series(predictions)
    labels = pd.Series(labels)

    singular_f1s = f1_score(labels, predictions, average = None)

    conf_interval_f1s=[]
    for label in labels.unique():

        label_indices = labels[labels==label].index
        conf_interval_f1s.append(bootstrap((predictions[label_indices], labels[label_indices]),
                                 lambda x,y : f1_score(x,y,average="weighted"),
                                 method="percentile",
                                 paired=True,
                                 vectorized=False).confidence_interval)

    return {"metric":singular_f1s, "confidence":conf_interval_f1s}

def calculate_matthews_coeff(predictions, labels):

    predictions = pd.Series(predictions)
    labels = pd.Series(labels)

    matthews_coeff=matthews_corrcoef(labels, predictions)

    conf_interval_matt=bootstrap((predictions,labels),
                           lambda x,y : matthews_corrcoef(x,y),
                           method="percentile",
                           paired=True,
                           vectorized=False).confidence_interval
    
    return {"metric":matthews_coeff, "confidence":conf_interval_matt._asdict()}


def compute_metrics(predictions, labels):
    return {'accuracy': calculate_accuracy(predictions, labels),
            'f1_score': calculate_avg_f1(predictions, labels),
            'singular_f1_scores': calculate_singular_f1s(predictions, labels),
            'matthews': calculate_matthews_coeff(predictions, labels)}



def conf_inter_format(metric, low, high, prec=3):
    half = float((high - low) / 2.0)
    return f"{float(metric):.{prec}f} ± {half:.{prec}f}"

def df_metrics(predictions, labels, feature_name, main_df = pd.DataFrame(), data_merge_type="", dataset_name=""):
    metrics = compute_metrics(predictions, labels)
    row = {"merge_type": data_merge_type, "dataset": dataset_name, "feature": feature_name}

    for metric_name, value in metrics.items():
        metric = value["metric"]
        confidence = value["confidence"]

        user_classif = {-1:"anti",0:"neut",+1:"pro"}

        if isinstance(metric, np.ndarray):
            vector_metric = np.asarray(metric, dtype=float)
            conf_list = confidence if isinstance(confidence, (list, tuple)) else [None]*len(vector_metric)
            for i, m_component in enumerate(vector_metric):
                conf = conf_list[i]
                low = conf[0]
                high = conf[1]

                if metric_name.startswith("singular_"):
                    metric_name = metric_name.replace("singular_", "", 1)
                row[f"{metric_name}_{user_classif[i-1]}"] = conf_inter_format(m_component, low, high)
        else:
            low = confidence["low"]
            high = confidence["high"]
            row[metric_name] = conf_inter_format(metric, low, high)


    main_df = pd.concat([main_df, pd.DataFrame([row])], ignore_index=True)
    return (metrics, main_df)
