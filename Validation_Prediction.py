#Importing the required modules
import pandas as pd
import numpy as np
from data_cleaningand_featureengineering import EPOCH
from model_training import model, x

FEATURE_COLS = list(x.columns)


def add_date_features(d):
    d = d.copy()
    d['date'] = pd.to_datetime(d['date'])
    d['day_index'] = (d['date'] - EPOCH).dt.days.astype(float)
    doy = d['date'].dt.dayofyear
    d['doy_sin'] = np.sin(2 * np.pi * doy / 365.25)
    d['doy_cos'] = np.cos(2 * np.pi * doy / 365.25)
    dow = d['date'].dt.dayofweek
    d['dow_sin'] = np.sin(2 * np.pi * dow / 7)
    d['dow_cos'] = np.cos(2 * np.pi * dow / 7)
    return d.drop(columns=['date'])


def prepare(d):
    d = d.copy()
    d['weight'] = d['weight'].abs()
    d = add_date_features(d)

    return d.reindex(columns=FEATURE_COLS)



val = pd.read_csv("validation.csv")
val_pred = model.predict(prepare(val))

template = pd.read_csv("validation-predictions-template.csv")
out = template[["load_id"]].merge(
    pd.DataFrame({"load_id": val["load_id"], "predicted_rate": val_pred}),
    on="load_id", how="left",
)
assert out["predicted_rate"].notna().all(), "missing predictions for some load_id"
assert list(out.columns) == ["load_id", "predicted_rate"]
assert len(out) == 12000
out.to_csv("validation_predictions.csv", index=False)
print("Wrote validation_predictions.csv:", out.shape)

dec = pd.read_csv("december-chart-inputs.csv")
dec_pred = model.predict(prepare(dec.drop(columns=["predicted_rate"])))
dec["predicted_rate"] = dec_pred
dec.to_csv("december_chart_inputs_completed.csv", index=False)
print("Wrote december_chart_inputs_completed.csv:", dec.shape)

print()
print("Now run the scorer:")
print("python score.py --predictions validation_predictions.csv "
      "--december-predictions december_chart_inputs_completed.csv")
