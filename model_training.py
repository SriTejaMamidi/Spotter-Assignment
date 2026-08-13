#Importing the required modules
from data_cleaningand_featureengineering import *
import xgboost as xgb
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error

#Giving the inputs
x = df.drop(columns=["posted_rate", "load_id"])
y = df["posted_rate"]

#Making proper columns for preprocessing
cat_cols = x.select_dtypes(exclude="number").columns
num_cols = x.select_dtypes(include="number").columns

#Splitting the data using the day_index column for training and validation of the model
sort_idx = x["day_index"].sort_values().index
split_point = int(len(sort_idx) * 0.8)
train_idx, test_idx = sort_idx[:split_point], sort_idx[split_point:]

# Correctly select training and testing sets
x_train, x_test = x.loc[train_idx], x.loc[test_idx]
y_train, y_test = y.loc[train_idx], y.loc[test_idx]

#Preprocessing the model
preprocess = ColumnTransformer(transformers=[
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_cols)
])

#Training the model
model = Pipeline(steps=[
    ("preprocessor", preprocess),
    ("mod", xgb.XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:absoluteerror",  
        random_state=42,
        verbosity=0,
        n_jobs=-1
    ))
])

#Fitting the model and predicting
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
y_train_pred = model.predict(x_train)

#Checking for accuracy and precision for model
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
mape = (abs((y_test - y_pred) / y_test)).mean() * 100
print(f"Holdout (time-based, XGBoost MAE): MAE={mae:.2f}  RMSE={rmse:.2f}  MAPE={mape:.2f}%")
print("Done")
