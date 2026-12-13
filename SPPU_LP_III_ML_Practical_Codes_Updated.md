# SPPU LP-III – ML Practical Codes

## 1. Uber Fare Prediction – Linear Regression and Random Forest
Dataset: `uber.csv`

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

df = pd.read_csv("uber.csv").dropna()
df = df[df.fare_amount > 0]

# Remove outliers using IQR
q1 = df.fare_amount.quantile(0.25)
q3 = df.fare_amount.quantile(0.75)
iqr = q3 - q1
df = df[(df.fare_amount >= q1-1.5*iqr) &
        (df.fare_amount <= q3+1.5*iqr)]

# Correlation
print(df.select_dtypes("number").corr())

X = df[["pickup_longitude", "pickup_latitude",
        "dropoff_longitude", "dropoff_latitude",
        "passenger_count"]]
y = df["fare_amount"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

models = [LinearRegression(),
          RandomForestRegressor(n_estimators=50, random_state=42)]

for model in models:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(type(model).__name__)
    print("R2:", r2_score(y_test, pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
```

## 2. Bank Customer Churn – Neural Network
Dataset: `Churn_Modelling.csv`

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("Churn_Modelling.csv")
df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1)
df = pd.get_dummies(df, drop_first=True)

X = df.drop("Exited", axis=1)
y = df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model = MLPClassifier(hidden_layer_sizes=(64, 32),
                      max_iter=300, early_stopping=True,
                      random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))
print("Confusion Matrix:\\n", confusion_matrix(y_test, pred))
```

## 3. K-Nearest Neighbors – Diabetes
Dataset: `diabetes.csv`; target column: `Outcome`

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score

df = pd.read_csv("diabetes.csv")
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)
print("Confusion Matrix:\\n", confusion_matrix(y_test, pred))
print("Accuracy:", acc)
print("Error Rate:", 1-acc)
print("Precision:", precision_score(y_test, pred))
print("Recall:", recall_score(y_test, pred))
```

## 5. Gradient Descent – Find Local Minimum
**Function:** `y = (x + 3)^2`  
**Starting point:** `x = 2`

```python
def f(x):
    return (x+3)**2

def df(x):
    return 2*(x+3)

x = 2
lr = 0.1

for i in range(100):
    x = x - lr * df(x)

print("Minimum x:", round(x, 4))
print("Minimum y:", round(f(x), 4))
```

**Expected output:**
```text
Minimum x: -3.0
Minimum y: 0.0
```

## 4. K-Means Clustering – Sales Dataset and Elbow Method
Dataset: `sales_data_sample.csv`

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("sales_data_sample.csv", encoding="latin1")
X = df[["QUANTITYORDERED", "PRICEEACH", "SALES", "MSRP"]]
X = StandardScaler().fit_transform(X)

wcss = []
for k in range(1, 11):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X)
    wcss.append(model.inertia_)

plt.plot(range(1, 11), wcss, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

# Change 3 if the elbow graph suggests another value
model = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X)
print(df[["SALES", "Cluster"]].head())
```
