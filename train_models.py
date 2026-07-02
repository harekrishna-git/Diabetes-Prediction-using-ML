import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report

# Load dataset
df = pd.read_csv(r"C:\Users\deepa\OneDrive\Desktop\diabetes.csv",
                  names=['preg','glucose','bp','skin','insulin','bmi','pedigree','age','class'])

# Replace zero values
for col in ['glucose','bp','skin','insulin','bmi']:
    df[col] = df[col].replace(0, df[col].mean())

X = df.drop('class', axis=1)
Y = df['class']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=5)

# Models
knn = KNeighborsClassifier(n_neighbors=3)
lr = LogisticRegression(max_iter=1000)
dt = DecisionTreeClassifier()
rf = RandomForestClassifier(random_state=3)

models = {
    "KNN": knn,
    "LR": lr,
    "DT": dt,
    "RF": rf
}

accuracy = {}
conf_matrices = {}

for name, model in models.items():
    model.fit(X_train, Y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(Y_test, pred)
    accuracy[name] = round(acc*100,2)

    cm = confusion_matrix(Y_test, pred)
    conf_matrices[name] = cm

    print(f"\n{name} Confusion Matrix:\n{cm}")
    print(classification_report(Y_test, pred))

    joblib.dump(model, name+"_model.pkl")

joblib.dump(accuracy, "accuracy.pkl")
joblib.dump(conf_matrices, "confusion_matrices.pkl")

print("Models, accuracy & confusion matrices saved")