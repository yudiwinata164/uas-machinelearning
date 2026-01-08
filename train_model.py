import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("dataset/data_balita.csv")

# Rename
df.columns = ['umur', 'jenis_kelamin', 'tinggi', 'status_gizi']

print(df.head())

df.info()

print(df['status_gizi'].value_counts())

# Encoding
le_gender = LabelEncoder()
le_status = LabelEncoder()

df['jenis_kelamin'] = le_gender.fit_transform(df['jenis_kelamin'])
df['status_gizi'] = le_status.fit_transform(df['status_gizi'])

print(df.head())

# Pisahkan fitur dan target
X = df[['umur', 'jenis_kelamin', 'tinggi']]
y = df['status_gizi']

# Normalisasi
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("x_train :", X_train.shape)
print("x_test   :", X_test.shape)


# Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)
print("Training selesai tanpa error.")

# Evaluasi
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# Simpan model
joblib.dump(model, "model/model_status_gizi.pkl")
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(le_status, "model/label_status.pkl")
joblib.dump(le_gender, "model/label_gender.pkl")