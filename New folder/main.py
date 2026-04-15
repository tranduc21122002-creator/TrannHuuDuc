import pandas as pd
from underthesea import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
import matplotlib.pyplot as plt

# ======================
# 1. LOAD DATA
# ======================
data = pd.read_csv("synthetic_train.csv")

# Chỉ lấy 2 cột cần thiết
data = data[['sentence', 'sentiment']]
data.columns = ['text', 'label']

print("\n=== DATASET OVERVIEW ===")
print(data.head())

# ======================
# 2. PREPROCESS
# ======================
def preprocess(text):
    text = str(text).lower()
    return word_tokenize(text, format="text")

data['text'] = data['text'].apply(preprocess)

# ======================
# 3. LABEL DISTRIBUTION
# ======================
print("\n=== LABEL DISTRIBUTION ===")
print(data['label'].value_counts())

# ======================
# 4. TRAIN TEST SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    data['text'],
    data['label'],
    test_size=0.3,
    random_state=42,
    stratify=data['label']
)

# ======================
# 5. TF-IDF
# ======================
vectorizer = TfidfVectorizer(max_features=5000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ======================
# 6. NAIVE BAYES
# ======================
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
y_pred_nb = nb_model.predict(X_test_vec)

# ======================
# 7. LOGISTIC REGRESSION
# ======================
lr_model = LogisticRegression(max_iter=300)
lr_model.fit(X_train_vec, y_train)
y_pred_lr = lr_model.predict(X_test_vec)

# ======================
# 8. EVALUATION
# ======================
print("\n===== NAIVE BAYES RESULTS =====")
acc_nb = accuracy_score(y_test, y_pred_nb)
print("Accuracy:", acc_nb)
print(classification_report(y_test, y_pred_nb))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_nb))

print("\n===== LOGISTIC REGRESSION RESULTS =====")
acc_lr = accuracy_score(y_test, y_pred_lr)
print("Accuracy:", acc_lr)
print(classification_report(y_test, y_pred_lr))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr))

# ======================
# 9. TEST NEW SENTENCES
# ======================
samples = [
    "Trường rất tốt và hiện đại",
    "Dịch vụ quá tệ",
    "Bình thường không có gì nổi bật"
]

samples_processed = [preprocess(s) for s in samples]
samples_vec = vectorizer.transform(samples_processed)

predictions = lr_model.predict(samples_vec)

print("\n===== TEST NEW DATA =====")
for s, p in zip(samples, predictions):
    print(f"{s} → {p}")

# ======================
# 10. ALL-IN-ONE CHART
# ======================

# Tính metrics
precision_nb = precision_score(y_test, y_pred_nb, average='macro')
recall_nb = recall_score(y_test, y_pred_nb, average='macro')
f1_nb = f1_score(y_test, y_pred_nb, average='macro')

precision_lr = precision_score(y_test, y_pred_lr, average='macro')
recall_lr = recall_score(y_test, y_pred_lr, average='macro')
f1_lr = f1_score(y_test, y_pred_lr, average='macro')

# Gom metrics
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-score']

nb_scores = [acc_nb, precision_nb, recall_nb, f1_nb]
lr_scores = [acc_lr, precision_lr, recall_lr, f1_lr]

x = np.arange(len(metrics))
width = 0.35

plt.figure()

plt.bar(x - width/2, nb_scores, width, label='Naive Bayes')
plt.bar(x + width/2, lr_scores, width, label='Logistic Regression')

plt.xticks(x, metrics)
plt.ylabel('Score')
plt.title('Model Comparison (All Metrics)')
plt.legend()

# Hiển thị số
for i in range(len(metrics)):
    plt.text(x[i] - width/2, nb_scores[i] + 0.01, f"{nb_scores[i]:.2f}", ha='center')
    plt.text(x[i] + width/2, lr_scores[i] + 0.01, f"{lr_scores[i]:.2f}", ha='center')

plt.ylim(0, 1)
plt.grid(axis='y')

plt.show()
