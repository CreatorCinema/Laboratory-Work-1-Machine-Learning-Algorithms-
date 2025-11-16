import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, \
    f1_score
from sklearn.datasets import make_classification
import time
import warnings

warnings.filterwarnings('ignore')

# Настройка визуализации
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

print("СБОР ДАННЫХ")
print("---------------------------")

# Генерация тестовых данных
np.random.seed(42)
n_samples = 1000
n_features = 5

# Создание синтетического датасета
X, y = make_classification(
    n_samples=n_samples,
    n_features=n_features,
    n_informative=3,
    n_redundant=2,
    n_clusters_per_class=1,
    random_state=42
)

# Преобразование в DataFrame
feature_names = [f'Сенсор_{i + 1}' for i in range(n_features)]
df = pd.DataFrame(X, columns=feature_names)
df['Состояние'] = y  # 0 - Норма, 1 - Критическое

print(f"Размерность данных: {df.shape}")
print(f"Количество классов: {len(np.unique(y))}")
print(f"Распределение классов:\n{df['Состояние'].value_counts()}\n")

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Обучающая выборка: {X_train.shape[0]} samples")
print(f"Тестовая выборка: {X_test.shape[0]} samples")

# Смотрим что получилось при разделении
plt.figure(figsize=(15, 10))

# Распределение по признакам
plt.subplot(2, 3, 1)
sns.boxplot(data=df[feature_names])
plt.title('Распределение показаний сенсоров')
plt.xticks(rotation=45)

# Распределение целевой переменной
plt.subplot(2, 3, 2)
sns.countplot(x='Состояние', data=df)
plt.title('Распределение состояний системы')

# Матрица корреляций
plt.subplot(2, 3, 3)
correlation_matrix = df[feature_names].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
plt.title('Матрица корреляций сенсоров')

plt.tight_layout()
plt.show()

print("РАЗРАБОТКА С АКЦЕНТОМ НА ЭФФЕКТИВНОСТЬ")
print("-----------------------------------------")

# Нормализация данных
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Нормализованные данные - StandardScaler")

# Базовая модель
base_model = KNeighborsClassifier(n_neighbors=5)
base_model.fit(X_train_scaled, y_train)
y_pred_base = base_model.predict(X_test_scaled)
base_accuracy = accuracy_score(y_test, y_pred_base)

print(f"Базовая модель (при k=5) создана")
print(f"Точность этой модели: {base_accuracy:.4f}\n")

print("ОПТИМИЗАЦИЯ ГИПЕРПАРАМЕТРОВ")
print("------------------------------")

# Параметры для поиска
param_grid = {
    'n_neighbors': range(1, 31),
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan', 'minkowski']
}

print("делаем с помощью GridSearchCV...")
start_time = time.time()

grid_search = GridSearchCV(
    KNeighborsClassifier(),
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)
grid_time = time.time() - start_time

print(f"GridSearch выпалнен за {grid_time:.2f} сек")
print(f"Лучшие параметры: {grid_search.best_params_}")
print(f"Лучшая точность: {grid_search.best_score_:.4f}\n")

print("делаем с помощью RandomizedSearchCV...")
start_time = time.time()

random_search = RandomizedSearchCV(
    KNeighborsClassifier(),
    param_grid,
    n_iter=50,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

random_search.fit(X_train_scaled, y_train)
random_time = time.time() - start_time

print(f"RandomizedSearch выпалнен за {random_time:.2f} сек")
print(f"Лучшие параметры: {random_search.best_params_}")
print(f"Лучшая точность: {random_search.best_score_:.4f}\n")

best_model = grid_search.best_estimator_

# Предсказания
y_pred = best_model.predict(X_test_scaled)
y_pred_proba = best_model.predict_proba(X_test_scaled)

# Метрики
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("МЕТРИКИ КАЧЕСТВА:")
print(f"точность :{accuracy:.4f}")
print(f"полнота:{recall:.4f}")
print(f"F1-Score:{f1:.4f}")

cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5, scoring='accuracy')
print(f" расчитанная кросс-валидация:   {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})\n")

print("ВИЗУАЛИЗАЦИЯ")
print("------------------------------")

from sklearn.inspection import permutation_importance

print("Расчет важности")
perm_importance = permutation_importance(
    best_model, X_test_scaled, y_test, n_repeats=10, random_state=42
)

# Визуализация важности
plt.figure(figsize=(15, 5))

plt.subplot(1, 2, 1)
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': perm_importance.importances_mean
}).sort_values('importance', ascending=True)

plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.title('Важность признаков')
plt.xlabel('Важность')

from sklearn.decomposition import PCA

plt.subplot(1, 2, 2)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train_scaled)

# Обучаем k-NN на PCA-признаках для визуализации
knn_pca = KNeighborsClassifier(n_neighbors=best_model.n_neighbors)
knn_pca.fit(X_pca, y_train)

# Создаем meshgrid для отрисовки границы решений
h = 0.02
x_min, x_max = X_pca[:, 0].min() - 0.5, X_pca[:, 0].max() + 0.5
y_min, y_max = X_pca[:, 1].min() - 0.5, X_pca[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

Z = knn_pca.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.RdYlBu)
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_train,
                      cmap=plt.cm.RdYlBu, edgecolors='black')
plt.colorbar(scatter)
plt.title('Граница решений k-NN (2D PCA)')
plt.xlabel('Главная компонента 1')
plt.ylabel('Главная компонента 2')

plt.tight_layout()
plt.show()

print("РЕЗУЛЬТАТЫ:")
print(f"Лучшие гиперпараметры: {grid_search.best_params_}")
print(f"Улучшение точности: {((accuracy - base_accuracy) / base_accuracy * 100):.1f}%")
print(f"Время оптимизации: {grid_time:.2f} сек")


# Сохранение модели и результатов
import joblib

results = {
    'model': best_model,
    'scaler': scaler,
    'feature_names': feature_names,
    'best_params': grid_search.best_params_,
    'accuracy': accuracy,
    'feature_importance': feature_importance
}

joblib.dump(results, 'knn_cyber_physical_model.pkl')
print("\n✓ Модель и результаты сохранены в файл 'knn_cyber_physical_model.pkl'")