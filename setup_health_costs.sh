#!/usr/bin/env bash
set -e

echo "==> Instalando dependencias (tensorflow, pandas, numpy, scikit-learn, matplotlib)..."
python3 - <<'PY'
import importlib, subprocess, sys
for p in ["tensorflow","pandas","numpy","scikit-learn","matplotlib"]:
    try:
        import importlib as _il; _il.import_module(p)
        print(p, "OK")
    except Exception:
        print("Instalando", p, "...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", p])
PY

echo "==> Descargando dataset de ejemplo (insurance.csv) si no existe..."
if [ ! -f insurance.csv ]; then
  wget -q https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv -O insurance.csv || true
fi

echo "==> Creando script health_costs_regression.py..."
cat > health_costs_regression.py <<'PY'
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

def load_data():
    """
    Carga el dataset:
      - Prioriza 'insurance.csv' (tiene 'charges'), lo normaliza a 'expenses'.
      - Si existe 'health_costs.csv' o 'expenses.csv' también lo soporta.
      - Si no hay dataset, crea uno sintético para smoke test.
    """
    candidates = ["insurance.csv", "health_costs.csv", "expenses.csv"]
    path = next((p for p in candidates if os.path.exists(p)), None)

    if path is None:
        # dataset sintético mínimo (solo para correr localmente si no bajó el CSV)
        rng = np.random.default_rng(7)
        n = 1338
        df = pd.DataFrame({
            "age": rng.integers(18, 65, size=n),
            "sex": rng.choice(["female","male"], size=n),
            "bmi": rng.normal(30, 6, size=n).clip(15, 53),
            "children": rng.integers(0, 5, size=n),
            "smoker": rng.choice(["yes","no"], size=n, p=[0.2,0.8]),
            "region": rng.choice(["southwest","southeast","northwest","northeast"], size=n),
        })
        # Regla base + ruido
        base = 250 + df["age"]*50 + (df["bmi"]-25)*120 + df["children"]*400
        smoker_boost = np.where(df["smoker"]=="yes", 12000, 0)
        sex_adj = np.where(df["sex"]=="male", 250, 0)
        noise = rng.normal(0, 2000, size=n)
        df["expenses"] = (base + smoker_boost + sex_adj + noise).clip(0)
        return df

    df = pd.read_csv(path)
    # Normalizar nombres
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # Acepta 'charges' (dataset clásico) o 'expenses' (como pide FCC)
    if "charges" in df.columns and "expenses" not in df.columns:
        df["expenses"] = df.pop("charges")
    if "expenses" not in df.columns:
        raise ValueError("No se encontró la columna 'expenses' ni 'charges' en el dataset.")

    return df

def preprocess(df: pd.DataFrame):
    """
    - One-hot encode de columnas categóricas (object/category).
    - Split 80/20.
    - pop('expenses') para obtener labels, como pide el reto.
    """
    df = df.copy()
    # Detectar categóricas y one-hot
    cat_cols = df.select_dtypes(include=["object","category"]).columns.tolist()
    if "expenses" in cat_cols:
        cat_cols.remove("expenses")
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Dividir 80/20
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # Separar etiquetas con pop (requisito)
    train_labels = train_df.pop("expenses")
    test_labels  = test_df.pop("expenses")

    return train_df, test_df, train_labels, test_labels

def build_model(input_shape):
    """
    Modelo Keras para regresión:
      - Normalization layer adaptado a las features
      - 2 capas densas con ReLU + dropout suave
      - Salida lineal
    """
    normalizer = layers.Normalization(axis=-1)
    # Se adapta externamente (lo haremos en main con el train_df)

    model = models.Sequential([
        normalizer,
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.1),
        layers.Dense(64, activation="relu"),
        layers.Dense(1)  # salida lineal
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"]
    )
    return model, normalizer

def train_and_eval():
    df = load_data()
    train_df, test_df, train_labels, test_labels = preprocess(df)

    model, normalizer = build_model(input_shape=(train_df.shape[1],))
    # Adaptar normalizer con datos de entrenamiento
    normalizer.adapt(np.array(train_df, dtype=np.float32))

    # Callbacks para converger y evitar overfitting
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_mae", patience=20, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_mae", factor=0.5, patience=6, verbose=1, min_lr=1e-5),
    ]

    history = model.fit(
        train_df, train_labels,
        validation_split=0.2,
        epochs=500,
        batch_size=32,
        verbose=2,
        callbacks=callbacks
    )

    print("\n==> Evaluación en test set")
    loss, mae = model.evaluate(test_df, test_labels, verbose=0)
    print(f"Test MAE: {mae:.2f}")

    # Predicciones y gráfico
    y_pred = model.predict(test_df, verbose=0).ravel()
    plt.figure(figsize=(6,6))
    plt.scatter(test_labels, y_pred, s=12, alpha=0.7)
    lims = [
        np.min([test_labels.min(), y_pred.min()]),
        np.max([test_labels.max(), y_pred.max()]),
    ]
    plt.plot(lims, lims, '--', linewidth=1)
    plt.xlim(lims); plt.ylim(lims)
    plt.xlabel("Actual expenses")
    plt.ylabel("Predicted expenses")
    plt.title(f"Pred vs Actual (MAE={mae:.0f})")
    plt.tight_layout()
    plt.savefig("pred_vs_true.png", dpi=120)
    print("Gráfico guardado en pred_vs_true.png")

    if mae < 3500:
        print("✅ PASS: MAE < 3500")
    else:
        print("❌ FAIL: MAE >= 3500 (ajusta épocas o arquitectura)")

if __name__ == "__main__":
    train_and_eval()
PY

echo "==> Ejecutando entrenamiento/evaluación..."
python3 health_costs_regression.py

echo
echo "==> Listo."
echo "Archivos relevantes:"
echo "  - health_costs_regression.py"
echo "  - insurance.csv (si se pudo descargar)"
echo "  - pred_vs_true.png"
