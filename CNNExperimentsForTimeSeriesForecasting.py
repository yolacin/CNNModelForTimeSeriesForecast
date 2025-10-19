"this is an instance code for training a CNN model for the data of the station 716241."

# data paths...

data_path_for_option_2 = "data_path_for_option_2" # change this according to your path where your data exists.
x_train_data_path_for_option_2_stat_716241 = data_path_for_option_2 + "proc_BS_x_train_top_k_30_W_22_station_716241.npy"
y_train_data_path_for_option_2_stat_716241 = data_path_for_option_2 + "y_train_top_k_30_W_22_station_716241.npy"

x_test_data_path_for_option_2_stat_716241 = data_path_for_option_2 + "proc_BS_x_test_top_k_30_W_22_station_716241.npy"
y_test_data_path_for_option_2_stat_716241 = data_path_for_option_2 + "y_test_top_k_30_W_22_station_716241.npy"

# loading the data...
import numpy as np

X_train = np.load(x_train_data_path_for_option_2_stat_716241)
y_train = np.load(y_train_data_path_for_option_2_stat_716241)

X_test = np.load(x_test_data_path_for_option_2_stat_716241)
y_test = np.load(y_test_data_path_for_option_2_stat_716241)

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from datetime import datetime

# ---- Google Drive base directory ----
BASE_DIR = "BASE_DIR" #change this directory for saving all the results of the experiments.

os.makedirs(BASE_DIR, exist_ok=True)

GLOBAL_CSV = os.path.join(BASE_DIR, "all_experiments.csv")

# ================================================================
# Helper functions
# ================================================================

def create_experiment_folder(station, option):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join(BASE_DIR, f"{timestamp}_station{station}_{option}")
    os.makedirs(folder, exist_ok=True)
    return folder

def save_model_summary(model, folder):
    with open(os.path.join(folder, "model_summary.txt"), "w") as f:
        model.summary(print_fn=lambda x: f.write(x + "\n"))

def save_model_config(model, folder):
    config = {
        "model_config": model.get_config(),
        "optimizer_config": model.optimizer.get_config()
    }
    with open(os.path.join(folder, "model_config.json"), "w") as f:
        json.dump(config, f, indent=4)

def save_results(folder, params, metrics):
    with open(os.path.join(folder, "results.txt"), "w") as f:
        f.write("=== Hyperparameters ===\n")
        for k, v in params.items():
            f.write(f"{k}: {v}\n")
        f.write("\n=== Results ===\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.4f}\n" if isinstance(v, (int, float)) else f"{k}: {v}\n")

def save_history_plot(history, folder):
    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.plot(history.history["mae"], label="Train MAE")
    plt.plot(history.history["val_mae"], label="Val MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.legend()
    plt.title("MAE")

    plt.subplot(1,2,2)
    plt.plot(history.history["mape"], label="Train MAPE")
    plt.plot(history.history["val_mape"], label="Val MAPE")
    plt.xlabel("Epoch")
    plt.ylabel("MAPE (%)")
    plt.legend()
    plt.title("MAPE")

    plt.tight_layout()
    plt.savefig(os.path.join(folder, "history.png"))
    plt.close()

def save_history_json(history, folder):
    history_dict = history.history
    with open(os.path.join(folder, "history.json"), "w") as f:
        json.dump(history_dict, f, indent=4)

def update_global_csv(params, metrics, folder):
    row = {**params, **metrics, "folder": folder}
    if not os.path.exists(GLOBAL_CSV):
        df = pd.DataFrame([row])
    else:
        df = pd.read_csv(GLOBAL_CSV)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(GLOBAL_CSV, index=False)

# ================================================================
# Main Experiment Function
# ================================================================

def run_experiment(X_train, y_train, X_test, y_test, station, option):

    folder = create_experiment_folder(station, option)

    # --- Hyperparameters ---
    params = {
        "station": station,
        "option": option,
        "optimizer": "adam",
        "batch_size": 128,
        "epochs": 100,
        "kernel_sizes": [(8,8), (1,3), (1,3)],
        "filters": [16, 32, 64],
        "dense_units": [40, 1]
    }

    # --- Build Model ---
    model = models.Sequential([
        layers.Input(shape=(4, 100, 23)),
        layers.Conv2D(params["filters"][0], params["kernel_sizes"][0], activation="relu", padding="same"),
        layers.MaxPooling2D((2,1)),

        layers.Conv2D(params["filters"][1], params["kernel_sizes"][1], activation="relu", padding="same"),
        layers.MaxPooling2D((1,2)),

        layers.Conv2D(params["filters"][2], params["kernel_sizes"][2], activation="relu", padding="same"),
        layers.GlobalAveragePooling2D(),

        layers.Dense(params["dense_units"][0], activation="relu"),
        layers.Dense(params["dense_units"][1])
    ])

    model.compile(
        optimizer=params["optimizer"],
        loss=tf.keras.losses.MeanAbsoluteError(),
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
            tf.keras.metrics.MeanAbsolutePercentageError(name="mape")
        ]
    )

    checkpoint_path = os.path.join(folder, "best_model.keras")
    checkpoint = callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor="val_mae",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    # --- Train ---
    history = model.fit(
        X_train, y_train,
        epochs=params["epochs"],
        batch_size=params["batch_size"],
        validation_split=0.2,
        shuffle=True,
        callbacks=[checkpoint],
        verbose=1
    )

    # --- Reload best model ---
    best_model = tf.keras.models.load_model(checkpoint_path)

    # --- Evaluate ---
    train_loss, train_mae, train_mape = best_model.evaluate(X_train, y_train, verbose=0)
    test_loss, test_mae, test_mape = best_model.evaluate(X_test, y_test, verbose=0)

    metrics = {
        "train_mae": train_mae,
        "train_mape": train_mape,
        "test_mae": test_mae,
        "test_mape": test_mape,
        "epochs_ran": len(history.history["mae"])
    }

    # --- Save artifacts ---
    save_model_summary(best_model, folder)
    save_model_config(best_model, folder)
    save_results(folder, params, metrics)
    save_history_plot(history, folder)
    save_history_json(history, folder)
    update_global_csv(params, metrics, folder)

    print(f"✅ Experiment saved in: {folder}")
    return folder

run_experiment(X_train, y_train, X_test, y_test, "716241", "2")
