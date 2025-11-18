import numpy as np
import keras
from keras.models import Sequential
from keras.layers import Dense
from keras.callbacks import ModelCheckpoint, EarlyStopping
from keras.optimizers import Nadam

def build_model(input_dim, output_dim):
    model = Sequential()

    model.add(Dense(200, input_shape=(input_dim,), activation='relu',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))
    model.add(Dense(180, activation='relu',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))
    model.add(Dense(180, activation='relu',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))
    model.add(Dense(160, activation='relu',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))
    model.add(Dense(160, activation='relu',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))
    model.add(Dense(160, activation='relu',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))
    model.add(Dense(160, activation='relu',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))
    model.add(Dense(100, activation='relu',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))
    model.add(Dense(output_dim, activation='tanh',
                   kernel_initializer=keras.initializers.glorot_normal(seed=42)))

    model.compile(loss='mse', optimizer='Nadam',
                 metrics=['mean_squared_error'])

    return model


def train_model(dim, data_file, model_save_path):
    data = np.load(data_file)
    X_train = data['train_input']
    y_train = data['train_output']
    X_val = data['val_input']
    y_val = data['val_output']
    input_dim = dim**2
    output_dim = dim**2

    model = build_model(input_dim, output_dim)
    
    checkpoint = ModelCheckpoint(
        model_save_path,
        monitor='val_mean_squared_error',
        save_best_only=True,
        mode='min',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_mean_squared_error',
        mode='min',
        patience=200,
        verbose=1
    )
    
    print(f"Training model...")
    history = model.fit(
        X_train, y_train,
        batch_size=100,
        epochs=2000,
        validation_data=(X_val, y_val),
        callbacks=[checkpoint, early_stop],
        verbose=2
    )
    
    return model, history

