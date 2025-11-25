# 1. Import delle librerie
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error


########### LOAD AND PREPROCESS DATA ###########
#---------- 2. Reading of CSV train and test ----------

# Lettura del CSV 3_1
file_path = '../data/reacher3_train_1.csv'
try:
    df3_1_train = pd.read_csv(file_path)
    print("Read df3_1_train")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

file_path = '../data/reacher3_test_1.csv'
try:
    df3_1_test = pd.read_csv(file_path)
    print("Read df3_1_test")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

# Lettura del CSV 3_2
file_path = '../data/reacher3_train_2.csv'
try:
    df3_2_train = pd.read_csv(file_path)
    print("Read df3_2_train")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

file_path = '../data/reacher3_test_2.csv'
try:
    df3_2_test = pd.read_csv(file_path)
    print("Read df3_2_test")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()


# Lettura del CSV 4_1
file_path = '../data/reacher4_train_1.csv'
try:
    df4_1_train = pd.read_csv(file_path)
    print("Read df4_1_train")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

file_path = '../data/reacher4_test_1.csv'
try:
    df4_1_test = pd.read_csv(file_path)
    print("Read df4_1_test")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

# Lettura del CSV 4_2
file_path = '../data/reacher4_train_2.csv'
try:
    df4_2_train = pd.read_csv(file_path)
    print("Read df4_2_train")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

file_path = '../data/reacher4_test_2.csv'
try:
    df4_2_test = pd.read_csv(file_path)
    print("Read df4_2_test")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

# Lettura del CSV 6_1
file_path = '../data/reacher6_train_1.csv'
try:
    df6_1_train = pd.read_csv(file_path)
    print("Read df6_1_train")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

file_path = '../data/reacher6_test_1.csv'
try:
    df6_1_test = pd.read_csv(file_path)
    print("Read df6_1_test")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

# Lettura del CSV 6_2
file_path = '../data/reacher6_train_2.csv'
try:
    df6_2_train = pd.read_csv(file_path)
    print("Read df6_2_train")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

file_path = '../data/reacher6_test_2.csv'
try:
    df6_2_test = pd.read_csv(file_path)
    print("Read df6_2_test")
except FileNotFoundError:
    print("ERROR: File not found. Be sure that the file '{file_path}' exists.")
    exit()

#---------- 3. Combination of similar DataFrames ----------


# Unione dei DataFrame Reacher3 unisce df3_1 e df3_2 nel DataFrame df_reacher3
df_reacher3_train = pd.concat([df3_1_train, df3_2_train], ignore_index=True)
df_reacher3_test = pd.concat([df3_1_test, df3_2_test], ignore_index=True)
print("Created df_reacher3 train and test.")
      
# Unione dei DataFrame Reacher4 Unisce df4_1 e df4_2 nel DataFrame df_reacher4
df_reacher4_train = pd.concat([df4_1_train, df4_2_train], ignore_index=True)
df_reacher4_test = pd.concat([df4_1_test, df4_2_test], ignore_index=True)
print("Created df_reacher4 train and test.")

# Unione dei DataFrame Reacher6 Unisce df6_1 e df6_2 nel DataFrame df_reacher6
df_reacher6_train = pd.concat([df6_1_train, df6_2_train], ignore_index=True)
df_reacher6_test = pd.concat([df6_1_test, df6_2_test], ignore_index=True)
print("Created df_reacher6 train and test.")


#---------- 4. Creation of the Dataset Matrix ----------

# Reacher 3 Columns
X_R3_COLS = ['x', 'y', 'q1', 'q2', 'q3', 'dx', 'dy']
Y_R3_COLS = ['dq1', 'dq2', 'dq3']

# Reacher 4 Columns
X_R4_COLS = ['x', 'y', 'z', 'q1', 'q2', 'q3', 'q4', 'dx', 'dy', 'dz']
Y_R4_COLS = ['dq1', 'dq2', 'dq3', 'dq4']

# Reacher 6 Columns
X_R6_COLS = ['x', 'y', 'z', 'q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'dx', 'dy', 'dz']
Y_R6_COLS = ['dq1', 'dq2', 'dq3', 'dq4', 'dq5', 'dq6']

print("--- BUILDING X and Y MATRICES ---")

# REACHER 3 Matrix
X3_train = df_reacher3_train[X_R3_COLS].values 
Y3_train = df_reacher3_train[Y_R3_COLS].values
print("Reacher 3 Train Matrices Created. X has shape:", X3_train.shape, " Y has shape:", Y3_train.shape)

X3_test = df_reacher3_test[X_R3_COLS].values 
Y3_test = df_reacher3_test[Y_R3_COLS].values
print("Reacher 3 Test Matrices Created. X has shape:", X3_test.shape, " Y has shape:", Y3_test.shape)

# REACHER 4 Matrix
X4_train = df_reacher4_train[X_R4_COLS].values 
Y4_train = df_reacher4_train[Y_R4_COLS].values
print("Reacher 4 Train Matrices Created. X has shape:", X4_train.shape, " Y has shape:", Y4_train.shape)

X4_test = df_reacher4_test[X_R4_COLS].values 
Y4_test = df_reacher4_test[Y_R4_COLS].values
print("Reacher 4 Test Matrices Created. X has shape:", X4_test.shape, " Y has shape:", Y4_test.shape)

# REACHER 6 Matrix
X6_train = df_reacher6_train[X_R6_COLS].values 
Y6_train = df_reacher6_train[Y_R6_COLS].values 
print("Reacher 6 Train Matrices Created. X has shape:", X6_train.shape, " Y has shape:", Y6_train.shape)

X6_test = df_reacher6_test[X_R6_COLS].values 
Y6_test = df_reacher6_test[Y_R6_COLS].values 
print("Reacher 6 Test Matrices Created. X has shape:", X6_test.shape, " Y has shape:", Y6_test.shape)


#---------- 5. Scaling ----------

# Reacher 3 scalers
scalerX3 = StandardScaler()
scalerY3 = StandardScaler()

# Fit on train data and transform
X3_train_s = scalerX3.fit_transform(X3_train)
Y3_train_s = scalerY3.fit_transform(Y3_train)
print("Scaled Reacher 3 Train Data.")

# Transform on test
X3_test_s = scalerX3.transform(X3_test)
Y3_test_s = scalerY3.transform(Y3_test)
print("Scaled Reacher 3 Test Data.")

# Reacher 4 scalers
scalerX4 = StandardScaler()
scalerY4 = StandardScaler()

# Fit on train data and transform
X4_train_s = scalerX4.fit_transform(X4_train)
Y4_train_s = scalerY4.fit_transform(Y4_train)
print("Scaled Reacher 4 Train Data.")

# Transform on test
X4_test_s = scalerX4.transform(X4_test)
Y4_test_s = scalerY4.transform(Y4_test)
print("Scaled Reacher 4 Test Data.")

# Reacher 6 scalers
scalerX6 = StandardScaler()
scalerY6 = StandardScaler()

# Fit on train data and transform
X6_train_s = scalerX6.fit_transform(X6_train)
Y6_train_s = scalerY6.fit_transform(Y6_train)
print("Scaled Reacher 6 Train Data.")

# Transform on test
X6_test_s = scalerX6.transform(X6_test)
Y6_test_s = scalerY6.transform(Y6_test)
print("Scaled Reacher 6 Test Data.")

########### DATA LOADING AND PREPROCESSING COMPLETE ###########

########### MODEL DEFINITION ###########

n_inputs = X3_train_s.shape[1]
print("Number of inputs:", n_inputs)
n_outputs = Y3_train_s.shape[1] 
print("Number of outputs:", n_outputs)

model3 = keras.Sequential([
    keras.layers.Input(shape=(n_inputs,)),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(n_outputs)  
])

model3.summary()

############ MODEL COMPILE ###########

model3.compile(
    optimizer = keras.optimizers.Adam(learning_rate=0.001),
    loss = 'mse',
    metrics = ['mae']
)

############ MODEL TRAINING ###########
history3 = model3.fit(
    X3_train_s, Y3_train_s,
    validation_split = 0.2, 
    epochs = 100,
    batch_size = 64,
    verbose = 1
)
############ LEARNING CURVES ###########

plt.plot(history3.history['loss'], label='Train Loss')
plt.plot(history3.history['val_loss'], label='Val Loss')
plt.legend()
plt.title("Reacher3 - Loss curve")
plt.show()

############# MODEL EVALUATION ###########

test_loss, test_mae = model3.evaluate(X3_test_s, Y3_test_s)
print("Test loss:", test_loss)
print("Test MAE:", test_mae)

############ PREDICTION AND SCALING ###########

Y3_pred_s = model3.predict(X3_test_s)
Y3_pred = scalerY3.inverse_transform(Y3_pred_s)
Y3_test_real = scalerY3.inverse_transform(Y3_test_s)

############# RMSE CALCULATION ###########

rmse = np.sqrt(mean_squared_error(Y3_test_real, Y3_pred))
print("Test RMSE:", rmse)

############ PLOTTING PREDICTIONS VS TRUE VALUES ###########

for i in range(3):
    plt.figure(figsize=(10,5))
    plt.plot(Y3_test_real[:300,i], label=f'True dq{i+1}')
    plt.plot(Y3_pred[:300,i], label=f'Pred dq{i+1}')
    plt.legend()
    plt.title(f"Reacher3 – dq{i+1} predictions vs true")
    plt.show()

############ FINAL METRICS IN REAL-SPACE ###########

mse_real = np.mean((Y3_test_real - Y3_pred)**2)
mae_real = np.mean(np.abs(Y3_test_real - Y3_pred))

print("Real-space MSE:", mse_real)
print("Real-space MAE:", mae_real)
