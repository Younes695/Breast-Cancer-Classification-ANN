import pandas as pd
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


sns.set_style('whitegrid')

df = pd.read_csv('data/data.csv')

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

df = df.drop(
    columns=['id', 'Unnamed: 32'], 
    axis=1
)

print(df['diagnosis'].value_counts())

df['diagnosis'] = df['diagnosis'].map({
    'M': 1,
    'B': 0
})

X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ann = tf.keras.Sequential([
    tf.keras.layers.Dense(
        64,
        activation='relu',
        input_shape=(X_train.shape[1],)
    ),
    
    tf.keras.layers.Dropout(0.2),
    
    tf.keras.layers.Dense(
        32,
        activation='relu'
    ),
    
    tf.keras.layers.Dropout(0.2),
    
    tf.keras.layers.Dense(
        1,
        activation='sigmoid'
    )
])

ann.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = ann.fit(
    X_train_scaled,
    y_train,
    validation_split=0.1,
    epochs=10,
    callbacks=[early_stop]
)

y_pred = ann.predict(X_test_scaled)

y_pred_labels = (
    y_pred > 0.5
).astype(int)

accuracy = accuracy_score(
    y_test,
    y_pred_labels
)

print(f'Accuracy Score: {accuracy:.2f}')


sample = X_test_scaled[0].reshape(1, -1)

prediction = ann.predict(sample)
if prediction > 0.5:
    print("Malignant Tumor")
else:
    print("Benign Tumor")