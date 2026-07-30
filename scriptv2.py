import cv2
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, Input 
from tensorflow.keras.models import Sequential

# ==========================================
# 1. LOAD & CLEAN DATASET
# ==========================================
df = pd.read_csv('cats_uk_reference.csv')

# Drop missing values in the specific columns we care about
df_clean = df.dropna(subset=['hunt', 'hrs_indoors', 'food_dry', 'food_wet', 'age_years']).copy()

# Convert boolean / object columns to integers (0 or 1) inside df_clean
df_clean['food_dry'] = df_clean['food_dry'].astype(int)
df_clean['food_wet'] = df_clean['food_wet'].astype(int)
df_clean['hunt'] = df_clean['hunt'].astype(bool).astype(int)

# Save cleaned dataset
df_clean.to_csv('cleaned_dataset.csv', index=False)

# Define 4 features (X) and target (y)
feature_cols = ['hrs_indoors', 'food_dry', 'food_wet', 'age_years'] 

X = df_clean[feature_cols].astype(float).values
y = df_clean['hunt'].astype(int).values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 2. KERAS NEURAL NETWORK
# ==========================================
model = Sequential([
    Input(shape=(4,)),            # 4 Features input
    Dense(8, activation="relu"),  # Hidden layer 1
    Dense(4, activation="relu"),  # Hidden layer 2
    Dense(1, activation='sigmoid') # Output: 0 to 1 prediction
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

print("\nTraining model...")
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=4,
    validation_data=(X_test, y_test),
    verbose=1
)

# ==========================================
# 3. INTERACTIVE WEBCAM MODULE
# ==========================================
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access webcam")
    exit()

print("\n-------------------------------------------------------------")
print("Camera active!")
print("Press '1', '2', or '3' to scan a cat profile.")
print("Press ESC or 'q' to quit.")
print("-------------------------------------------------------------")

# Grab 3 sample cat profiles from the dataset to demonstrate
sample_cats = df_clean.sample(3, random_state=42).reset_index(drop=True)
scanned_cat_info = None

while True:
    ret, frame = camera.read()
    
    if not ret:
        print("Failed to grab frame")
        break

    # Screen Header
    cv2.putText(frame, "PET SCANNER: Press 1, 2, or 3 to Scan Profile", (20, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Listen for key press inside the loop
    key = cv2.waitKey(1) & 0xFF
    
    if key in [ord('1'), ord('2'), ord('3')]:
        cat_index = int(chr(key)) - 1
        cat_row = sample_cats.iloc[cat_index]
        
        # Grab the 4 numerical features expected by Keras
        cat_features = np.array([cat_row[feature_cols].values.astype(float)])
        
        # Keras Model Prediction
        prediction_prob = model.predict(cat_features, verbose=0)[0][0]
        
        scanned_cat_info = {
            "id": cat_row.get('animal_id', f"Cat #{cat_index+1}"),
            "age": cat_row['age_years'],
            "indoors": cat_row['hrs_indoors'],
            "prob": prediction_prob,
            "is_hunter": prediction_prob > 0.5
        }
        
        print(f"[ALERT] Scanned {scanned_cat_info['id']} | Risk Score: {prediction_prob*100:.1f}%")
 
    elif key == 27 or key == ord('q'):
        break

    # If a cat was scanned, overlay information on video
    if scanned_cat_info:
        cat_id = scanned_cat_info["id"]
        age = scanned_cat_info["age"]
        indoors = scanned_cat_info["indoors"]
        prob = scanned_cat_info["prob"] * 100
        
        status = "HUNTER DETECTED 🐭" if scanned_cat_info["is_hunter"] else "LOW RISK / HOME PET 💤"
        color = (0, 0, 255) if scanned_cat_info["is_hunter"] else (0, 255, 0)

        # UI Overlay on camera feed
        cv2.rectangle(frame, (10, 50), (600, 160), (0, 0, 0), -1) # Dark text box
        cv2.putText(frame, f"SCANNED: {cat_id}", (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, f"Age: {age} yrs | Hours Indoors: {indoors} hrs", (20, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Keras Result: {status} ({prob:.1f}%)", (20, 145), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Show live camera frame
    cv2.imshow("PET CAMERA", frame)

# Cleanup
camera.release()
cv2.destroyAllWindows()


















