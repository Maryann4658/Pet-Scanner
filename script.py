import cv2
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
import tensorflow.keras as keras
from tensorflow.keras.layers import Dense, Input 
from tensorflow.keras.models import Sequential

#dataset
df = pd.read_csv('cats_uk_reference.csv')
df_clean = df.dropna(subset=['hunt', 'hrs_indoors', 'food_dry', 'food_wet', 'age_years']).copy()
df.head
df.info()



# Drop missing values in the specific columns we care about
df.dropna(subset=['hunt', 'hrs_indoors', 'food_dry', 'food_wet', 'age_years'], inplace=True)

# Convert boolean / object columns to integers (0 or 1)
df['food_dry'] = df['food_dry'].astype(int)
df['food_wet'] = df['food_wet'].astype(int)
df['hunt'] = df['hunt'].astype(bool).astype(int)

# Save cleaned dataset
df.to_csv('cleaned_dataset.csv', index=False)



feature_cols = ['hrs_indoors', 'food_dry', 'food_wet', 'age_years'] # 5 features

X = df_clean[feature_cols].astype(float).values
y = df_clean['hunt'].astype(int).values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Sequential([
    Input(shape=(4,)),            # 5 Features input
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


history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=4,
    validation_data=(X_test, y_test),
    verbose=1
)


#cat_1 = {"animal_id":"Lola","age_years":10,"hrs_indoors":17.5,"animal_sex":"female"}
#cat_2 = {"animal_id":"Coco","age_years":7,"hrs_indoors":12.5,"animal_sex":"female"}
#cat_3 = {"animal_id":"Charlie","age_years":6,"hrs_indoors":12.5,"animal_sex":"male"}
#camera module

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access webcam")
    exit()

print("Camera running... Press ESC or 'q' to close.")

sample_cats = df_clean.sample(3,random_state = 42).reset_index(drop = True)
scanned_cats_info = None

#new
scan_result = None



while True:
    ret, frame = camera.read()
    
    # 1. Check if frame was captured successfully FIRST
    if not ret:
        print("Failed to grab frame")
        break

    cv2.putText(frame,"Pet scanner: press 1,2 or 3 to scan profile",(20,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.6, (255,255,255), 2)

    key = cv2.waitKey(1)& 0xFF

    if key in [ord('1'),ord('2'),ord('3')]:
        cat_index = int(chr(key)) - 1
        cat_row = sample_cats.iloc[cat_index]

        cat_features = np.array([cat_row[feature_cols].values.astype(float)])

        prediction_prob = model.predict(cat_features,verbose=0)[0][0]

        scanned_cats_info =  {
            "id": cat_row.get('animal_id', f"Cat #{cat_index+1}"),
            "age":cat_row['age_years'],
            "indoors": cat_row['hrs_indoors'],
            "prob": prediction_prob,
            "is_hunter": prediction_prob > 0.5
       }
        
        print(f"[ALERT] Scanned {scanned_cats_info['id']} | Risk Score: {prediction_prob*100:.1f}%")
              
    elif key == 27 or key == ord('q'):
        break

    if scanned_cats_info:
        cat_id = scanned_cats_info["id"]
        age = scanned_cats_info["age"]
        indoors = scanned_cats_info["indoors"]
        prob = scanned_cats_info["prob"] * 100

        status = "HUNTER DETECTED 🐭" if scanned_cats_info["is_hunter"] else "LOW RISK / HOME PET 💤"
        color = (0, 0, 255) if scanned_cats_info["is_hunter"] else (0, 255, 0)

        cv2.rectangle(frame, (10, 50), (600, 160), (0, 0, 0), -1) # Dark text box
        cv2.putText(frame, f"SCANNED: {cat_id}", (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, f"Age: {age} yrs | Hours Indoors: {indoors} hrs", (20, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Keras Result: {status} ({prob:.1f}%)", (20, 145), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


#new
    if key == ord('s'):

      print("\n--- Scan New Cat ---")

    cat_name = input("Cat name: ")
    age = float(input("Age (years): "))
    indoors = float(input("Hours indoors per day: "))
    food_dry = int(input("Dry food? (1=yes,0=no): "))
    food_wet = int(input("Wet food? (1=yes,0=no): "))

    cat_features = np.array([[indoors,
                              food_dry,
                              food_wet,
                              age]])

    prediction = model.predict(cat_features, verbose=0)[0][0]

    status = "HUNTER DETECTED 🐭" if prediction > 0.5 else "LOW RISK / HOME PET 💤"

    scan_result = {
        "name": cat_name,
        "age": age,
        "indoors": indoors,
        "dry": "Yes" if food_dry else "No",
        "wet": "Yes" if food_wet else "No",
        "prob": prediction * 100,
        "status": status
    }

       
    cv2.imshow("PET CAMERA",frame) 

# 4. Release camera and close all windows cleanly
camera.release()
cv2.destroyAllWindows()
















