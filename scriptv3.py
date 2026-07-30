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
    Input(shape=(4,)),          
    Dense(8, activation="relu"),  
    Dense(4, activation="relu"),  
    Dense(1, activation='sigmoid') 
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()


history = model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=4,
    validation_data=(X_test, y_test),
    verbose=1
)

#camera module

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Cannot access webcam")
    exit()

print("Camera running... Press ESC or 'q' to close.")

sample_cats = df_clean.sample(3,random_state = 42).reset_index(drop = True)
scanned_cats_info = None


scan_result = None


#Health
def detect_cat_health():
    print("\n-----Health Assessment-----")
    appetite =int(input("Appetite(1=normal,2=reduced,3=not eating):"))
    activity =int(input("Activity(1=active,2=less active,3=lethargic):"))
    water =int(input("Water(1=normal,2=increased,3=decreased):"))
    vomiting = input("Vomiting? (yes/no): ").lower()

    diarrhea = input("Diarrhea? (yes/no): ").lower()

    coat = int(input("Coat condition (1=Shiny, 2=Normal, 3=Dull): "))

    eyes = int(input("Eyes (1=Clear, 2=Watery, 3=Red): "))

    score = 100

    if appetite == 2:
        score -= 10
    elif appetite == 3:
        score -= 25

    
    if activity == 2:
        score -= 10
    elif activity == 3:
        score -= 25

    
    if water  == 1:
        score -= 10

    
    if vomiting == "yes":
        score -= 15

    
    if diarrhea == "yes":
        score -= 15

    
    if coat == 3:
        score -= 10


    if eyes == 2:
        score -= 10
    elif eyes == 3:
        score -= 15

    
    score = max(0, score)


    if score >= 90:
        status = "Healthy"

    elif score >= 70:
        status = " Mild concerns"

    elif score >= 50:
        status = "Veterinary check recommended"

    else:
        status = "Prompt veterinary attention recommended"

    return score, status




#function of mood:
def detect_cat_mood():

    print("\n--- Cat Behaviour ---")

    ears = input("Ear position (forward/flat): ").lower()
    tail = input("Tail position (up/down/puffed): ").lower()
    eyes = input("Eyes (wide/half): ").lower()

    # Mood rules
    if ears == "flat":
        mood = "Angry"

    elif tail == "puffed":
        mood = "Scared"

    elif tail == "up" and ears == "forward":
        mood = " Happy"

    elif eyes == "half":
        mood = "Relaxed"

    elif ears == "forward":
        mood = " Curious"

    else:
        mood = "Neutral"

    return mood



#function for new cat

def scan_new_cat():

    print("\n--- Scan New Cat ---")

    cat_name = input("Cat name: ")
    age = float(input("Age (years): "))
    indoors = float(input("Hours indoors per day: "))
    food_dry = int(input("Dry food? (1=yes,0=no): "))
    food_wet = int(input("Wet food? (1=yes,0=no): "))
    mood = detect_cat_mood()
    health_score, health_status = detect_cat_health()


    cat_features = np.array([[
        indoors,
        food_dry,
        food_wet,
        age
    ]])

    prediction = model.predict(cat_features, verbose=0)[0][0]

    new_cat = {
        "name": cat_name,
        "age": age,
        "indoors": indoors,
        "mood":mood,

        "dry": "Yes" if food_dry else "No",
        "wet": "Yes" if food_wet else "No",

        "health_score": health_score,
        "health_status": health_status,

        "prob": prediction * 100,

        "status": "HUNTER DETECTED 🐭" 
                  if prediction > 0.5 
                  else "LOW RISK / HOME PET 💤"
        }

    return new_cat


while True:
    ret, frame = camera.read()

    
    
    # 1. Check if frame was captured successfully FIRST
    if not ret:
        print("Failed to grab frame")
        break

    cv2.putText(frame,"Press 1-3 sample cats | Press S new cat | Q quit",(20,30),
                cv2.FONT_HERSHEY_SIMPLEX,0.6, (255,255,255), 2)

    key = cv2.waitKey(1)& 0xFF

    if key in [ord('1'),ord('2'),ord('3')]:
        cat_index = int(chr(key)) - 1
        cat_row = sample_cats.iloc[cat_index]

        cat_features = np.array([cat_row[feature_cols].values.astype(float)])

        prediction_prob = model.predict(cat_features,verbose=0)[0][0]
        scanned_cats_info = {
            "name": cat_row.get("animal_id", f"Cat {cat_index+1}"),
            "age": cat_row["age_years"],
            "indoors": cat_row["hrs_indoors"],
            "dry": "Yes" if cat_row["food_dry"] else "No",
            "wet": "Yes" if cat_row["food_wet"] else "No",
            "prob": prediction_prob * 100,
            "status": "HUNTER DETECTED 🐭" if prediction_prob > 0.5 else "LOW RISK / HOME PET 💤"
}

        
    elif key == ord('s'):

        scan_result = scan_new_cat()

        print(
        f"New cat scanned: {scan_result['name']} "
        f"| Risk: {scan_result['prob']:.1f}%"
    )

    elif key == 27 or key == ord('q'):
        break

    if scanned_cats_info:

      color = (141,238,225) if scanned_cats_info["prob"] > 50 else (0,255,0)

      cv2.rectangle(frame, (10,50), (320,300), (30,30,30), -1)


      cv2.putText(frame,
        f"Cat Name : {scanned_cats_info['name']}",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (141,238,238),2)
      cv2.putText(frame,
        f"Age : {scanned_cats_info['age']} years",
        (20,140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230,230,250),2)
      
      cv2.putText(frame,
        f"Hours Indoors : {scanned_cats_info['indoors']}",
        (20,170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255,228,225),2)
      
      cv2.putText(frame,
        f"Dry Food : {scanned_cats_info['dry']}",
        (20,200),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230,230,250),2)
      
      cv2.putText(frame,
        f"Wet Food : {scanned_cats_info['wet']}",
        (20,230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255,228,225),2)
      
      cv2.putText(frame,
        f"Hunter Probability : {scanned_cats_info['prob']:.1f}%",
        (20,260),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230,230,250), 2)


      
        

    if scan_result:

        color = (255,228,225) if scan_result["prob"] > 50 else (0,255,0)
        
        cv2.rectangle(frame, (10,50), (300,380), (30,30,30), -1)

        cv2.putText(frame, "PET SCANNER", (20,80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230,230,250), 2)

        cv2.putText(frame,
                f"Cat Name : {scan_result['name']}",
                (20,110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255,228,225),
                2)

        cv2.putText(frame,
                f"Age : {scan_result['age']} years",
                (20,140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (230,230,250),
                2)

        cv2.putText(frame,
                f"Hours Indoors : {scan_result['indoors']}",
                (20,170),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255,228,225),
                2)

        cv2.putText(frame,
                f"Dry Food : {scan_result['dry']}",
                (20,200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (230,230,250),
                2)

        cv2.putText(frame,
                f"Wet Food : {scan_result['wet']}",
                (20,230),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255,228,225),
                2)
        cv2.putText(frame,
                f"Mood : {scan_result['mood']}",
                (20,260),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
               (230,230,250),
               2)

        cv2.putText(frame,
                f"Hunter Probability : {scan_result['prob']:.1f}%",
                (20,290),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255,228,225),
                2)


        cv2.putText(frame,
            f"Health Score : {scan_result['health_score']}/100",
           (20,320),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (187,255,255),
            2)

        cv2.putText(frame,
           f"{scan_result['health_status']}",
          (20,350),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.6,
         (187,255,255),
          2)

     
    cv2.imshow("PET CAMERA",frame) 

# 4. Release camera and close all windows cleanly
camera.release()
cv2.destroyAllWindows()

