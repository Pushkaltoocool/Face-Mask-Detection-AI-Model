import cv2
import numpy as np
import tensorflow as tf

# load trained model
model = tf.keras.models.load_model("mask_detector.h5")

# load face detector
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# class labels (must match your training folders!)
labels = ["with_mask", "without_mask"]

# open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # convert to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

    for (x, y, w, h) in faces:
        # crop face ROI
        face = frame[y:y+h, x:x+w]
        
        # preprocess for model
        face_resized = cv2.resize(face, (224, 224))
        face_array = np.expand_dims(face_resized, axis=0) / 255.0  # normalize 0–1

        # prediction
        preds = model.predict(face_array)
        class_idx = np.argmax(preds[0])
        label = labels[class_idx]
        confidence = preds[0][class_idx]

        # draw rectangle & label
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{label}: {confidence:.2%}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Real-Time Mask Detector", frame)

    # press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
