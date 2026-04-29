import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("asl_model.h5")

labels = sorted([
"A","B","C","D","E","F","G","H","I","J",
"K","L","M","N","O","P","Q","R","S","T",
"U","V","W","X","Y","Z","SPACE","DELETE","NOTHING"
])

cap = cv2.VideoCapture(0)

IMG_SIZE = 224

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ROI box
    x1, y1, x2, y2 = 100, 100, 400, 400
    roi = frame[y1:y2, x1:x2]

    img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    prediction = model.predict(img)
    class_id = np.argmax(prediction)
    label = labels[class_id]

    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(frame, label, (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,255,0), 2)

    cv2.imshow("ASL Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()