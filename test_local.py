import cv2
import mediapipe as mp
import numpy as np
import pickle

# Model aur Encoder load karo
model = pickle.load(open("model.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

# Naye mediapipe version ke liye compatible pose module
mp_pose = mp.python.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.python.solutions.drawing_utils

cap = cv2.VideoCapture(0)

print(">>> Local Testing Started. Press 'q' to exit. <<<")

while cap.isOpened():
  success, frame = cap.read()
  if not success:
    print("Ignoring empty camera frame.")
    continue

  # OpenCV frame ko RGB karo
  image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  image.flags.writeable = False
  results = pose.process(image)

  # Wapas BGR karo display ke liye
  image.flags.writeable = True
  image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

  if results.pose_landmarks:
    mp_drawing.draw_landmarks(
        image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
    )

    # Raw 99 features nikalne ka tareeka
    landmarks = results.pose_landmarks.landmark
    flat = []
    for lm in landmarks:
      flat.extend([lm.x, lm.y, lm.z])

    X_live = np.array(flat, dtype=np.float32).reshape(1, -1)

    # Prediction
    try:
      pred = model.predict(X_live)[0]
      try:
        gesture = str(encoder.inverse_transform([pred])[0]).upper()
      except:
        gesture = str(encoder.classes_[pred]).upper()
    except Exception as e:
      gesture = "ERROR"

    # Screen par gesture print karo
    cv2.putText(
        image,
        f"Gesture: {gesture}",
        (50, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

  cv2.imshow("AMSTT Local Model Test", image)

  if cv2.waitKey(5) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()