import cv2
import mediapipe as mp
import numpy as np
import random
import math

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh()
# -----------------------
# Setup Face Mesh
# -----------------------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------
# Start Camera
# -----------------------
cap = cv2.VideoCapture(0)

particles = []

# -----------------------
# Particle Class
# -----------------------
class Particle:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.size = random.randint(4,8)
        self.life = 30
        self.angle = random.uniform(0, 2*math.pi)
        self.speed = random.uniform(2,6)
        self.color = (
            random.randint(100,255),
            random.randint(100,255),
            random.randint(100,255)
        )

    def update(self):
        self.x += math.cos(self.angle) * self.speed
        self.y += math.sin(self.angle) * self.speed
        self.life -= 1
        self.size -= 0.2

    def draw(self, frame):
        if self.life > 0 and self.size > 0:
            cv2.circle(frame,
                       (int(self.x), int(self.y)),
                       int(self.size),
                       self.color,
                       -1)

# -----------------------
# Main Loop
# -----------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # Create black shadow canvas
    shadow = np.zeros((h, w, 3), dtype=np.uint8)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # Draw face outline shadow
            points = []
            for lm in face_landmarks.landmark:
                x = int(lm.x * w)
                y = int(lm.y * h)
                points.append((x,y))

            for point in points:
                cv2.circle(shadow, point, 1, (255,255,255), -1)

            # -----------------------
            # Mouth Open Detection
            # -----------------------
            upper_lip = face_landmarks.landmark[13]
            lower_lip = face_landmarks.landmark[14]

            y1 = int(upper_lip.y * h)
            y2 = int(lower_lip.y * h)

            mouth_distance = abs(y2 - y1)

            if mouth_distance > 18:  # Adjust sensitivity here
                for _ in range(20):
                    particles.append(Particle(
                        int(upper_lip.x * w),
                        int(upper_lip.y * h)
                    ))

    # -----------------------
    # Update & Draw Particles
    # -----------------------
    for particle in particles[:]:
        particle.update()
        particle.draw(shadow)
        if particle.life <= 0:
            particles.remove(particle)

    # Add slight blur for glow effect
    shadow = cv2.GaussianBlur(shadow, (5,5), 0)

    cv2.imshow("🔥 Digital Shadow Pro", shadow)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()