import cv2
import mediapipe as mp
import numpy as np
import random
import math
import time

# -----------------------
# MediaPipe Setup
# -----------------------
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# -----------------------
# Camera
# -----------------------
cap = cv2.VideoCapture(0)

particles = []
color_phase = 0

# -----------------------
# Particle Class
# -----------------------
class Particle:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.life = random.randint(25, 40)
        self.angle = random.uniform(0, 2 * math.pi)
        self.speed = random.uniform(2, 6)
        self.size = random.randint(3, 7)

    def update(self):
        self.x += math.cos(self.angle) * self.speed
        self.y += math.sin(self.angle) * self.speed
        self.life -= 1
        self.size *= 0.96

    def draw(self, frame, color):
        if self.life > 0 and self.size > 0:
            cv2.circle(frame, (int(self.x), int(self.y)),
                       int(self.size), color, -1)

# -----------------------
# Smooth Fade Background
# -----------------------
ret, frame = cap.read()
h, w, _ = frame.shape
shadow = np.zeros((h, w, 3), dtype=np.uint8)

# -----------------------
# Main Loop
# -----------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # Fade effect
    shadow = cv2.addWeighted(shadow, 0.85, np.zeros_like(shadow), 0.15, 0)

    # Dynamic neon color cycle
    color_phase += 0.05
    r = int((math.sin(color_phase) + 1) * 127)
    g = int((math.sin(color_phase + 2) + 1) * 127)
    b = int((math.sin(color_phase + 4) + 1) * 127)
    neon_color = (b, g, r)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:

            # Draw glowing mesh
            for lm in face_landmarks.landmark:
                x = int(lm.x * w)
                y = int(lm.y * h)
                cv2.circle(shadow, (x, y), 1, neon_color, -1)

            # Mouth detection
            upper_lip = face_landmarks.landmark[13]
            lower_lip = face_landmarks.landmark[14]

            y1 = int(upper_lip.y * h)
            y2 = int(lower_lip.y * h)
            mouth_distance = abs(y2 - y1)

            if mouth_distance > 20:
                for _ in range(25):
                    particles.append(
                        Particle(
                            int(upper_lip.x * w),
                            int(upper_lip.y * h)
                        )
                    )

    # Update particles
    for particle in particles[:]:
        particle.update()
        particle.draw(shadow, neon_color)
        if particle.life <= 0:
            particles.remove(particle)

    # Glow effect
    glow = cv2.GaussianBlur(shadow, (15, 15), 0)
    final = cv2.addWeighted(shadow, 1, glow, 0.6, 0)

    cv2.imshow("✨ Advanced Digital Shadow", final)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()