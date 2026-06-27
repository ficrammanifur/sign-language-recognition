import cv2
import sys

print("="*60)
print("📷 TEST CAMERA")
print("="*60)

# Try different camera IDs
for i in range(3):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"✅ Camera {i} found!")
        ret, frame = cap.read()
        if ret:
            print(f"   Frame size: {frame.shape}")
            print(f"   FPS: {cap.get(cv2.CAP_PROP_FPS)}")
        cap.release()
    else:
        print(f"❌ Camera {i} not available")

print("\n" + "="*60)
print("🎥 Testing camera 0...")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open camera!")
    sys.exit(1)

print("✅ Camera opened! Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Show FPS
    cv2.putText(frame, "Camera Test - Press q to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    cv2.imshow('Camera Test', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Camera test completed!")
