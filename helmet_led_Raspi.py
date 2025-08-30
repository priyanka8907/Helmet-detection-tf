import cv2
import time
import numpy as np
import tensorflow as tf

# Note: RPi.GPIO lines are commented out as they are for Raspberry Pi hardware.
import RPi.GPIO as GPIO

# === GPIO Setup (Disabled for PC) ===
LED_PIN = 18
GPIO.setmode(GPIO.BCM)
GPIO.setup(LED_PIN, GPIO.OUT)

# === Load TFLite Model ===
# Make sure the 'helmet.tflite' file is in the same directory as this script.
try:
    interpreter = tf.lite.Interpreter(model_path="helmet.tflite")
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please ensure 'helmet.tflite' is in the correct folder.")
    exit()

# === Function: Preprocess frame ===
def preprocess_frame(frame):
    """Resizes and normalizes the frame to match the model's input requirements."""
    input_shape = input_details[0]['shape']
    h, w = input_shape[1], input_shape[2]
    
    frame_resized = cv2.resize(frame, (w, h))
    
    # Check if the model is quantized (uint8) or float (float32)
    if input_details[0]['dtype'] == np.uint8:
        input_data = np.expand_dims(frame_resized, axis=0).astype(np.uint8)
    else:
        input_data = np.expand_dims(frame_resized, axis=0).astype(np.float32) / 255.0
    
    return input_data

# === Function: Predict Helmet / No Helmet ===
def predict(frame):
    """Performs inference on a single frame and returns the prediction."""
    try:
        input_data = preprocess_frame(frame)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        
        # The output is typically an array of probabilities, e.g., [[0.9, 0.1]]
        # np.argmax finds the index of the highest probability.
        pred_class = np.argmax(output_data)

        # Assuming class 0 is "Helmet" and class 1 is "No Helmet"
        if pred_class == 0:
            return "Helmet"
        else:
            return "No Helmet"
    except Exception as e:
        print(f"Error during prediction: {e}")
        return None

# === Main Loop ===
cap = cv2.VideoCapture(0)  # Use the default camera (0) on your PC.

if not cap.isOpened():
    print("Camera not accessible. Please check if your webcam is connected and not in use by another application.")
    exit(1)

print("Starting helmet detection... Press 'q' in the video window to quit.")

try:
    while True:
        # Grab a single frame from the camera
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break

        # Get the prediction for the current frame
        result = predict(frame)
        flag = -1 # Default flag for unknown state

        if result == "Helmet":
            flag = 1
            GPIO.output(LED_PIN, GPIO.HIGH) # This would turn an LED ON on a Pi
        elif result == "No Helmet":
            flag = 0
            GPIO.output(LED_PIN, GPIO.LOW)  # This would turn an LED OFF on a Pi

        print(f"Prediction: {result}, Flag: {flag}")
        
        # Display the prediction text on the frame itself
        cv2.putText(frame, f'Prediction: {result}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Display the resulting frame in a window
        cv2.imshow("Helmet Detection", frame)
        
        # --- Pauses the loop for 5 seconds ---
        time.sleep(5)
        
        # Check if the 'q' key was pressed to exit the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Program interrupted by user.")

finally:
    # Clean up resources
    print("Exiting program and releasing resources.")
    cap.release()
    cv2.destroyAllWindows()
    GPIO.cleanup() # This would clean up GPIO resources on a Pi.
