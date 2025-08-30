import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # Suppress TF logs
import sys
sys.stdout.reconfigure(encoding='utf-8')

import cv2
import numpy as np
import tensorflow as tfq
import time
from tensorflow.lite.python.interpreter import Interpreter



class HelmetDetector:
    def __init__(self, model_path='helmet.tflite'):
        """
        Initialize the helmet detector with TensorFlow Lite model
        """
        self.model_path = model_path
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.input_shape = None
        self.class_names = ['No Helmet', 'Helmet']  # Assuming binary classification
        
        # Load the model
        self.load_model()
    
    def load_model(self):
        """
        Load the TensorFlow Lite model
        """
        try:
            self.interpreter = Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.input_shape = self.input_details[0]['shape']
            
            print(f"Model loaded successfully!")
            print(f"Input shape: {self.input_shape}")
            print(f"Output details: {self.output_details}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def preprocess_image(self, image):
        """
        Preprocess the image for model inference
        """
        # Resize image to (width, height)
        resized_image = cv2.resize(image, (self.input_shape[2], self.input_shape[1]))
        
        # Convert BGR -> RGB if 3-channel input
        if self.input_shape[3] == 3:
            resized_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
        
        # If model expects uint8 input
        if self.input_details[0]['dtype'] == np.uint8:
            input_data = resized_image.astype(np.uint8)
        else:
            # Otherwise normalize to float32 [0,1]
            input_data = resized_image.astype(np.float32) / 255.0
        
        # Add batch dimension
        input_data = np.expand_dims(input_data, axis=0)
        
        return input_data
    
    def predict(self, image):
        """
        Perform inference on the given image
        """
        input_data = self.preprocess_image(image)
        
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        return output_data
    
    def get_prediction_label(self, prediction):
        """
        Convert prediction to class label
        """
        if len(prediction.shape) > 1:
            prediction = prediction.flatten()
        
        # Case 1: Softmax output (2 classes)
        if len(prediction) == 2:
            class_idx = np.argmax(prediction)
            confidence = prediction[class_idx]
            return self.class_names[class_idx], confidence
        else:
            # Case 2: Sigmoid output
            prob = prediction[0]
            class_idx = 1 if prob > 0.5 else 0
            confidence = prob if class_idx == 1 else 1 - prob
            return self.class_names[class_idx], confidence


def main():
    """
    Main function to run helmet detection on live camera feed
    """
    detector = HelmetDetector()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("🎥 Helmet Detection Started! Press 'q' to quit")
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        display_frame = frame.copy()
        
        try:
            prediction = detector.predict(frame)
            label, confidence = detector.get_prediction_label(prediction)
            
            text = f"{label}: {confidence:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.0
            thickness = 2
            
            # Green = Helmet, Red = No Helmet
            color = (0, 255, 0) if label == "Helmet" else (0, 0, 255)
            
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            cv2.rectangle(display_frame, (10, 10), 
                         (10 + text_width + 20, 10 + text_height + 20), 
                         (0, 0, 0), -1)
            
            cv2.putText(display_frame, text, (20, 35), font, font_scale, color, thickness)
            cv2.putText(display_frame, "Press 'q' to quit", 
                        (10, display_frame.shape[0] - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Debug log
            print(f"Prediction: {label} ({confidence:.2f})")
            
        except Exception as e:
            print(f"Error during prediction: {e}")
            cv2.putText(display_frame, "Error in prediction", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        cv2.imshow('Helmet Detection', display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Helmet Detection Stopped!")


if __name__ == "__main__":
    main()
