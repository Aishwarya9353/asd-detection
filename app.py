from flask import Flask, render_template,  request
from tensorflow.keras.models import load_model
import pickle
import numpy as np
import os
import cv2
from tensorflow.keras.preprocessing.image import load_img,img_to_array
import numpy as np
import shutil
import shutil

# Function to preprocess the input image
def preprocess_input_image(path):
    img = load_img(path, target_size=(150,150))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize the image
    return img_array

# Function to make predictions on a single image
def predict_single_image(path):
    input_image = preprocess_input_image(path)
    prediction = modelmri.predict(input_image)
    print(prediction)
    predicted_class_index = np.argmax(prediction)
    predicted_class = class_names[predicted_class_index]
    confidence = prediction[0][predicted_class_index]

    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence:.2%}")
        
    return predicted_class, confidence 



from ultralytics import YOLO
import cv2
import torch



# Load the trained YOLOv8 classification model
model = YOLO('new.pt')  # Ensure best.pt is in the same directory or provide full path



app = Flask(__name__)



@app.route('/')
def index():
    return render_template('index.html')

@app.route('/graph')
def graph():
    return render_template('graph.html')



@app.route('/Image', methods=['GET', 'POST'])
def Image():
    if request.method == 'POST':
        name = request.form['name']
        filename = request.form['filename']
        email = request.form['email']
        path = 'static/test/'+filename
        results = model.predict(source=path, conf=0.35)
        if results[0].probs is not None:  # For classification tasks
            top1_idx = results[0].probs.top1
            top1_conf = results[0].probs.top1conf.item()
            class_names = results[0].names
            predicted_class = class_names[top1_idx]
            
            print(f"Predicted class: {predicted_class}")
            print(f"Confidence: {top1_conf:.2f}")
            if predicted_class== "AUTISTIC":
                out="Autistic"
            elif predicted_class== "NO_MRI":
                out="No MRI detected"
            elif predicted_class== "NO_SCAN":
                out="Not an MRI Scan"
            elif predicted_class== "NORMAL":
                out="Normal"

            label = f"Class: {out}, Confidence: {top1_conf:.2f}"
        

        return render_template('index.html', name=name, email=email, prediction=out,conf=f"{top1_conf*100:.2f}", img='http://127.0.0.1:5000/'+path)
    return render_template('index.html')



if __name__ == "__main__":
    app.run(debug=True)