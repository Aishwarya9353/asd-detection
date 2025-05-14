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


modelmri=load_model('monument_classifier.h5')
with open('class_names.pkl', 'rb') as f:
            class_names = pickle.load(f)
from ultralytics import YOLO
import cv2
import torch

# Load the trained YOLOv8 classification model
model = YOLO('best.pt')  # Ensure best.pt is in the same directory or provide full path



app = Flask(__name__)



@app.route('/')
def index():
    return render_template('index.html')



@app.route('/Image', methods=['GET', 'POST'])
def Image():
    if request.method == 'POST':
        name = request.form['name']
        filename = request.form['filename']
        email = request.form['email']
        path = 'static/test/'+filename
        results = model.predict(source=path, conf=0.25)

        # Extract predicted class and confidence
        if results and results[0].probs is not None:
            probs = results[0].probs.data  # Access the Tensor inside the Probs object
            class_index = torch.argmax(probs).item()
            confidence = probs[class_index].item()
            cls=["Autism","Normal"]
            label = f"Class: {cls[class_index]}, Confidence: {confidence:.2f}"

            print(cls[class_index])
            prediction=cls[class_index]

        return render_template('index.html', name=name, email=email, prediction=prediction,conf=f"{confidence*100:.2f}", img='http://127.0.0.1:5000/'+path)
    return render_template('index.html')

@app.route('/mri_image', methods=['GET', 'POST'])
def mri_image():
    if request.method == 'POST':
        name = request.form['name']
        filename = request.form['filename']
        email = request.form['email']
        dirPath = "static/images"
        fileList = os.listdir(dirPath)
        for fileName in fileList:
            os.remove(dirPath + "/" + fileName)
        fileName=request.form['filename']
        dst = "static/images"
        
        

        shutil.copy("static/test/"+fileName, dst)
        image = cv2.imread("static/test/"+fileName)

        # model=load_model('monument_classifier.h5')
        path='static/images/'+fileName



        dec=""
        dec1=""
        

        predicted_class, confidence = predict_single_image(path)
        #predicted_class, confidence = predict_single_image(path, model, class_names)
        print(predicted_class, confidence)
        if predicted_class == 'AUTISTIC':
            str_label = "AUTISTIC"

           
        elif predicted_class == 'NORMAL':
            str_label = "NORMAL"

            
        accuracy = f"The predicted image is {str_label} with a confidence of {confidence:.2%}"

        return render_template('index.html', name=name, email=email, prediction=str_label,conf=f"{confidence*100:.2f}" ,img='http://127.0.0.1:5000/'+path)
    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)