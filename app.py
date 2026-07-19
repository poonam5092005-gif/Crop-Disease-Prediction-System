from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("model/plant_disease_model.keras")

# Class names
class_names = sorted(os.listdir("dataset/New Plant Diseases Dataset(Augmented)/train"))
disease_info = {

"Apple - Apple scab": {
    "description": "Apple scab is a fungal disease causing dark olive-green or brown spots on leaves and fruits.",
    "treatment": "Spray Captan or Mancozeb fungicide as recommended.",
    "prevention": "Remove infected leaves, prune trees for airflow, and avoid overhead irrigation."
},

"Apple - Black rot": {
    "description": "Black rot causes leaf spots, fruit rot, and branch cankers in apple trees.",
    "treatment": "Remove infected fruits and spray appropriate fungicides.",
    "prevention": "Maintain orchard sanitation and prune infected branches."
},

"Apple - Cedar apple rust": {
    "description": "A fungal disease producing yellow-orange spots on apple leaves.",
    "treatment": "Apply preventive fungicides during early growth.",
    "prevention": "Remove nearby cedar hosts and maintain orchard hygiene."
},

"Apple - healthy": {
    "description": "The apple plant is healthy with no visible disease symptoms.",
    "treatment": "No treatment required.",
    "prevention": "Maintain proper watering, fertilization, and regular monitoring."
},

"Blueberry - healthy": {
    "description": "Healthy blueberry plant without any disease symptoms.",
    "treatment": "No treatment required.",
    "prevention": "Provide proper irrigation and balanced nutrition."
},

"Cherry (including sour) - Powdery mildew": {
    "description": "Powdery mildew appears as white powdery fungal growth on leaves.",
    "treatment": "Spray sulfur or potassium bicarbonate fungicide.",
    "prevention": "Improve air circulation and avoid excessive humidity."
},

"Cherry (including sour) - healthy": {
    "description": "Healthy cherry plant with no disease detected.",
    "treatment": "No treatment required.",
    "prevention": "Continue regular irrigation and nutrient management."
},

"Corn (maize) - Cercospora leaf spot Gray leaf spot": {
    "description": "Gray leaf spot is a fungal disease causing rectangular gray lesions.",
    "treatment": "Apply recommended fungicides when disease appears.",
    "prevention": "Rotate crops and use resistant hybrids."
},

"Corn (maize) - Common rust": {
    "description": "Common rust produces reddish-brown pustules on corn leaves.",
    "treatment": "Apply fungicides if disease becomes severe.",
    "prevention": "Use resistant hybrids and monitor fields regularly."
},

"Corn (maize) - Northern Leaf Blight": {
    "description": "Northern Leaf Blight forms long gray-green lesions on leaves.",
    "treatment": "Use fungicides and resistant hybrids.",
    "prevention": "Practice crop rotation and field sanitation."
},

"Corn (maize) - healthy": {
    "description": "Healthy maize crop with no disease symptoms.",
    "treatment": "No treatment required.",
    "prevention": "Maintain proper irrigation and balanced fertilization."
},

"Grape - Black rot": {
    "description": "Black rot causes brown leaf spots and shriveled fruits.",
    "treatment": "Spray fungicides such as Mancozeb.",
    "prevention": "Remove infected fruits and prune vines regularly."
},
"Grape - Esca (Black Measles)": {
    "description": "Esca is a fungal disease causing dark leaf streaks, berry spots, and vine decline.",
    "treatment": "Remove infected wood and apply recommended fungicides.",
    "prevention": "Prune during dry weather and disinfect pruning tools."
},

"Grape - Leaf blight (Isariopsis Leaf Spot)": {
    "description": "Leaf blight causes brown angular spots and premature leaf drop.",
    "treatment": "Apply copper-based fungicides.",
    "prevention": "Maintain vineyard sanitation and avoid excess moisture."
},

"Grape - healthy": {
    "description": "Healthy grape vine with no disease detected.",
    "treatment": "No treatment required.",
    "prevention": "Maintain proper irrigation and nutrient management."
},

"Orange - Haunglongbing (Citrus greening)": {
    "description": "A serious bacterial disease spread by psyllids causing yellow leaves and poor-quality fruits.",
    "treatment": "There is no complete cure. Remove infected trees and control psyllids.",
    "prevention": "Use disease-free plants and monitor insect populations."
},

"Peach - Bacterial spot": {
    "description": "Bacterial spot causes dark lesions on leaves and fruits.",
    "treatment": "Apply copper bactericides as recommended.",
    "prevention": "Use resistant varieties and avoid overhead irrigation."
},

"Peach - healthy": {
    "description": "Healthy peach plant with no disease symptoms.",
    "treatment": "No treatment required.",
    "prevention": "Maintain balanced fertilization and irrigation."
},

"Pepper, bell - Bacterial spot": {
    "description": "Bacterial spot produces water-soaked lesions on leaves and fruits.",
    "treatment": "Use copper-based bactericides.",
    "prevention": "Use certified seeds and avoid working in wet fields."
},

"Pepper, bell - healthy": {
    "description": "Healthy bell pepper plant with no disease detected.",
    "treatment": "No treatment required.",
    "prevention": "Continue proper crop management practices."
},
"Potato - Early blight": {
    "description": "Early blight is a fungal disease causing concentric brown spots on leaves.",
    "treatment": "Apply Mancozeb or Chlorothalonil fungicide.",
    "prevention": "Rotate crops and remove infected plant debris."
},

"Potato - Late blight": {
    "description": "Late blight rapidly spreads and causes dark lesions on leaves and tubers.",
    "treatment": "Apply Metalaxyl-based fungicides immediately.",
    "prevention": "Avoid excess moisture and use resistant varieties."
},

"Potato - healthy": {
    "description": "Healthy potato plant without disease symptoms.",
    "treatment": "No treatment required.",
    "prevention": "Maintain proper irrigation and field sanitation."
},

"Raspberry - healthy": {
    "description": "Healthy raspberry plant.",
    "treatment": "No treatment required.",
    "prevention": "Regular monitoring and balanced nutrition."
},

"Soybean - healthy": {
    "description": "Healthy soybean crop.",
    "treatment": "No treatment required.",
    "prevention": "Maintain recommended agricultural practices."
},

"Squash - Powdery mildew": {
    "description": "Powdery mildew appears as white powder on leaves.",
    "treatment": "Apply sulfur or potassium bicarbonate fungicides.",
    "prevention": "Provide good air circulation and avoid overcrowding."
},
"Strawberry - Leaf scorch": {
    "description": "Leaf scorch causes reddish-purple spots and drying leaf edges.",
    "treatment": "Apply recommended fungicides.",
    "prevention": "Remove infected leaves and avoid overhead watering."
},

"Strawberry - healthy": {
    "description": "Healthy strawberry plant.",
    "treatment": "No treatment required.",
    "prevention": "Maintain proper watering and nutrition."
},

"Tomato - Bacterial spot": {
    "description": "Bacterial disease causing dark water-soaked leaf spots.",
    "treatment": "Apply copper bactericides.",
    "prevention": "Use disease-free seeds and avoid wet foliage."
},

"Tomato - Early blight": {
    "description": "Fungal disease with concentric ring lesions on leaves.",
    "treatment": "Spray Mancozeb or Chlorothalonil.",
    "prevention": "Rotate crops and remove infected leaves."
},

"Tomato - Late blight": {
    "description": "Severe fungal disease causing dark lesions and fruit rot.",
    "treatment": "Apply Metalaxyl-based fungicides.",
    "prevention": "Avoid excessive humidity and use resistant varieties."
},

"Tomato - Leaf Mold": {
    "description": "Leaf mold causes yellow patches and olive-green fungal growth.",
    "treatment": "Use recommended fungicides.",
    "prevention": "Improve ventilation and reduce humidity."
},

"Tomato - Septoria leaf spot": {
    "description": "Small circular gray spots appear on older leaves.",
    "treatment": "Apply fungicides and remove infected leaves.",
    "prevention": "Rotate crops and maintain field sanitation."
},

"Tomato - Spider mites Two-spotted spider mite": {
    "description": "Tiny mites suck plant sap causing yellow speckling.",
    "treatment": "Apply miticides or neem oil.",
    "prevention": "Maintain adequate humidity and inspect plants regularly."
},

"Tomato - Target Spot": {
    "description": "Target spot causes circular brown lesions on leaves.",
    "treatment": "Apply appropriate fungicides.",
    "prevention": "Improve air circulation and rotate crops."
},

"Tomato - Tomato Yellow Leaf Curl Virus": {
    "description": "A viral disease causing yellow curled leaves and stunted growth.",
    "treatment": "There is no cure; remove infected plants.",
    "prevention": "Control whiteflies and use resistant varieties."
},

"Tomato - Tomato mosaic virus": {
    "description": "Virus causing mosaic leaf patterns and reduced yield.",
    "treatment": "Remove infected plants.",
    "prevention": "Disinfect tools and use certified seeds."
},

"Tomato - healthy": {
    "description": "Healthy tomato plant.",
    "treatment": "No treatment required.",
    "prevention": "Continue proper irrigation and nutrient management."
}
}
@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    confidence = None
    description = ""
    treatment = ""
    prevention = ""
    if request.method == "POST":
        file = request.files["file"]

        if file:
            # Save uploaded image
            filepath = os.path.join("static", "temp.jpg")
            file.save(filepath)

            # Prepare image
            img = image.load_img(filepath, target_size=(128, 128))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            # Prediction
            prediction = model.predict(img_array)
            predicted_class = np.argmax(prediction)

            confidence = round(float(np.max(prediction)) * 100, 2)

            result = class_names[predicted_class]
            result = result.replace("___", " - ").replace("_", " ")
            info = disease_info.get(result, {})

            description = info.get("description", "No description available.")
            treatment = info.get("treatment", "No treatment available.")
            prevention = info.get("prevention", "No prevention available.")
    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        description=description,
        treatment=treatment,
        prevention=prevention
    )
    

if __name__ == "__main__":
    app.run(debug=True)