import os
import cv2
import numpy as np
import base64
import requests
import mediapipe as mp
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from pymongo import MongoClient
from sklearn.tree import DecisionTreeClassifier

# --- TENSORFLOW IMPORTS ---
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# 1. LOAD ENVIRONMENT VARIABLES
load_dotenv()

app = Flask(__name__)
CORS(app)

# 2. DATABASE CONNECTION
mongo_uri = os.getenv("MONGO_URI")

if not mongo_uri:
    print("❌ WARNING: MONGO_URI not found. DB features will fail.")
    client = None
    products_collection = None
else:
    try:
        client = MongoClient(mongo_uri)
        db_name = os.getenv("DB_NAME", "AshwatFashionDB")
        db = client[db_name]
        products_collection = db['products']
        print(f"--- ✅ CONNECTED TO MONGODB: {db_name} ---")
    except Exception as e:
        print(f"--- ❌ DB CONNECTION FAILED: {e} ---")
        client = None

# 3. LOAD AI MODELS
# A. Size Model
size_model = DecisionTreeClassifier()
X_dummy = [[160, 50], [170, 70], [180, 90]]
y_dummy = ['S', 'M', 'L']
size_model.fit(X_dummy, y_dummy)

# B. Skin Tone Model
skin_model = None
try:
    print("⏳ Loading Skin Tone Model (skin_tone_model.h5)...")
    skin_model = load_model('skin_tone_model.h5')
    SKIN_CLASSES = ['Dark', 'Light', 'Medium'] 
    print("✅ Skin Tone Model Loaded Successfully!")
except Exception as e:
    print(f"⚠️ WARNING: Could not load 'skin_tone_model.h5'. Error: {e}")


# --- HELPER: LIGHTING CORRECTION (Remove Shadows) ---
def normalize_lighting(image):
    """
    This function removes dark shadows from the face using CLAHE.
    It forces the face to look 'evenly lit' before the AI sees it.
    """
    try:
        # Convert to LAB color space (L = Lightness)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to Lightness channel only
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        
        # Merge back
        limg = cv2.merge((cl, a, b))
        final_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        return final_img
    except:
        return image 


# ==========================================
#              AI FEATURES
# ==========================================

# --- FEATURE 1: COMPLETE THE LOOK ---
@app.route('/complete-the-look', methods=['POST'])
def complete_look():
    try:
        if not products_collection:
            return jsonify({"error": "Database not connected"}), 500

        data = request.json
        product_category = data.get('category', '').lower()
        product_id = data.get('product_id')
        
        recommendations = []
        search_query = {}
        
        if 'shirt' in product_category or 'top' in product_category:
            search_query = {"category": {"$in": ["Jeans", "Trousers", "Shoes", "Watch"]}}
        elif 'jeans' in product_category or 'pant' in product_category:
            search_query = {"category": {"$in": ["Shirt", "T-Shirt", "Shoes"]}}
        else:
            search_query = {"rating": {"$gt": 4}}

        cursor = products_collection.find(search_query).limit(4)
        
        for doc in cursor:
            if str(doc['_id']) != product_id:
                img_url = "https://via.placeholder.com/150"
                if 'variations' in doc and len(doc['variations']) > 0:
                    img_url = doc['variations'][0].get('variation_images', [img_url])[0]
                elif 'img' in doc:
                    img_url = doc['img']

                recommendations.append({
                    "id": str(doc['_id']),
                    "name": doc.get('title', doc.get('name')),
                    "price": doc.get('price', {}).get('selling_price', 0),
                    "img": img_url
                })

        return jsonify({"recommendations": recommendations})

    except Exception as e:
        print("Rec Error:", e)
        return jsonify({"recommendations": []})


# --- FEATURE 2: VISUAL SEARCH ---
@app.route('/visual-search', methods=['POST'])
def visual_search():
    try:
        data = request.json
        if 'image' not in data:
            return jsonify({"error": "No image sent"}), 400
            
        img_bytes = base64.b64decode(data['image'])
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        avg_color_per_row = np.average(img, axis=0)
        avg_color = np.average(avg_color_per_row, axis=0)
        b, g, r = avg_color
        
        detected_color = "Neutral"
        if r > 150 and g < 100 and b < 100: detected_color = "Red"
        elif b > 150 and r < 100: detected_color = "Blue"
        elif g > 150: detected_color = "Green"
        elif r < 60 and g < 60 and b < 60: detected_color = "Black"
        elif r > 200 and g > 200 and b > 200: detected_color = "White"
        
        if not products_collection:
             return jsonify({"results": [], "detected_color": detected_color})

        results = []
        cursor = products_collection.find({
            "$or": [
                {"attributes.color": detected_color},
                {"title": {"$regex": detected_color, "$options": "i"}}
            ]
        }).limit(5)

        for doc in cursor:
            img_url = "https://via.placeholder.com/150"
            if 'variations' in doc and len(doc['variations']) > 0:
                img_url = doc['variations'][0].get('variation_images', [img_url])[0]
            elif 'img' in doc:
                img_url = doc['img']

            results.append({
                "id": str(doc['_id']),
                "name": doc.get('title', doc.get('name')),
                "price": doc.get('price', {}).get('selling_price', 0),
                "img": img_url
            })
            
        return jsonify({"results": results, "detected_color": detected_color})

    except Exception as e:
        print("Visual Search Error:", e)
        return jsonify({"results": []})


# --- FEATURE 3: FACE-ONLY SKIN TONE ANALYZER ---
@app.route('/analyze-skin-tone', methods=['POST'])
def analyze_skin():
    try:
        data = request.json
        if 'image' not in data:
            return jsonify({"error": "No image sent"}), 400

        # 1. Decode Image
        img_bytes = base64.b64decode(data['image'])
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # 2. STRICT FACE DETECTION (No background allowed)
        mp_face_detection = mp.solutions.face_detection
        with mp_face_detection.FaceDetection(min_detection_confidence=0.6) as face_detection:
            results = face_detection.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
            # CRITICAL: If no face is found, STOP. Do not use the full image.
            if not results.detections:
                return jsonify({"error": "No face detected. Please move closer to the camera."}), 400

            detection = results.detections[0]
            bboxC = detection.location_data.relative_bounding_box
            h, w, c = img.shape
            
            # Calculate coordinates
            x = int(bboxC.xmin * w)
            y = int(bboxC.ymin * h)
            w_box = int(bboxC.width * w)
            h_box = int(bboxC.height * h)
            
            # Safety Checks
            x, y = max(0, x), max(0, y)
            
            # 3. CROP THE FACE (Discard the rest of the image)
            face_img = img[y:y+h_box, x:x+w_box]
            
            # If cropping failed for some reason, error out. Don't fallback.
            if face_img.size == 0: 
                return jsonify({"error": "Could not isolate face. Try again."}), 400

        # 4. LIGHTING NORMALIZATION (Brighten shadows on the face)
        corrected_face = normalize_lighting(face_img)

        # 5. PREDICTION
        
        # A. ML Prediction (Only sees the corrected face crop)
        ml_prediction = "Unknown"
        ml_confidence = 0
        
        if skin_model:
            # Resize crop to 150x150
            face_resized = cv2.resize(corrected_face, (150, 150))
            face_array = img_to_array(face_resized)
            face_array = np.expand_dims(face_array, axis=0) / 255.0
            
            preds = skin_model.predict(face_array)
            class_index = np.argmax(preds)
            ml_confidence = np.max(preds)
            ml_prediction = SKIN_CLASSES[class_index]

        # B. Mathematical Brightness (Only on the corrected face crop)
        hsv_face = cv2.cvtColor(corrected_face, cv2.COLOR_BGR2HSV)
        brightness = np.mean(hsv_face[:, :, 2]) 
        
        print(f"📊 ML: {ml_prediction} | Face Brightness: {int(brightness)}")

        # C. Final Logic (Fix "Light Skin" appearing "Dark")
        final_tone = ml_prediction
        
        # Adjusted Logic: If brightness is decent (>115), don't allow "Dark"
        if brightness > 150:
            final_tone = "Light"
        elif brightness < 80:
            final_tone = "Dark"
        elif ml_prediction == "Dark" and brightness > 115:
             # ML thinks it's dark, but pixels are actually bright -> Force Medium/Light
             final_tone = "Medium" 
        
        # Fallback if ML failed
        if final_tone == "Unknown":
            if brightness > 130: final_tone = "Light"
            elif brightness < 90: final_tone = "Dark"
            else: final_tone = "Medium"

        # 6. Recommendations
        recommendations = []
        desc = ""
        hex_col = "#cccccc"
        
        if final_tone == "Light":
            recommendations = ["Royal Blue", "Emerald Green", "Black", "Purple", "Red"]
            desc = "Cool/Light skin tones look stunning in deep jewel tones."
            hex_col = "#ffccbb"
        elif final_tone == "Medium":
            recommendations = ["Beige", "Gold", "Olive", "Mustard", "Cream"]
            desc = "Medium/Warm skin tones glow in earthy and golden colors."
            hex_col = "#e0ac69"
        elif final_tone == "Dark":
            recommendations = ["White", "Bright Yellow", "Red", "Pink", "Orange"]
            desc = "Dark skin tones pop beautifully with high-contrast bright colors."
            hex_col = "#8d5524"

        return jsonify({
            "tone": final_tone,
            "hex_color": hex_col,
            "recommendations": recommendations,
            "description": f"{desc} (Confidence: {int(ml_confidence*100)}%)"
        })

    except Exception as e:
        print("Skin Tone Error:", str(e))
        return jsonify({"error": f"Server Error: {str(e)}"}), 500


# --- FEATURE 4: AI STYLIST ---
@app.route('/stylist', methods=['POST'])
def stylist():
    try:
        data = request.json
        user_msg = data.get('message', '').lower()
        if "wedding" in user_msg or "party" in user_msg:
            reply = "For a wedding, I recommend our Silk Saree collection or the Red Velvet Gown."
        elif "gym" in user_msg or "workout" in user_msg:
            reply = "Check out our new ActiveWear line. The breathable Nike Running shoes are on sale."
        elif "summer" in user_msg or "hot" in user_msg:
            reply = "It's hot outside! Go for cotton fabrics. The Floral Summer Dress is a bestseller."
        elif "formal" in user_msg or "office" in user_msg:
            reply = "For work, a crisp White Shirt and Black Trousers never fail."
        else:
            reply = "That sounds interesting! Could you tell me more about the occasion?"
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"reply": "My fashion brain is offline right now."})


# --- FEATURE 5: SMART SIZING AI ---
@app.route('/predict-size', methods=['POST'])
def predict_size():
    try:
        data = request.json
        height = float(data.get('height'))
        weight = float(data.get('weight'))
        prediction = size_model.predict([[height, weight]])
        return jsonify({
            "size": prediction[0],
            "message": f"Based on {height}cm & {weight}kg, your best fit is {prediction[0]}."
        })
    except Exception as e:
        return jsonify({"error": str(e)})


# --- FEATURE 6: VIRTUAL TRY-ON ---
@app.route('/try-on', methods=['POST'])
def try_on():
    try:
        if 'user_image' in request.files:
            file = request.files['user_image']
            img_bytes = file.read()
            nparr = np.frombuffer(img_bytes, np.uint8)
            user_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            product_image_url = request.form.get('clothing_image_url')
        else:
            data = request.json
            user_image_b64 = data.get('user_image')
            product_image_url = data.get('clothing_image_url') or data.get('product_image')
            img_bytes = base64.b64decode(user_image_b64)
            nparr = np.frombuffer(img_bytes, np.uint8)
            user_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if not product_image_url:
            return jsonify({"error": "Product Image URL is Missing!"})

        try:
            headers = {'User-Agent': 'Mozilla/5.0'}
            resp = requests.get(product_image_url, headers=headers, timeout=10)
            if resp.status_code != 200:
                return jsonify({"error": f"Failed to download image. Server returned {resp.status_code}"})
        except:
            return jsonify({"error": "Image Download Error"})

        prod_arr = np.asarray(bytearray(resp.content), dtype="uint8")
        shirt_img = cv2.imdecode(prod_arr, cv2.IMREAD_UNCHANGED) 

        mp_pose = mp.solutions.pose
        with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
            results = pose.process(cv2.cvtColor(user_img, cv2.COLOR_BGR2RGB))
            if not results.pose_landmarks:
                return jsonify({"error": "Could not see your body. Stand back slightly so shoulders are visible."})

            landmarks = results.pose_landmarks.landmark
            h, w, _ = user_img.shape
            left_shoulder = (int(landmarks[11].x * w), int(landmarks[11].y * h))
            right_shoulder = (int(landmarks[12].x * w), int(landmarks[12].y * h))
            
            shoulder_width = abs(right_shoulder[0] - left_shoulder[0])
            shirt_width = int(shoulder_width * 1.5)
            aspect_ratio = shirt_img.shape[0] / shirt_img.shape[1]
            shirt_height = int(shirt_width * aspect_ratio)

            center_x = (left_shoulder[0] + right_shoulder[0]) // 2
            top_y = int((left_shoulder[1] + right_shoulder[1]) // 2) - 20 

            shirt_resized = cv2.resize(shirt_img, (shirt_width, shirt_height))
            y1, y2 = top_y, top_y + shirt_height
            x1, x2 = center_x - (shirt_width // 2), center_x + (shirt_width // 2)

            if y1 < 0: y1 = 0
            if y2 > h: y2 = h
            if x1 < 0: x1 = 0
            if x2 > w: x2 = w
            
            shirt_cropped = shirt_resized[0:(y2-y1), 0:(x2-x1)]
            
            if shirt_cropped.shape[2] < 4:
                 user_img[y1:y2, x1:x2] = shirt_cropped[:,:,:3]
            else:
                alpha_s = shirt_cropped[:, :, 3] / 255.0
                alpha_l = 1.0 - alpha_s
                for c in range(0, 3):
                    user_img[y1:y2, x1:x2, c] = (alpha_s * shirt_cropped[:, :, c] + alpha_l * user_img[y1:y2, x1:x2, c])

        _, buffer = cv2.imencode('.jpg', user_img)
        result_b64 = base64.b64encode(buffer).decode('utf-8')
        return jsonify({"result_image": f"data:image/jpeg;base64,{result_b64}"})

    except Exception as e:
        return jsonify({"error": f"Server Error: {str(e)}"}), 500

if __name__ == '__main__':
    port = int(os.getenv("AI_SERVER_PORT", 6000))
    print(f"--- 🚀 AI SERVER RUNNING ON PORT {port} ---")
    app.run(host='0.0.0.0', port=port, debug=True)