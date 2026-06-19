import os
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import streamlit as st
import speech_recognition as sr
from glob import glob

# Paths
ISL_IMAGES_PATH = r'C:\ISL TOOL\Indian'
ISL_VIDEOS_PATH = r'C:\ISL TOOL\Indian Sign Language Video and Text dataset for sentences (ISLVT)'
LOGO_PATH = r'C:\ISL TOOL\logo.png'  # Updated path to your uploaded logo

# Load the TensorFlow Lite model
interpreter = tf.lite.Interpreter(model_path=r'C:\ISL TOOL\model_unquant.tflite')
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Custom CSS for styling (Light Theme)
st.markdown(
    """
    <style>
    .reportview-container {
        background-color: white;
        color: black;
    }
    .sidebar .sidebar-content {
        background-color: #f5f5f5;
        color: black;
    }
    .stButton>button {
        color: white;
        background-color: #4CAF50;
    }
    .centered-logo {
        display: flex;
        justify-content: center;
        align-items: center;
        margin-bottom: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Display logo
if os.path.exists(LOGO_PATH):
    st.markdown('<div class="centered-logo">', unsafe_allow_html=True)
    st.image(LOGO_PATH, use_column_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
else:
    st.error("Logo not found!")

# Home page
def home_page():
    st.title("TransignD - Home")
    st.write("Select a translation option below:")
    col1, col2 = st.columns(2)

    with col1:
        if st.button("ISL (Images) to Text", key="images_to_text"):
            st.session_state.page = "images_to_text"

    with col2:
        if st.button("Text/Voice to ISL", key="text_voice_to_isl"):
            st.session_state.page = "text_voice_to_isl"

# Preprocess the image
def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0
    return img_array

# Predict the image
def predict_image(image_path):
    img_array = preprocess_image(image_path)
    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    predicted_label = np.argmax(output_data[0])
    return chr(65 + predicted_label)

# Open file explorer to upload files
def open_file_explorer():
    return st.file_uploader("Select Image Files", accept_multiple_files=True, type=["jpg", "jpeg", "png", "bmp"])

# Form a word from image predictions
def form_word_from_images():
    st.write("Upload ISL alphabet images for translation.")
    image_paths = open_file_explorer()
    letters = []

    for image_path in image_paths:
        if image_path:
            try:
                prediction = predict_image(image_path)
                st.write(f"Predicted letter: {prediction}")
                letters.append(prediction)
            except Exception as e:
                st.error(f"Error processing image: {e}")

    final_word = ''.join(letters)
    st.success(f"Final word formed: {final_word}")

# ISL text-to-video functions
def find_sign_language_video(text):
    video_files = glob(os.path.join(ISL_VIDEOS_PATH, '*.mov'))
    for video in video_files:
        if text.lower() in os.path.basename(video).lower():
            return video
    return None

def display_isl_images(words):
    for word in words:
        # For each word, create a new row of images
        columns = st.columns(len(word))  # Create as many columns as the number of letters in the word
        for i, char in enumerate(word):
            if char.isalpha():
                img_path = os.path.join(ISL_IMAGES_PATH, f"{char.upper()}.jpg")
                img = cv2.imread(img_path)
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
                    # Display each image in a separate column
                    with columns[i]:
                        st.image(img_rgb, caption=f'ISL letter: {char.upper()}', width=100)

def play_video(video_path):
    st.video(video_path)

# Process text to ISL
def process_text_to_isl(input_text):
    video_path = find_sign_language_video(input_text)
    if video_path:
        st.write(f"Playing video for: {input_text}")
        play_video(video_path)
    else:
        st.write(f"No video found for: {input_text}. Displaying ISL alphabet images.")
        words = input_text.split()
        display_isl_images(words)

# Recognize speech
def recognize_speech():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        st.write("Listening for speech...")
        audio = recognizer.listen(source)
    try:
        text = recognizer.recognize_google(audio)
        st.write(f"Recognized speech: {text}")
        return text
    except sr.UnknownValueError:
        st.error("Speech recognition could not understand the audio")
    except sr.RequestError as e:
        st.error(f"Could not request results from speech recognition service; {e}")
    return None

# ISL (Images) to Text page
def images_to_text_page():
    if st.button("Home", key="home_images_to_text"):
        st.session_state.page = "home"
    form_word_from_images()

# Text/Voice to ISL page
def text_voice_to_isl_page():
    if st.button("Home", key="home_text_voice_to_isl"):
        st.session_state.page = "home"

    input_mode = st.radio("Choose input method:", ("Text", "Voice"))

    if input_mode == "Text":
        input_text = st.text_input("Enter the text to be converted to ISL:")
        if input_text:
            process_text_to_isl(input_text)
    elif input_mode == "Voice":
        if st.button("Start Listening", key="start_listening"):
            recognized_text = recognize_speech()
            if recognized_text:
                process_text_to_isl(recognized_text)

# Main app execution
if 'page' not in st.session_state:
    st.session_state.page = "home"

if st.session_state.page == "home":
    home_page()
elif st.session_state.page == "images_to_text":
    images_to_text_page()
elif st.session_state.page == "text_voice_to_isl":
    text_voice_to_isl_page()
