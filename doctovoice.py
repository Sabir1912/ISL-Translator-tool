import streamlit as st
import PyPDF2
import docx
from gtts import gTTS
import os

# Function to extract text from PDF
def extract_text_from_pdf(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page_num in range(len(pdf_reader.pages)):
        text += pdf_reader.pages[page_num].extract_text()
    return text

# Function to extract text from Word document
def extract_text_from_word(doc_file):
    doc = docx.Document(doc_file)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text

# Function to convert text to speech using gTTS
def text_to_speech(text):
    tts = gTTS(text)
    tts.save("output.mp3")
    return "output.mp3"

st.title("Document to Voice Converter")

# Uploading the document file
uploaded_file = st.file_uploader("Choose a Word or PDF file", type=['pdf', 'docx'])

if uploaded_file is not None:
    file_details = {"FileName": uploaded_file.name, "FileType": uploaded_file.type}
    st.write(file_details)

    if uploaded_file.type == "application/pdf":
        # Extract text from PDF
        text = extract_text_from_pdf(uploaded_file)
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        # Extract text from Word document
        text = extract_text_from_word(uploaded_file)

    if text:
        st.write("Extracted Text:")
        st.write(text)

        # Convert text to speech
        st.write("Converting text to speech...")
        audio_file = text_to_speech(text)

        # Play the audio file
        audio_bytes = open(audio_file, 'rb').read()
        st.audio(audio_bytes, format='audio/mp3')

        # Option to download the audio file
        st.download_button(label="Download Audio", data=audio_bytes, file_name="output.mp3")
