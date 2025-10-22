import streamlit as st
from  PIL import Image
import io,requests,os
import textwrap
from gtts import gTTS
from transformers import BlipProcessor,BlipForConditionalGeneration
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
import tempfile
import google.generativeai as genai
import torch

#authentication
BACKGROUND_IMAGE_URL="https://i.postimg.cc/hvPb7zqj/scene.jpg"
GEMINI_API_KEY=st.secrets["GEMINI_API_KEY"]

#streamlit_page_setup_style
st.set_page_config(page_title="StoryTeller",layout="wide")

# background-image:url({BACKGROUND_IMAGE_URL});
st.markdown(
    f"""
     <style>
/* Main app background */
.stApp {{
    background: 
        linear-gradient(rgba(0,0,0,0.4), rgba(0,0,0,0.6)),
        url({BACKGROUND_IMAGE_URL});
    background-attachment: fixed;
    background-size: cover;
    background-position: center;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}}

/* Sidebar styling */
section[data-testid="stSidebar"] {{
    background: rgba(0, 0, 0, 0.3);
    backdrop-filter: blur(12px);
    border-radius: 15px;
    padding: 20px;
    color: #ffffff;
    box-shadow: 0 4px 30px rgba(0,0,0,0.3);
}}

/* File uploader box */
div[data-testid="stFileUploader"] {{
    background: rgba(255,255,255,0.15);
    border-radius: 12px;
    padding: 15px;
    border: 1px solid rgba(255,255,255,0.3);
}}

/* Text, headers, labels */
html, body, h1, h2, h3, h4, h5, h6, p, div, span, label, li, input, textarea {{
    color: #e0f7fa !important;
    border-color: #80deea;
}}

/* Buttons */
button, .stButton>button {{
    background: linear-gradient(90deg, #00bcd4, #0097a7);
    color: white;
    border-radius: 12px;
    padding: 8px 16px;
    font-weight: bold;
    transition: all 0.3s ease;
    border: none;
}}
button:hover, .stButton>button:hover {{
    background: linear-gradient(90deg, #0097a7, #00796b);
    transform: scale(1.05);
}}

/* Add subtle shadow to all cards/containers */
.stCard, .stAlert {{
    box-shadow: 0 8px 20px rgba(0,0,0,0.3);
    border-radius: 15px;
    padding: 15px;
}}

/* Align sidebar selectboxes nicely */
section[data-testid="stSidebar"] .stSelectbox {{
    margin-bottom: 15px;
}}

/* Customize download buttons */
div.stDownloadButton>button {{
    background: linear-gradient(90deg, #ff8a65, #ff5722);
    color: #fff;
    border-radius: 12px;
    font-weight: bold;
    padding: 8px 16px;
    transition: all 0.3s ease;
}}
div.stDownloadButton>button:hover {{
    background: linear-gradient(90deg, #ff5722, #e64a19);
    transform: scale(1.05);
}}
</style>

    """,
    unsafe_allow_html=True
)

st.title("Multi-Image AI Storyteller")
st.markdown("Upload images -> Generate Story -> export as PDF/Audio")

with st.sidebar:
  tone=st.selectbox("Select Tone",["whimsical","adventurous","romantic","suspence","wattpad","mysterious"])
  length_label=st.selectbox("Select Length",["short(200-300 words)","medium(300-600 words)","long(600-1000 words)"])
 
uploaded_images=st.file_uploader("Upload Images",type=["jpg","jpeg","png"],accept_multiple_files=True)

#caption model
@st.cache_resource
def load_models():
   processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
   model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large").to("cuda" if torch.cuda.is_available() else "cpu")
   return processor, model
processor, blip_model = load_models()


#config gemini
genai.configure(api_key=GEMINI_API_KEY)

@st.cache_resource
def load_gemini_model():
   return genai.GenerativeModel(model_name="models/gemini-2.5-flash")
gemini_model = load_gemini_model()


#captioning the images
def get_captions(images):
  captions=[]
  for img in images:
    if img.mode!="RGB":
      img=img.convert("RGB")
    inputs=processor(images=img,return_tensors="pt").to(blip_model.device)
    out=blip_model.generate(**inputs)
    caption=processor.decode(out[0],skip_special_tokens=True)
    captions.append(caption)
  return captions

#story generation
def generate_story(captions, tone, length_label):
   length_map = {
       "Short (200-300 words)": (200, 300, 800),
       "Medium (300-600 words)": (300, 600, 1200),
       "Long (600-1000 words)": (600, 1000, 1600)
    }
   min_words, max_words, max_tokens = length_map.get(length_label, (300, 600, 1200))
  
   prompt = (
    f"Write a {tone.lower()} story based on these captions:\n\n"
    + "\n".join([f"- {cap}" for cap in captions])
    + "\n\nKeep it positive, safe, and suitable for all ages. Make it {length_label}."
)

   try:
       response = gemini_model.generate_content(
           contents=prompt,
           generation_config=genai.GenerationConfig(
               temperature=0.9,
               top_p=0.95,
               max_output_tokens=max_tokens
           )
       )

       if not response.candidates:
         return "⚠️ No story generated. The model may have filtered the content."
       candidate = response.candidates[0]
       if not candidate.content.parts:
         return "⚠️ The model did not return valid text (possibly filtered)."
       return candidate.content.parts[0].text.strip()
   except Exception as e:
     return f"❌ Error generating story: {e}"



#pdf generation
def create_pdf(story_text, images):
   buffer = io.BytesIO()
   c = canvas.Canvas(buffer, pagesize=A4)
   w, h = A4
   try:
       bg_img = Image.open(requests.get(BACKGROUND_IMAGE_URL, stream=True).raw).convert("RGB")
       bg = ImageReader(bg_img)
       c.drawImage(bg, 0, 0, width=w, height=h)
   except:
       pass
   c.setFont("Helvetica-Bold", 16)
   c.drawString(50, h - 50, "Generated Story")
   text = textwrap.wrap(story_text, 100)
   y = h - 80
   for line in text:
       if y < 80:
           c.showPage()
           y = h - 80
       c.drawString(50, y, line)
       y -= 15
   if images:
       c.showPage()
       c.setFont("Helvetica-Bold", 16)
       c.drawString(50, h - 50, "Uploaded Images")
       x, y = 50, h - 150
       for img in images:
           img.thumbnail((200, 200))
           c.drawImage(ImageReader(img), x, y, width=img.width, height=img.height)
           x += 220
           if x > w - 200:
               x = 50
               y -= 220
   c.save()
   buffer.seek(0)
   return buffer


#audio generation
def create_audio(story):
   audio_bytes = io.BytesIO()
   tts = gTTS(story)
   tts.write_to_fp(audio_bytes)
   audio_bytes.seek(0)
   return audio_bytes

#processing part
if st.button("Generate story")and uploaded_images:
  pil_images=[Image.open(img)for img in uploaded_images]
  with st.spinner("generating captions..."):
    captions=get_captions(pil_images)
    for i,cap in enumerate(captions):
      st.write(f"**Image{i+1}**:{cap}")

  with st.spinner("generating story..."):
    story=generate_story(captions,tone,length_label)
    st.success("story generated successfully")
    st.write(story)

  with st.spinner("generating pdf..."):
    pdf_file=create_pdf(story,pil_images)
    st.download_button("download pdf",data=pdf_file,file_name="generated_story.pdf",mime="application/pdf")

  with st.spinner("generating audio..."):
    audio_file=create_audio(story)
    st.audio(audio_file)
    st.download_button("download story as mp3",data=audio_file,file_name="story.mp3",mime="application/mp3")

elif not uploaded_images:
  st.warning("upload atleast one image to begin ")

