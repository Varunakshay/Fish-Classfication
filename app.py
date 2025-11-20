import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

model = load_model('best_mobilenet.h5')  # or best_simple_cnn.h5
class_names = ['class1','class2','class3']  # replace with your real names in order

st.title("Fish Classifier 🐟")
uploaded = st.file_uploader("Upload a fish image", type=['jpg','png','jpeg'])

if uploaded is not None:
    img = image.load_img(uploaded, target_size=(224,224))
    st.image(img, caption='Uploaded image', use_column_width=True)
    x = image.img_to_array(img)/255.0
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)[0]
    idx = np.argmax(preds)
    st.write("I think this is:", class_names[idx])
    st.write("Confidence:", float(preds[idx]))
