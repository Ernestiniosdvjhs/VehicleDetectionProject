import streamlit as st
import requests
import cv2
import numpy as np
from PIL import Image
import io
import base64
import pandas as pd
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title="Vehicle Detection", page_icon="🚗", layout="wide")

API_URL = "http://localhost:8000"

st.sidebar.title("Settings")

try:
    r = requests.get(f"{API_URL}/models", timeout=3)
    if r.status_code == 200:
        data = r.json()
        models = data.get('models', [])
    else:
        models = []
except:
    models = []

if models:
    model_options = []
    for m in models:
        name = m.get('name', 'Unknown')
        loaded = m.get('loaded', False)
        label = f"{'LOADED' if loaded else 'NOT LOADED'} {name}"
        if m.get('type'):
            label += f" ({m['type']})"
        model_options.append(label)
    
    selected_idx = st.sidebar.selectbox(
        "Model selection",
        range(len(model_options)),
        format_func=lambda i: model_options[i]
    )
    
    selected_model = models[selected_idx]
    model_id = selected_model.get('id', 'yolo')
    model_loaded = selected_model.get('loaded', False)
    
    if model_loaded:
        st.sidebar.success("Model loaded")
    else:
        st.sidebar.error("Model NOT loaded")
    
    if selected_model.get('framework'):
        st.sidebar.caption(f"Framework: {selected_model['framework']}")
    if selected_model.get('num_classes'):
        st.sidebar.caption(f"Classes: {selected_model['num_classes']}")
else:
    st.sidebar.error("Models not found")
    model_id = "yolo"

conf_thresh = st.sidebar.slider(
    "Confidence threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.25,
    step=0.05
)

st.sidebar.divider()

try:
    r = requests.get(f"{API_URL}/stats", timeout=2)
    if r.status_code == 200:
        data = r.json()
        st.sidebar.metric("Total detections", data.get('total_detections', 0))
except:
    pass

st.sidebar.caption(f"API: {API_URL}")

st.title("Vehicle Detection System")

tab1, tab2, tab3 = st.tabs(["Detection", "Statistics", "History"])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload image")
        uploaded_file = st.file_uploader(
            "Select file",
            type=['jpg', 'jpeg', 'png', 'bmp', 'tiff']
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Original", use_column_width=True)
            
            if st.button("Detect objects", type="primary", use_container_width=True):
                with st.spinner("Processing..."):
                    try:
                        files = {'file': (uploaded_file.name, uploaded_file.getvalue(), 'image/jpeg')}
                        params = {'model_type': model_id, 'conf_thresh': conf_thresh}
                        
                        response = requests.post(
                            f"{API_URL}/predict",
                            files=files,
                            params=params,
                            timeout=30
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            
                            if result.get('success'):
                                detections = result.get('detections', [])
                                num_objects = result.get('num_objects', 0)
                                
                                with col2:
                                    st.subheader(f"Result ({num_objects} objects)")
                                    
                                    if result.get('annotated_image'):
                                        img_data = base64.b64decode(result['annotated_image'])
                                        annotated_img = Image.open(io.BytesIO(img_data))
                                        st.image(annotated_img, caption=f"Detected: {num_objects}", use_column_width=True)
                                    
                                    st.caption(f"Time: {result.get('processing_time', 0):.3f}s")
                                    st.caption(f"Model: {result.get('model_name', 'YOLO')}")
                                    
                                    if detections:
                                        st.divider()
                                        st.subheader("Details")
                                        
                                        df = pd.DataFrame(detections)
                                        df['confidence'] = df['confidence'].apply(lambda x: f"{x:.2%}")
                                        st.dataframe(df[['class_name', 'confidence']], use_container_width=True)
                            else:
                                st.error(f"Error: {result.get('error', 'Unknown error')}")
                        else:
                            st.error(f"API error: {response.status_code}")
                    except Exception as e:
                        st.error(f"Error: {e}")

with tab2:
    st.subheader("Service statistics")
    
    try:
        r = requests.get(f"{API_URL}/stats", timeout=2)
        if r.status_code == 200:
            data = r.json()
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total detections", data.get('total_detections', 0))
            
            if data.get('by_model'):
                df = pd.DataFrame(data['by_model'])
                fig = px.bar(df, x='model_name', y='cnt', title='Detections by model')
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data")
    except:
        st.warning("No data")

with tab3:
    st.subheader("Detection history")
    
    try:
        r = requests.get(f"{API_URL}/history?limit=50", timeout=2)
        if r.status_code == 200:
            data = r.json()
            if data:
                df = pd.DataFrame(data)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                st.dataframe(
                    df[['timestamp', 'filename', 'model_name', 'num_objects']],
                    use_container_width=True
                )
                
                csv = df.to_csv(index=False)
                st.download_button(
                    "Download CSV",
                    csv,
                    f"history_{datetime.now().strftime('%Y%m%d')}.csv",
                    "text/csv"
                )
            else:
                st.info("History is empty")
        else:
            st.info("History is empty")
    except:
        st.info("History is empty")