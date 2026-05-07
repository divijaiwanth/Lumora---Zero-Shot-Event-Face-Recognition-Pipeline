import os
import sys
import tempfile
import streamlit as st
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline.search import FaceSearchPipeline
from utils.image_utils import load_image_cv2, draw_bounding_box
from utils.config import RAW_DATA_DIR

st.set_page_config(page_title="Event Face Search", layout="wide")

@st.cache_resource
def load_pipeline(model_type):
    """Cache the pipeline so weights and FAISS index remain in memory."""
    try:
        return FaceSearchPipeline(model_type=model_type)
    except Exception as e:
        st.error(f"Failed to load pipeline: {e}")
        return None

def get_event_folders():
    """Returns a list of event_ids available in the raw data folder."""
    if not os.path.exists(RAW_DATA_DIR):
        return []
    return [d for d in os.listdir(RAW_DATA_DIR) if os.path.isdir(os.path.join(RAW_DATA_DIR, d))]

def main():
    st.title("📸 Event Photography Face Search")
    st.markdown("Upload a selfie to find all instances of this person in the event galleries.")

    st.sidebar.title("Settings")
    model_choice = st.sidebar.radio("Embedding Model", ["InsightFace (Default)", "Fine-Tuned ResNet50 (chitmod)"])
    model_type_map = {
        "InsightFace (Default)": "insightface",
        "Fine-Tuned ResNet50 (chitmod)": "resnet50"
    }
    selected_model_type = model_type_map[model_choice]

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Note:** If you switch models, you must have an existing index for that model. "
                        "Different models produce incompatible embedding spaces, "
                        "so you must regenerate embeddings for ALL images when you switch!")

    pipeline = load_pipeline(selected_model_type)
    if pipeline is None:
        st.stop()

    if pipeline.index is None:
        st.warning(f"FAISS Index not found for model `{selected_model_type}`! "
                   f"Please run `python pipeline/embed.py --model {selected_model_type}` "
                   f"and `python pipeline/index.py --model {selected_model_type}`.")
        st.stop()

    events = ["All Events (Global Search)"] + get_event_folders()
    
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Query Image")
        uploaded_file = st.file_uploader("Upload Selfie", type=["jpg", "jpeg", "png"])
        
        selected_event = st.selectbox("Focus Search on Event (Optional)", events)
        event_filter = None if selected_event.startswith("All") else selected_event
        
        top_k = st.slider("Number of Matches", min_value=1, max_value=20, value=5)

    if uploaded_file is not None:
        with col1:
            query_image = Image.open(uploaded_file)
            st.image(query_image, caption="Uploaded Selfie", use_container_width=True)
            
        with st.spinner("Embedding selfie and searching vector database..."):
            # Save uploaded bytes to a temporary file for OpenCV to read easily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp:
                query_image.convert('RGB').save(tmp.name)
                tmp_path = tmp.name
                
            results = pipeline.search_image(tmp_path, top_k=top_k, event_id=event_filter)
            
            # Clean up temp file
            os.remove(tmp_path)

        with col2:
            st.subheader("Match Results")
            if not results:
                st.info("No matches found or no face detected in the query image.")
            else:
                for i, res in enumerate(results):
                    score = res['similarity_score']
                    img_path = res['image_path']
                    event_id = res['event_id']
                    bbox = res['bbox']
                    
                    # Convert absolute paths via resolving from project root if necessary
                    # Assuming image_path is relative to root or absolute
                    abs_path = img_path if os.path.isabs(img_path) else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", img_path))
                    
                    st.markdown(f"**#{i+1} | Score: {score:.4f} | Event: {event_id}**")
                    
                    try:
                        matched_img_cv = load_image_cv2(abs_path)
                        # Draw bounding box around the matched face so user sees *which* face matched
                        matched_img_cv = draw_bounding_box(matched_img_cv, bbox, color=(0, 255, 0), thickness=3)
                        st.image(matched_img_cv, use_container_width=True)
                    except Exception as e:
                        st.error(f"Cannot load image {img_path}: {e}")
                        
                    st.markdown("---")

if __name__ == "__main__":
    main()
