import streamlit as st
import pandas as pd
import pickle
import os

# Load models and encoders
@st.cache_resource
def load_models():
    # Because app is inside app/ folder, we need to go up one level to access models/
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, 'models', 'best_model.pkl')
    encoder_path = os.path.join(base_dir, 'models', 'label_encoders.pkl')
    cols_path = os.path.join(base_dir, 'models', 'train_columns.pkl')
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(encoder_path, 'rb') as f:
        encoders = pickle.load(f)
    with open(cols_path, 'rb') as f:
        train_cols = pickle.load(f)
        
    return model, encoders, train_cols

st.title("Restaurant Rating Prediction 🍽️")
st.write("Enter the restaurant details below to predict its aggregate rating.")

try:
    model, encoders, train_cols = load_models()
except FileNotFoundError:
    st.error("Model files not found. Please ensure the model has been trained and saved in the 'models' directory.")
    st.stop()

# Input form
with st.form("prediction_form"):
    st.header("Restaurant Features")
    
    col1, col2 = st.columns(2)
    with col1:
        city = st.text_input("City", "New Delhi")
        locality = st.text_input("Locality", "Connaught Place")
        cuisines = st.text_input("Cuisines", "North Indian")
        cost = st.number_input("Average Cost for two", min_value=0, value=800)
        price_range = st.selectbox("Price range", [1, 2, 3, 4])
        
    with col2:
        currency = st.selectbox("Currency", encoders['Currency'].classes_ if 'Currency' in encoders else ['Indian Rupees(Rs.)'])
        table_booking = st.selectbox("Has Table booking", ['Yes', 'No'])
        online_delivery = st.selectbox("Has Online delivery", ['Yes', 'No'])
        delivering_now = st.selectbox("Is delivering now", ['Yes', 'No'])
        switch_menu = st.selectbox("Switch to order menu", ['Yes', 'No'])
        votes = st.number_input("Votes", min_value=0, value=250)
        
    submit = st.form_submit_button("Predict Rating")

if submit:
    # Prepare input data
    input_data = {
        'City': city.lower(),
        'Locality': locality.lower(),
        'Cuisines': cuisines.lower(),
        'Average Cost for two': cost,
        'Currency': currency,
        'Has Table booking': table_booking,
        'Has Online delivery': online_delivery,
        'Is delivering now': delivering_now,
        'Switch to order menu': switch_menu,
        'Price range': price_range,
        'Votes': votes,
        'Longitude': 0.0,
        'Latitude': 0.0
    }
    
    sample_df = pd.DataFrame([input_data])
    
    # Fill missing with 0
    missing_cols = set(train_cols) - set(sample_df.columns)
    for c in missing_cols:
        sample_df[c] = 0
        
    sample_df = sample_df[train_cols]
    
    # Apply encoders
    for col in encoders:
        if col in sample_df.columns:
            try:
                # Need to match the casing used during training for 'Yes'/'No' if they were lowercased
                # Let's check if the original data had them lowercase. In train.py, we only lowercased specific columns
                val = sample_df[col].iloc[0]
                if col in ['City', 'Locality', 'Cuisines']:
                    val = str(val).lower()
                sample_df[col] = encoders[col].transform([val])
            except ValueError:
                # If an unseen label is provided, use 0 as a fallback
                sample_df[col] = 0
                
    prediction = model.predict(sample_df)[0]
    
    # Cap prediction between 0 and 5
    prediction = max(0.0, min(5.0, prediction))
    
    st.success(f"### Predicted Restaurant Rating: {prediction:.2f} / 5.0")
    
    # Display feature importance context
    st.info("💡 Insights: Features like 'Votes', 'Average Cost for two', and 'Price range' strongly influence the rating based on our Random Forest model analysis.")
