import streamlit as st
import pandas as pd
import numpy as np
import pickle
import io

# Page configuration
st.set_page_config(
    page_title="Student Pass/Fail Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border-radius: 0.5rem;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #1565c0;
    }
</style>
""", unsafe_allow_html=True)

with open('model.pkl','rb') as f:
    model = pickle.load(f)
with open('encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)
# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = model
if 'encoders' not in st.session_state:
    st.session_state.encoders = encoders
if 'feature_columns' not in st.session_state:
    st.session_state.feature_columns = ['Gender', 'Study_Hours_per_Week', 'Attendance_Rate', 'Past_Exam_Scores','Parental_Education_Level', 'Internet_Access_at_Home','Extracurricular_Activities', 'Final_Exam_Score']
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = True



def predict_single_student(model, encoders, feature_columns, student_data):
    """Make prediction for a single student"""
    # Create DataFrame with student data
    df_input = pd.DataFrame([student_data])
    
    # Transform categorical variables
    if 'Gender' in df_input.columns and 'Gender' in encoders:
        df_input['Gender'] = encoders['Gender'].transform(df_input['Gender'])
    
    if 'Internet_Access_at_Home' in df_input.columns and 'Internet_Access_at_Home' in encoders:
        df_input['Internet_Access_at_Home'] = encoders['Internet_Access_at_Home'].transform(df_input['Internet_Access_at_Home'])
    
    if 'Extracurricular_Activities' in df_input.columns and 'Extracurricular_Activities' in encoders:
        df_input['Extracurricular_Activities'] = encoders['Extracurricular_Activities'].transform(df_input['Extracurricular_Activities'])
    
    # Map education level
    if 'Parental_Education_Level' in df_input.columns:
        education_mapping = {
            'No Education': 0,
            'Primary School': 1,
            'Middle School': 2,
            'High School': 3,
            'College': 4,
            'Graduate': 5
        }
        df_input['Parental_Education_Level'] = df_input['Parental_Education_Level'].map(education_mapping)
    
    # Ensure columns match training data
    df_input = df_input[feature_columns]
    
    # Make prediction
    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0]
    
    return prediction, probability

# Main app
def main():
    st.markdown('<h1 class="main-header">Student Performance Prediction System</h1>', unsafe_allow_html=True)
    
    
    
    
    st.header("🔮 Make Predictions")
    
    if not st.session_state.model_trained:
        st.error("Please train the model first in the 'Model Training' section.")
        return
    
    st.subheader("👨‍🎓 Student Information")
    
    # Input form
    col1, col2 = st.columns(2)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        study_hours = st.number_input("Study Hours per Week", min_value=0, max_value=50, value=20)
        attendance_rate = st.number_input("Attendance Rate (%)", min_value=0.0, max_value=100.0, value=80.0)
        past_exam_scores = st.number_input("Past Exam Scores", min_value=0, max_value=100, value=75)
    
    with col2:
        parental_education = st.selectbox("Parental Education Level", 
                                        ["No Education", "Primary School", "Middle School", 
                                            "High School", "College", "Graduate"])
        internet_access = st.selectbox("Internet Access at Home", ["Yes", "No"])
        extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
        final_exam_score = st.number_input("Final Exam Score", min_value=0, max_value=100, value=70)
    
    # Make prediction
    if st.button("🎯 Predict Pass/Fail"):
        student_data = {
            'Gender': gender,
            'Study_Hours_per_Week': study_hours,
            'Attendance_Rate': attendance_rate,
            'Past_Exam_Scores': past_exam_scores,
            'Parental_Education_Level': parental_education,
            'Internet_Access_at_Home': internet_access,
            'Extracurricular_Activities': extracurricular,
            'Final_Exam_Score': final_exam_score
        }
        
        prediction, probability = predict_single_student(
            st.session_state.model, 
            st.session_state.encoders, 
            st.session_state.feature_columns, 
            student_data
        )
        
        # Display result
        result = "Pass" if prediction == 1 else "Fail"
        confidence = probability[prediction] * 100
        
        if result == "Pass":
            st.success(f"✅ Prediction: **{result}** (Confidence: {confidence:.1f}%)")
        else:
            st.error(f"❌ Prediction: **{result}** (Confidence: {confidence:.1f}%)")
        
        # Show probability distribution

if __name__ == "__main__":
    main()