
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# --- 1. Define load_model_and_scaler function and cache it ---
@st.cache_resource
def load_model_and_scaler():
    # Replicate synthetic data generation logic
    n_samples = 1500
    np.random.seed(42) # for reproducibility

    budget = np.random.randint(1000, 100000, n_samples)
    marketing_channel = np.random.choice(['Social Media', 'Email', 'TV Ad', 'Radio Ad', 'Print Ad'], n_samples, p=[0.4, 0.3, 0.1, 0.1, 0.1])
    target_audience = np.random.choice(['Youth', 'Adults', 'Seniors', 'Families', 'Businesses'], n_samples, p=[0.2, 0.3, 0.1, 0.2, 0.2])
    campaign_duration = np.random.randint(7, 91, n_samples)
    seasonal_campaign = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])

    success_prob = 0.3
    success_prob += (budget / 100000) * 0.2

    channel_effect = {'Social Media': 0.15, 'Email': 0.1, 'TV Ad': 0.05, 'Radio Ad': 0.02, 'Print Ad': 0.01}
    success_prob += np.array([channel_effect[c] for c in marketing_channel])

    audience_effect = {'Youth': 0.05, 'Adults': 0.1, 'Seniors': 0.02, 'Families': 0.07, 'Businesses': 0.08}
    success_prob += np.array([audience_effect[a] for a in target_audience])

    success_prob += (np.sin(campaign_duration / 30 * np.pi) * 0.1)
    success_prob += seasonal_campaign * 0.1
    success_prob += np.random.uniform(-0.1, 0.1, n_samples)
    success_prob = np.clip(success_prob, 0.05, 0.95)

    success = (np.random.rand(n_samples) < success_prob).astype(int)

    marketing_df = pd.DataFrame({
        'Budget': budget,
        'Marketing_Channel': marketing_channel,
        'Target_Audience': target_audience,
        'Campaign_Duration_Days': campaign_duration,
        'Seasonal_Campaign': seasonal_campaign,
        'Success': success
    })

    # Replicate data preprocessing and Logistic Regression model training logic
    X = marketing_df.drop('Success', axis=1)
    y = marketing_df['Success']

    categorical_features = ['Marketing_Channel', 'Target_Audience']
    numerical_features = ['Budget', 'Campaign_Duration_Days', 'Seasonal_Campaign']

    X_categorical = pd.get_dummies(X[categorical_features], drop_first=True, prefix=categorical_features)

    scaler = StandardScaler()
    X_numerical_scaled = scaler.fit_transform(X[numerical_features])
    X_numerical_scaled = pd.DataFrame(X_numerical_scaled, columns=numerical_features, index=X.index)

    X_processed = pd.concat([X_numerical_scaled, X_categorical], axis=1)
    training_columns = X_processed.columns.tolist() # Store columns for consistent ordering

    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

    model = LogisticRegression(random_state=42, solver='liblinear')
    model.fit(X_train, y_train)

    return model, scaler, training_columns, categorical_features, numerical_features

# --- 2. Call the cached function to load model and scaler ---
model, scaler, training_columns, categorical_features_base, numerical_features_base = load_model_and_scaler()

# --- 3. Define the predict_campaign_success function (copied from notebook) ---
def predict_campaign_success(new_campaign_data, model, scaler, training_columns, categorical_features, numerical_features):
    """
    Predicts marketing campaign success for new campaign data using the trained model.

    Args:
        new_campaign_data (dict or list of dicts): A dictionary representing a single
            campaign or a list of dictionaries for multiple campaigns.
            Each dictionary must contain the following keys:
            'Budget', 'Marketing_Channel', 'Target_Audience', 'Campaign_Duration_Days', 'Seasonal_Campaign'.
        model: The trained machine learning model.
        scaler: The fitted StandardScaler object.
        training_columns (list): A list of column names in the order the model was trained on.
        categorical_features (list): List of original categorical feature names.
        numerical_features (list): List of original numerical feature names.

    Returns:
        tuple: A tuple containing:
            - predictions (numpy.ndarray): Predicted success outcome (0 for failure, 1 for success).
            - probabilities (numpy.ndarray): Predicted success probability.
    """
    if isinstance(new_campaign_data, dict):
        new_data_df = pd.DataFrame([new_campaign_data])
    elif isinstance(new_campaign_data, list):
        new_data_df = pd.DataFrame(new_campaign_data)
    else:
        raise ValueError("Input must be a dictionary or a list of dictionaries.")

    required_features = categorical_features + numerical_features
    if not all(f in new_data_df.columns for f in required_features):
        missing = [f for f in required_features if f not in new_data_df.columns]
        raise ValueError(f"Missing required features in input data: {missing}")

    original_ohe_cols = [col for col in training_columns if any(col.startswith(f + '_') for f in categorical_features)]
    X_categorical_new_temp = pd.get_dummies(new_data_df[categorical_features], prefix=categorical_features)
    X_categorical_aligned = X_categorical_new_temp.reindex(columns=original_ohe_cols, fill_value=0)
    X_categorical_aligned = X_categorical_aligned.astype(bool)

    X_numerical_scaled_new = scaler.transform(new_data_df[numerical_features])
    X_numerical_scaled_new = pd.DataFrame(X_numerical_scaled_new, columns=numerical_features, index=new_data_df.index)

    X_final_processed = pd.concat([X_numerical_scaled_new, X_categorical_aligned], axis=1)
    X_final_processed = X_final_processed[training_columns]

    predictions = model.predict(X_final_processed)
    probabilities = model.predict_proba(X_final_processed)[:, 1]

    return predictions, probabilities

# --- 4. Streamlit UI ---
st.set_page_config(page_title="Marketing Campaign Success Predictor", layout="centered")

st.title("🎯 Marketing Campaign Success Predictor")
st.write("Adjust the campaign parameters below to estimate the likelihood of success.")

st.sidebar.header("Campaign Parameters")

# Input widgets
budget = st.sidebar.slider("Budget (USD)", 1000, 100000, 50000, step=1000)
marketing_channel = st.sidebar.selectbox("Marketing Channel", ['Social Media', 'Email', 'TV Ad', 'Radio Ad', 'Print Ad'])
target_audience = st.sidebar.selectbox("Target Audience", ['Youth', 'Adults', 'Seniors', 'Families', 'Businesses'])
campaign_duration = st.sidebar.slider("Campaign Duration (Days)", 7, 90, 30)
seasonal_campaign_map = {0: 'No', 1: 'Yes'}
seasonal_campaign_input = st.sidebar.selectbox("Seasonal Campaign", options=[0, 1], format_func=lambda x: seasonal_campaign_map[x])

# Create a dictionary for the new campaign data
new_campaign_input = {
    'Budget': budget,
    'Marketing_Channel': marketing_channel,
    'Target_Audience': target_audience,
    'Campaign_Duration_Days': campaign_duration,
    'Seasonal_Campaign': seasonal_campaign_input
}

st.subheader("Prediction Results")

if st.button("Predict Success"):    
    predictions, probabilities = predict_campaign_success(
        new_campaign_input,
        model,
        scaler,
        training_columns,
        categorical_features_base,
        numerical_features_base
    )

    if predictions[0] == 1:
        st.success(f"**Prediction: Likely to Succeed** (Probability: {probabilities[0]*100:.2f}%) 🎉")
        st.write("This campaign has a high chance of success based on the provided parameters.")
    else:
        st.error(f"**Prediction: Unlikely to Succeed** (Probability: {probabilities[0]*100:.2f}%) 📉")
        st.write("Consider adjusting campaign parameters to improve success likelihood.")

    st.markdown("--- ")
    st.write("**Input Data for Prediction:**")
    st.json(new_campaign_input)
