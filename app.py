import streamlit as st # type: ignore
import pandas as pd # type: ignore
from sklearn.linear_model import LogisticRegression # type: ignore

st.title("🚢 Titanic Survival Prediction Dashboard")
st.write("Modify passenger metrics below to calculate instant survival risk configurations.")

# Cache training metrics to prevent constant storage re-reads
@st.cache(allow_output_mutation=True)
def load_and_train_titanic():
    # Fixed Path: Targets the correct sub-directory structure
    df = pd.read_csv('Titanic-Dataset.csv/Titanic_train.csv')
    
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])
    
    X = df.drop(columns=['Survived'])
    y = df['Survived']
    return LogisticRegression(max_iter=1000).fit(X, y)

model = load_and_train_titanic()

st.sidebar.header("📋 Passenger Profile Parameters")
pclass = st.sidebar.selectbox("Passenger Ticket Class", [1, 2, 3])
sex = st.sidebar.radio("Gender", ["Male", "Female"])
age = st.sidebar.slider("Age (Years)", 1, 80, 28)
sibsp = st.sidebar.number_input("Siblings/Spouses Aboard", min_value=0, max_value=8, value=0)
parch = st.sidebar.number_input("Parents/Children Aboard", min_value=0, max_value=6, value=0)
fare = st.sidebar.slider("Ticket Fare Paid (£)", 0.0, 500.0, 32.2)
embarked = st.sidebar.selectbox("Port of Embarkation", ["Southampton", "Cherbourg", "Queenstown"])

# Map input elements to operational training indices
sex_numeric = 0 if sex == "Male" else 1
emb_map = {"Southampton": 0, "Cherbourg": 1, "Queenstown": 2}

user_features = [[pclass, sex_numeric, age, sibsp, parch, fare, emb_map[embarked]]]

# Calculate diagnostic evaluations
prediction = model.predict(user_features)[0]
probabilities = model.predict_proba(user_features)[0]

st.subheader("🎯 Diagnostic Estimation Output")
if prediction == 1:
    st.success(f"✅ **Passenger Predicted to Survive!** (Confidence: {probabilities[1]*100:.1f}%)")
else:
    st.error(f"❌ **Passenger Predicted Not to Survive.** (Confidence: {probabilities[0]*100:.1f}%)")