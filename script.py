import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


raw_df = pd.read_csv('data.csv')  #location of where the dataset is located on the device 


train_val_df, test_df = train_test_split(raw_df , test_size= 0.2 , random_state= 42)
train_df, val_df = train_test_split(train_val_df , test_size= 0.25, random_state= 42)

inputs = [col for col in train_df.columns if col not in ['id', 'diagnosis', 'Unnamed: 32']]
target_col = 'diagnosis'

train_inputs = train_df[inputs].copy()
train_target = train_df[target_col].copy()

val_inputs = val_df[inputs].copy()
val_target = val_df[target_col].copy()

test_inputs = test_df[inputs].copy()
test_target = test_df[target_col].copy()


numeric_cols = train_inputs.select_dtypes(include=np.number).columns.tolist()
categorical_cols = train_inputs.select_dtypes(include = ['str' , 'object']).columns.tolist()

numeric_trans = Pipeline([
    ('scaler' , MinMaxScaler())
])

categorical_trans = Pipeline([
    ('one hot' , OneHotEncoder(handle_unknown= 'ignore' , sparse_output= False))
])

preprocessor = ColumnTransformer([
    ('numeric' , numeric_trans , numeric_cols),
    ('categorical' , categorical_trans , categorical_cols)
])

preprocessor.fit(train_inputs)

feature_names = preprocessor.get_feature_names_out()

train_inputs = pd.DataFrame(
    preprocessor.transform(train_inputs),
    columns= preprocessor.get_feature_names_out()
)

val_inputs = pd.DataFrame(
    preprocessor.transform(val_inputs),
    columns= preprocessor.get_feature_names_out()
)

test_inputs = pd.DataFrame(
    preprocessor.transform(test_inputs),
    columns= preprocessor.get_feature_names_out()
)


model =LogisticRegression(solver= 'newton-cg' , max_iter= 100 , tol= 0.00001)

model.fit(train_inputs , train_target)

print(model.score(train_inputs , train_target))
print(model.score(val_inputs , val_target))
print(model.score(test_inputs , test_target))


patient = pd.DataFrame([{
    'radius_mean': 17.99,
    'texture_mean': 10.38,
    'perimeter_mean': 122.80,
    'area_mean': 1001.0,
    'smoothness_mean': 0.11840,
    'compactness_mean': 0.27760,
    'concavity_mean': 0.30010,
    'concave points_mean': 0.14710,
    'symmetry_mean': 0.2419,
    'fractal_dimension_mean': 0.07871,

    'radius_se': 1.0950,
    'texture_se': 0.9053,
    'perimeter_se': 8.589,
    'area_se': 153.40,
    'smoothness_se': 0.006399,
    'compactness_se': 0.04904,
    'concavity_se': 0.05373,
    'concave points_se': 0.01587,
    'symmetry_se': 0.03003,
    'fractal_dimension_se': 0.006193,

    'radius_worst': 25.38,
    'texture_worst': 17.33,
    'perimeter_worst': 184.60,
    'area_worst': 2019.0,
    'smoothness_worst': 0.1622,
    'compactness_worst': 0.6656,
    'concavity_worst': 0.7119,
    'concave points_worst': 0.2654,
    'symmetry_worst': 0.4601,
    'fractal_dimension_worst': 0.11890
}])



patient_processed = pd.DataFrame(
    preprocessor.transform(patient),
    columns=preprocessor.get_feature_names_out()
)

prediction = model.predict(patient_processed)
probability = model.predict_proba(patient_processed)

print("Prediction:", prediction[0])
print("Probability:", probability[0])

