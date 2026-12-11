import joblib
import pandas as pd
import shap

model = joblib.load("models/performance_model.pkl")

df = pd.read_csv("data/students.csv")

print("SHAP Version:")
print(shap.__version__)

print("\nPipeline Steps:")

for name, step in model.named_steps.items():
    print(name, "-", type(step).__name__)

preprocessor = model.steps[0][1]
regressor = model.steps[-1][1]

print("\nSelected Model:")
print(type(regressor).__name__)

print("\nOriginal Features:")
print(list(model.feature_names_in_))

print("\nTransformed Features:")
print(preprocessor.get_feature_names_out())

print("\nNumber of Original Features:")
print(len(model.feature_names_in_))

print("\nNumber of Transformed Features:")
print(len(preprocessor.get_feature_names_out()))

print("\nDataset Shape:")
print(df.shape)