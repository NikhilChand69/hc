import joblib

obj = joblib.load(r"C:\Users\ACER\Desktop\health-diagnosis-\HeartDiseasePrediction\models\preprocessor_disease.pkl")

print("Type:", type(obj))

if isinstance(obj, dict):
    print("Dict keys:", obj.keys())
