from pathlib import Path

import joblib
import pandas as pd


class RandomForestClassifier:
    def __init__(self):
        project_root = Path(__file__).resolve().parents[5]
        research_dir = project_root / "research"

        self.values_fill_missing = joblib.load(research_dir / "train_mode.joblib")
        self.encoders = joblib.load(research_dir / "encoders.joblib")
        self.model = joblib.load(research_dir / "random_forest.joblib")

    def preprocessing(self, input_data):
        input_data = pd.DataFrame(input_data, index=[0])

        # fill missing values
        input_data = input_data.fillna(self.values_fill_missing)

        # encode categorical columns (13 columns for Student dataset)
        for column in [
            "Parental_Involvement", "Access_to_Resources",
            "Extracurricular_Activities", "Motivation_Level",
            "Internet_Access", "Family_Income", "Teacher_Quality",
            "School_Type", "Peer_Influence", "Learning_Disabilities",
            "Parental_Education_Level", "Distance_from_Home", "Gender",
        ]:
            input_data[column] = self.encoders[column].transform(input_data[column])

        return input_data

    def predict(self, input_data):
        return self.model.predict_proba(input_data)

    def postprocessing(self, input_data):
        # index [0] = probability of 'High' (model classes_ = ['High', 'Low'])
        label = "Low"
        if input_data[0] > 0.5:
            label = "High"
        return {"probability": float(input_data[0]), "label": label, "status": "OK"}

    def compute_prediction(self, input_data):
        try:
            input_data = self.preprocessing(input_data)
            prediction = self.predict(input_data)[0]
            prediction = self.postprocessing(prediction)
        except Exception as e:
            return {"status": "Error", "message": str(e)}

        return prediction