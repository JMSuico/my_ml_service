import requests

BASE = "http://127.0.0.1:8001/api/v1"

# Step 1: Create A/B test (algorithm 1 = RF, algorithm 2 = ET)
print("Creating A/B test...")
response = requests.post(f"{BASE}/abtests", json={
    "title": "RF vs ET - Student Performance",
    "created_by": "demo_user",
    "parent_mlalgorithm_1": 1,
    "parent_mlalgorithm_2": 2
})
ab_test = response.json()
print("A/B Test created:", ab_test)
ab_test_id = ab_test["id"]

# Step 2: Send 100 predictions with correct answers as feedback
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv(r'C:\Users\provu\Desktop\my_ml_service\StudentPerformanceFactors.csv')
df['performance'] = df['Exam_Score'].apply(lambda x: 'High' if x >= 70 else 'Low')
X = df[[c for c in df.columns if c not in ['Exam_Score', 'performance']]]
y = df['performance']
_, X_test, _, y_test = train_test_split(X, y, test_size=0.3, random_state=1234)

print("\nSending 100 predictions with feedback...")
for i in range(100):
    import json as _json
    # Convert numpy types to native Python types
    input_data = _json.loads(X_test.iloc[i].to_json())
    correct_label = y_test.iloc[i]

    r = requests.post(
        f"{BASE}/income_classifier/predict?status=ab_testing",
        json=input_data
    ).json()

    requests.put(
        f"{BASE}/mlrequests/{r['request_id']}",
        json={"feedback": correct_label}
    )

    if (i + 1) % 25 == 0:
        print(f"  Sent {i+1}/100 predictions...")

# Step 3: Stop the A/B test and see the winner
print("\nStopping A/B test...")
result = requests.post(f"{BASE}/stop_ab_test/{ab_test_id}").json()
print("Result:", result)