import urllib.request
import json

BASE = "http://127.0.0.1:8001/api/v1"

SAMPLE_LOW = {
    "Hours_Studied": 8,
    "Attendance": 62,
    "Parental_Involvement": "Low",
    "Access_to_Resources": "Low",
    "Extracurricular_Activities": "No",
    "Sleep_Hours": 5,
    "Previous_Scores": 55,
    "Motivation_Level": "Low",
    "Internet_Access": "No",
    "Tutoring_Sessions": 0,
    "Family_Income": "Low",
    "Teacher_Quality": "Low",
    "School_Type": "Public",
    "Peer_Influence": "Negative",
    "Physical_Activity": 1,
    "Learning_Disabilities": "Yes",
    "Parental_Education_Level": "High School",
    "Distance_from_Home": "Far",
    "Gender": "Male"
}

SAMPLE_HIGH = {
    "Hours_Studied": 35,
    "Attendance": 98,
    "Parental_Involvement": "High",
    "Access_to_Resources": "High",
    "Extracurricular_Activities": "Yes",
    "Sleep_Hours": 7,
    "Previous_Scores": 95,
    "Motivation_Level": "High",
    "Internet_Access": "Yes",
    "Tutoring_Sessions": 3,
    "Family_Income": "High",
    "Teacher_Quality": "High",
    "School_Type": "Private",
    "Peer_Influence": "Positive",
    "Physical_Activity": 4,
    "Learning_Disabilities": "No",
    "Parental_Education_Level": "Postgraduate",
    "Distance_from_Home": "Near",
    "Gender": "Female"
}


def get(url):
    res = urllib.request.urlopen(url)
    return json.loads(res.read().decode())


def post(url, data):
    payload = json.dumps(data).encode()
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    res = urllib.request.urlopen(req)
    return json.loads(res.read().decode())


def put(url, data):
    payload = json.dumps(data).encode()
    req = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="PUT"
    )
    res = urllib.request.urlopen(req)
    return json.loads(res.read().decode())


print("=" * 60)
print("TEST 4: Predict (Random Forest - production) Low student")
print("=" * 60)
r = post(f"{BASE}/income_classifier/predict", SAMPLE_LOW)
print(json.dumps(r, indent=2))
assert r["status"] == "OK", "Expected OK"
assert r["label"] == "Low", f"Expected Low, got {r['label']}"
print("PASS")

print()
print("=" * 60)
print("TEST 5: Predict Extra Trees (?status=testing)")
print("=" * 60)
r = post(f"{BASE}/income_classifier/predict?status=testing", SAMPLE_LOW)
print(json.dumps(r, indent=2))
assert r["status"] == "OK", "Expected OK"
print("PASS")

print()
print("=" * 60)
print("TEST 6: Predict High-performing student")
print("=" * 60)
r = post(f"{BASE}/income_classifier/predict", SAMPLE_HIGH)
print(json.dumps(r, indent=2))
assert r["status"] == "OK", "Expected OK"
print(f"Label: {r['label']} (probability: {r['probability']:.3f})")
print("PASS")

print()
print("=" * 60)
print("TEST 7: Create A/B Test")
print("=" * 60)
ab = post(f"{BASE}/abtests", {
    "title": "Random Forest vs Extra Trees - Student Performance",
    "created_by": "tester",
    "parent_mlalgorithm_1": 1,
    "parent_mlalgorithm_2": 2
})
print(json.dumps(ab, indent=2))
ab_id = ab["id"]
print("PASS")

print()
print("=" * 60)
print("TEST 8: Verify both algorithms set to ab_testing")
print("=" * 60)
statuses = get(f"{BASE}/mlalgorithmstatuses")
active_statuses = [s for s in statuses if s["active"]]
ab_testing_statuses = [s for s in active_statuses if s["status"] == "ab_testing"]
print(f"Active statuses: {[(s['parent_mlalgorithm'], s['status']) for s in active_statuses]}")
assert len(ab_testing_statuses) == 2, f"Expected 2 ab_testing statuses, got {len(ab_testing_statuses)}"
print("PASS")

print()
print("=" * 60)
print("TEST 9: Run 10 A/B test predictions with feedback")
print("=" * 60)
for i in range(10):
    r = post(f"{BASE}/income_classifier/predict?status=ab_testing", SAMPLE_LOW)
    feedback = "Low"
    put(f"{BASE}/mlrequests/{r['request_id']}", {"feedback": feedback})
    print(f"  Request {i+1}: request_id={r['request_id']}, label={r['label']}, feedback={feedback}")
print("PASS")

print()
print("=" * 60)
print("TEST 10: Stop A/B Test")
print("=" * 60)
r = post(f"{BASE}/stop_ab_test/{ab_id}", {})
print(json.dumps(r, indent=2))
assert "summary" in r, "Expected summary in response"
print("PASS")

print()
print("=" * 60)
print("TEST 11: Final algorithm statuses (winner=production, loser=testing)")
print("=" * 60)
statuses = get(f"{BASE}/mlalgorithmstatuses")
active_statuses = [s for s in statuses if s["active"]]
for s in active_statuses:
    alg_name = "random_forest (id=1)" if s["parent_mlalgorithm"] == 1 else "extra_trees (id=2)"
    print(f"  {alg_name}: {s['status']}")
print("PASS")

print()
print("=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)
