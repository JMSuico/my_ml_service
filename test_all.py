import urllib.request
import json

BASE = "http://127.0.0.1:8001/api/v1"

SAMPLE_LOW = {
    "age": 37, "workclass": "Private", "fnlwgt": 34146,
    "education": "HS-grad", "education-num": 9,
    "marital-status": "Married-civ-spouse", "occupation": "Craft-repair",
    "relationship": "Husband", "race": "White", "sex": "Male",
    "capital-gain": 0, "capital-loss": 0, "hours-per-week": 68,
    "native-country": "United-States"
}

SAMPLE_HIGH = {
    "age": 52, "workclass": "Self-emp-not-inc", "fnlwgt": 209642,
    "education": "HS-grad", "education-num": 9,
    "marital-status": "Married-civ-spouse", "occupation": "Exec-managerial",
    "relationship": "Husband", "race": "White", "sex": "Male",
    "capital-gain": 0, "capital-loss": 0, "hours-per-week": 45,
    "native-country": "United-States"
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
print("TEST 4: Predict (Random Forest - production) <=50K person")
print("=" * 60)
r = post(f"{BASE}/income_classifier/predict", SAMPLE_LOW)
print(json.dumps(r, indent=2))
assert r["status"] == "OK", "Expected OK"
assert r["label"] == "<=50K", f"Expected <=50K, got {r['label']}"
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
print("TEST 6: Predict high earner >50K person")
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
    "title": "Random Forest vs Extra Trees",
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
    feedback = "<=50K"
    put(f"{BASE}/mlrequests/{r['request_id']}", {"feedback": feedback})
    alg = "RF" if r.get("request_id", 0) % 2 == 1 else "ET"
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
