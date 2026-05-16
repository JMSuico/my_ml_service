# 🔬 Deep Analysis: `my_ml_service` Project

> **Django + ML Serving tutorial project by [deploymachinelearning.com](https://www.deploymachinelearning.com)**
> Upgraded to newer Python and Django — but several breakages introduced during the upgrade need fixing.

---

## 1. Project Structure Map

```
my_ml_service/
├── .venv/                          # New virtual environment (current)
├── venv/                           # OLD virtual environment (legacy, can be deleted)
├── backend/
│   └── server/
│       ├── manage.py               # Django CLI entry point
│       ├── db.sqlite3              # SQLite database (already migrated)
│       ├── server/                 # Django project config package
│       │   ├── settings.py         # ✅ Using Django 6.0.5, sqlite3 DB
│       │   ├── urls.py             # ✅ Routes admin + apps.endpoints.urls
│       │   ├── wsgi.py             # ⚠️ PROBLEM: loads registry at startup
│       │   └── asgi.py
│       ├── apps/
│       │   ├── endpoints/          # REST API models + views
│       │   │   ├── models.py       # ✅ Endpoint, MLAlgorithm, MLAlgorithmStatus, MLRequest
│       │   │   ├── views.py        # ✅ PredictView, ViewSets
│       │   │   ├── serializers.py  # ⚠️ INCOMPLETE — missing MLAlgorithmStatus + ABTest
│       │   │   ├── urls.py         # ✅ REST router + predict URL
│       │   │   ├── admin.py        # ⚠️ Models not registered in admin
│       │   │   ├── apps.py
│       │   │   ├── tests.py        # ✅ test_predict_view
│       │   │   └── migrations/     # ✅ 0001 + 0002 applied
│       │   └── ml/
│       │       ├── apps.py         # ⚠️ PROBLEM: wrong ready() pattern (duplicates wsgi)
│       │       ├── registry.py     # ⚠️ PROBLEM: has stray RandomForestClassifier class
│       │       ├── tests.py        # ✅ test_rf_algorithm + test_registry
│       │       └── income_classifier/
│       │           ├── __init__.py
│       │           └── random_forest.py  # ✅ Correct, uses Path-based artifact loading
│       ├── endpoints/              # ⚠️ ORPHAN FOLDER — old duplicate, NOT in apps/
│       │   ├── models.py           # duplicate models (NOT used)
│       │   ├── views.py            # empty
│       │   ├── admin.py            # has admin registrations
│       │   ├── apps.py
│       │   └── migrations/
│       └── research/               # Empty (wrong location for research files)
├── research/                       # ✅ Jupyter training files
│   ├── train_models.ipynb
│   ├── random_forest.joblib        # 9.4 MB trained model
│   ├── extra_trees.joblib          # 23 MB trained model
│   ├── encoders.joblib             # 1.3 KB label encoders
│   └── train_mode.joblib           # 345 B fill-missing values
├── ml_models/                      # ⚠️ EXTRA directory — not in tutorial structure
│   ├── random_forest_model.joblib  # 1.2 KB — stub/placeholder?
│   └── encoders.joblib             # 5 B — stub/placeholder?
└── docker/                         # Empty (not set up yet)
```

---

## 2. Django Version Upgrade Context

| Component | Tutorial (original) | Your project (current) |
|---|---|---|
| Django | 2.2.4 | **6.0.5** |
| Python | 3.6 | Newer (3.10+) |
| Database | SQLite | SQLite ✅ |
| DRF | 3.10.3 | Installed ✅ |

> The jump from Django 2.2 → 6.0 is a **major version jump** (3 major versions). Several API-breaking changes occurred, especially around URLs.

---

## 3. Critical Issues Found (Bugs & Mismatches)

### 🔴 ISSUE 1 — `registry.py` has a Stray `RandomForestClassifier` class

**File:** `backend/server/apps/ml/registry.py`

Lines 46–65 contain a second, incorrect `RandomForestClassifier` class:
```python
class RandomForestClassifier:   # ← WRONG! Should not be here
    def __init__(self):
        path_to_artifacts = "research/artifacts/model.joblib"  # wrong path
        self.model = joblib.load(path_to_artifacts)
    ...
```
This class:
- Uses a **wrong, nonexistent path** (`research/artifacts/model.joblib`)
- Uses **wrong API** (`model.predict()` not `predict_proba`)
- Has **no pre-processing pipeline** — missing encoders and train_mode fill
- **Will cause an import error** at server startup when `wsgi.py` or `apps.py` loads

**Fix:** Delete lines 46–65 from `registry.py`. The real classifier is in `income_classifier/random_forest.py`.

---

### 🔴 ISSUE 2 — `apps/ml/apps.py` `ready()` Creates a Broken Registry

**File:** `backend/server/apps/ml/apps.py`

The `ready()` method **creates a new local `MLRegistry` instance** that is never stored globally:
```python
def ready(self):
    registry = MLRegistry()  # ← local variable, thrown away!
    rf = RandomForestClassifier()
    registry.add_algorithm(...)  # ← this registry is never accessible
```

**AND** `wsgi.py` **also** tries to register the algorithm. This means:
1. The `apps.py` `ready()` creates a registry that is inaccessible (it's a local var)
2. `wsgi.py` creates a **separate registry** that IS accessible as `server.wsgi.registry`
3. **When running via `manage.py runserver`**, Django uses `asgi.py` not `wsgi.py`, so the `wsgi.py` registry is loaded but the pattern is fragile
4. The `ready()` in `apps.py` also uses wrong owner `"provu"` and a stub algorithm code string

**Fix:** The `apps.py` `ready()` should either be removed or properly expose the registry globally. The correct pattern is: store the registry in `wsgi.py` as a module-level global and import it in views.

---

### 🔴 ISSUE 3 — `serializers.py` is Incomplete (Missing MLAlgorithmStatus + ABTest)

**File:** `backend/server/apps/endpoints/serializers.py`

Current content:
```python
class EndpointSerializer(...)
class MLAlgorithmSerializer(...)
class MLRequestSerializer(...)
```
Missing:
- `MLAlgorithmStatusSerializer` — needed to allow status changes via REST API
- `ABTestSerializer` — needed for A/B testing (Chapter 6 of tutorial)

The `MLAlgorithmSerializer` is also simplified (uses `fields = "__all__"`) — it's missing the `current_status` computed field from the tutorial.

---

### 🔴 ISSUE 4 — `views.py` is Incomplete (Missing ABTest + StopABTest Views)

**File:** `backend/server/apps/endpoints/views.py`

Missing:
- `MLAlgorithmStatusViewSet` — for setting algorithm statuses via REST
- `ABTestViewSet` — for creating A/B tests
- `StopABTestView` — for stopping A/B tests and computing winner

URLs for these are also missing from `urls.py`.

---

### 🟡 ISSUE 5 — Orphan `endpoints/` Folder at Root of `server/`

**Path:** `backend/server/endpoints/` (NOT inside `apps/`)

This appears to be the old `endpoints` app created before it was moved into `apps/`. It is:
- **NOT in `INSTALLED_APPS`** (uses `apps.endpoints.apps.EndpointsConfig`)
- Has its own `migrations/` folder
- Has its own duplicate `models.py` (without `MLAlgorithmStatus`)
- Views are empty

This folder is dead code and should be deleted to avoid confusion.

---

### 🟡 ISSUE 6 — `ml_models/` Directory (Unknown/Unexplained)

**Path:** `my_ml_service/ml_models/`

Contains:
- `random_forest_model.joblib` — **only 1.2 KB** (too small to be a real model)
- `encoders.joblib` — **only 5 bytes** (too small to be real encoders)

These are likely placeholder/stub files or artifacts from a different experiment. The **real, full-size models** are in the `research/` folder:
- `research/random_forest.joblib` — 9.4 MB ✅
- `research/extra_trees.joblib` — 23 MB ✅
- `research/encoders.joblib` — 1.3 KB ✅
- `research/train_mode.joblib` — 345 B ✅

**The `RandomForestClassifier` in `random_forest.py` correctly points to `research/`** using a `Path(__file__).resolve().parents[5]` traversal.

---

### 🟡 ISSUE 7 — `admin.py` Models Not Registered

**File:** `backend/server/apps/endpoints/admin.py`

All 4 models (`Endpoint`, `MLAlgorithm`, `MLAlgorithmStatus`, `MLRequest`) are unregistered in Django Admin. This means you can't browse/manage the data from `http://127.0.0.1:8000/admin/`.

---

### 🟡 ISSUE 8 — `settings.py` Missing `ALLOWED_HOSTS` for Docker/Production

**File:** `backend/server/server/settings.py`

```python
ALLOWED_HOSTS = []   # ← only works for localhost dev
```

For Docker deployment (tutorial chapter 7), this must be:
```python
ALLOWED_HOSTS = ['0.0.0.0', 'localhost', '127.0.0.1']
```

Also missing `STATIC_ROOT` needed for `collectstatic` in Docker:
```python
STATIC_ROOT = BASE_DIR / 'static'
```

---

### 🟡 ISSUE 9 — `research/` Inside `backend/server/` is Empty

**Path:** `backend/server/research/` — **empty**

The `__init__` path resolution in `random_forest.py` uses `.parents[5]` to go up 5 levels to the project root, then appends `research/`. This correctly points to `my_ml_service/research/`. But this `backend/server/research/` folder is an empty ghost directory — safe to delete.

---

### 🟡 ISSUE 10 — `ml_models/` Has Wrong/Stub Models

The path in `registry.py`'s stray class points to:
```python
"research/artifacts/model.joblib"
```
This path doesn't exist anywhere in the project. This would cause a `FileNotFoundError` at startup if this class were used.

---

## 4. File-by-File Health Summary

| File | Status | Issue |
|---|---|---|
| `server/settings.py` | 🟡 Minor | Missing `ALLOWED_HOSTS` fix + `STATIC_ROOT` |
| `server/urls.py` | ✅ OK | Routes endpoints correctly |
| `server/wsgi.py` | 🟡 Minor | Works but fragile; registry loading could fail silently |
| `apps/endpoints/models.py` | ✅ OK | Correct 4-model schema |
| `apps/endpoints/serializers.py` | 🟡 Incomplete | Missing `MLAlgorithmStatus` + `ABTest` serializers |
| `apps/endpoints/views.py` | 🟡 Incomplete | Missing ABTest views |
| `apps/endpoints/urls.py` | 🟡 Incomplete | Missing ABTest + StopABTest URLs |
| `apps/endpoints/admin.py` | 🟡 Minor | Models not registered |
| `apps/endpoints/tests.py` | ✅ OK | Correct test for predict view |
| `apps/ml/registry.py` | 🔴 Bug | Has stray, broken `RandomForestClassifier` class |
| `apps/ml/apps.py` | 🔴 Bug | `ready()` creates useless local registry; wrong owner/code |
| `apps/ml/income_classifier/random_forest.py` | ✅ OK | Path-based loading is correct for upgraded Django |
| `apps/ml/tests.py` | ✅ OK | Tests for RF algorithm and registry |
| `endpoints/` (root, outside apps/) | 🔴 Orphan | Dead code — old duplicate folder |

---

## 5. How the System Works (When Fixed)

```
HTTP POST /api/v1/income_classifier/predict
        │
        ▼
PredictView (views.py)
        │  Looks up MLAlgorithm in DB by endpoint name + status
        │
        ▼
registry.endpoints[alg_id]          ← global dict in wsgi.py
        │
        ▼
RandomForestClassifier.compute_prediction(input_data)
        │
        ├── preprocessing()  → loads encoders + fills missing values
        ├── predict()        → runs sklearn RandomForestClassifier
        └── postprocessing() → converts probabilities to label
        │
        ▼
MLRequest saved to DB  → response returned with request_id
```

---

## 6. What's Done vs. What's Missing vs. Tutorial

| Tutorial Chapter | Status |
|---|---|
| Ch.1 Start Django Project | ✅ Done |
| Ch.2 Train ML Models | ✅ Done — models exist in `research/` |
| Ch.3 Django Models + REST API | 🟡 Partial — serializers/views incomplete |
| Ch.4 Serve ML Models (Registry) | 🔴 Broken — `registry.py` has stray class, `apps.py` broken `ready()` |
| Ch.5 Compute Predictions | 🟡 Works if registry loads correctly |
| Ch.6 A/B Testing | ❌ Not implemented — needs `ABTest` model, serializer, views, URLs |
| Ch.7 Docker | ❌ Not set up — `docker/` is empty |

---

## 7. Priority Fix List

### Immediate (to make the server run correctly):

1. **Delete stray `RandomForestClassifier` class from `registry.py`** (lines 46–65)
2. **Fix `apps/ml/apps.py`** — either remove `ready()` completely (registry loaded via `wsgi.py`) or fix it to store registry globally
3. **Run the server** and verify `http://127.0.0.1:8000/api/v1/` responds

### Short-term (to complete the tutorial):

4. **Complete `serializers.py`** — add `MLAlgorithmStatusSerializer`
5. **Complete `views.py`** — add `MLAlgorithmStatusViewSet`, `ABTestViewSet`, `StopABTestView`
6. **Complete `urls.py`** — register missing routes
7. **Register models in `admin.py`**
8. **Add `extra_trees.py`** income classifier (Chapter 6)
9. **Register Extra Trees in `wsgi.py`** with `status="testing"`

### Cleanup:

10. **Delete** `backend/server/endpoints/` (orphan folder)
11. **Delete** `backend/server/research/` (empty ghost folder)
12. **Delete/clarify** `ml_models/` (stub models)
13. **Fix `settings.py`** — `ALLOWED_HOSTS` + `STATIC_ROOT`

---

## 8. Django 6.0 vs 2.2 Key Differences Affecting This Project

| Area | Django 2.2 | Django 6.0 | Project Impact |
|---|---|---|---|
| URLs | `from django.conf.urls import url` | `from django.urls import path, re_path` | ✅ Already updated in `urls.py` |
| URL patterns | `url(r'^...')` | `path(...)` or `re_path(r'^...')` | ✅ Using `path()` |
| `DEFAULT_AUTO_FIELD` | Not needed | Required in `AppConfig` | ✅ Set in `apps.py` |
| `context_processors` | `request` optional | `request` required | ✅ Present in settings |
| `TEMPLATES` | | `"context_processors.request"` required | ✅ Present |

The URLs have been correctly updated for Django 6.0 (`url()` → `path()`). The main breakages are the **business logic files** (`registry.py` and `apps.py`) not the Django API itself.
