# data/

This folder holds the dataset copy used when the project runs somewhere that cannot
see your own disk, such as a deployed Streamlit app.

Place the file here as `data/cleaned_animal_disease_prediction.csv`.

## How the path is chosen

`config.py` resolves the dataset path in this order and uses the first one that exists:

1. the `VET_DATASET_PATH` environment variable;
2. the local path `_LOCAL_DATASET_PATH` (your `D:\...` file);
3. `data/cleaned_animal_disease_prediction.csv`.

So on your own machine the `D:\...` file is used and this folder stays empty. On a host
the first two do not exist and this copy is used instead. Nothing else needs changing.

`.gitignore` keeps scratch CSVs out of git but allows exactly
`data/cleaned_animal_disease_prediction.csv` through, so a deployment copy can be
committed. Commit it only if you are happy for it to be in the repository.

## What the CSV must contain

22 columns, in this order:

```
Animal_Type, Breed, Age, Gender, Weight,
Symptom_1, Symptom_2, Symptom_3, Symptom_4, Duration,
Appetite_Loss, Vomiting, Diarrhea, Coughing, Labored_Breathing,
Lameness, Skin_Lesions, Nasal_Discharge, Eye_Discharge,
Body_Temperature, Heart_Rate, Disease_Prediction
```

`Disease_Prediction` is the target. Every other column is an input feature.

The loader tolerates a UTF-8 byte-order mark and tries `utf-8-sig`, `utf-8`, `cp1252`
and `latin-1` in that order. If a required column is missing it stops with a message
listing exactly which columns are missing and which unexpected ones were found.
