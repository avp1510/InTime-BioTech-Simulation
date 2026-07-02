# InTime BioTech Simulation

This repository contains a biotech-style model evaluation package for predicting ICU mortality risk from patient data. The project is structured like a take-home or simulation challenge: candidates generate prediction probabilities, then score them against a hidden ground-truth file using AUROC.

## What This Project Does

- Loads blinded patient records and candidate predictions
- Validates the expected submission schema
- Merges predictions with secure labels by `PatientID`
- Computes AUROC for model quality evaluation
- Mimics a realistic clinical ML challenge workflow

## Repository Contents

- `train_data.csv`: training data for building a mortality prediction model
- `test_features.csv`: blinded feature set for inference
- `sample_submission.csv`: expected submission format
- `candidate_predictions.csv`: candidate output used for evaluation
- `evaluator_true_targets.csv`: hidden labels for scoring
- `evaluate_submission.py`: evaluation script that calculates AUROC

## How To Run

```bash
python evaluate_submission.py
```

The evaluator expects `candidate_predictions.csv` to contain:

- `PatientID`
- `predicted_mortality_probability`

## Skills Demonstrated

- Clinical machine learning workflow design
- Offline model evaluation and benchmarking
- Data validation and submission checking
- Python scripting with pandas and scikit-learn
- AUROC-based binary classification analysis

## Notes

This repository currently focuses on the evaluation side of the challenge rather than end-to-end model training code.
