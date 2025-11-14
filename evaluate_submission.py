import pandas as pd
from sklearn.metrics import roc_auc_score
import os

# --- Configuration ---
OUTPUT_DIR = '.'
TRUE_TARGETS_FILE = os.path.join(OUTPUT_DIR, 'evaluator_true_targets.csv')
CANDIDATE_SUBMISSION_FILE = os.path.join(OUTPUT_DIR, 'candidate_predictions.csv')

def evaluate_model_performance(true_targets_path, submission_path):
    """
    Loads the ground truth and candidate predictions, merges them, and calculates the AUROC score.
    """
    print("--- Starting Model Evaluation ---")
    
    # 1. Load the Secure True Targets (Ground Truth)
    try:
        true_df = pd.read_csv(true_targets_path)
        print(f"Loaded True Targets: {true_df.shape[0]} records.")
    except FileNotFoundError:
        print(f"Error: True targets file not found at {true_targets_path}")
        print("Ensure 'evaluator_true_targets.csv' is in the 'submission_files' folder.")
        return None

    # 2. Load the Candidate's Submission
    try:
        submission_df = pd.read_csv(submission_path)
        print(f"Loaded Candidate Submission: {submission_df.shape[0]} records.")
    except FileNotFoundError:
        print(f"Error: Candidate submission file not found at {submission_path}")
        print("Ask the candidate to name their file 'candidate_predictions.csv' and place it in the 'submission_files' folder.")
        return None

    # 3. Validate and Merge Data
    
    # Check for required columns in the submission file
    required_cols = ['PatientID', 'predicted_mortality_probability']
    if not all(col in submission_df.columns for col in required_cols):
        print(f"Error: Submission file must contain columns: {required_cols}")
        return None

    # Rename column in submission for clarity before merging
    submission_df.rename(columns={'predicted_mortality_probability': 'y_pred'}, inplace=True)
    
    # Inner merge ensures we only compare patient IDs present in both files
    merged_df = pd.merge(
        true_df, 
        submission_df, 
        on='PatientID', 
        how='inner'
    )
    
    if merged_df.shape[0] != true_df.shape[0]:
        print(f"Warning: {true_df.shape[0] - merged_df.shape[0]} records lost during merge.")
        print("Check if the candidate used the correct, blinded PatientIDs.")
    
    print(f"Records matched for evaluation: {merged_df.shape[0]}")

    # 4. Final Data Preparation and AUROC Calculation
    
    # Extract the true labels and predicted probabilities
    y_true = merged_df['true_mortality']
    y_pred_proba = merged_df['y_pred']
    
    # The AUROC metric is standard for this type of challenge
    try:
        auroc = roc_auc_score(y_true, y_pred_proba)
        
        # Display the final score
        print("\n-------------------------------------------")
        print(f"    ✨ Final AUROC Score: {auroc:.4f} ✨")
        print("-------------------------------------------")
        
        return auroc
        
    except ValueError as e:
        print(f"\nError calculating AUROC: {e}")
        print("Possible causes: Predictions are not probabilities (not between 0 and 1), or all true labels are the same (0 or 1).")
        return None

if __name__ == '__main__':
    # Make sure you run this script AFTER the candidate submits their file
    # and you have named it 'candidate_predictions.csv' in the 'submission_files' folder.
    
    evaluate_model_performance(TRUE_TARGETS_FILE, CANDIDATE_SUBMISSION_FILE)