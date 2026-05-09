import pickle
import xgboost as xgb
import os
from pathlib import Path

def fix_xgb_model():
    model_path = Path("ml_final2/xgb_v7_basic.pkl")
    backup_path = Path("ml_final2/xgb_v7_basic_original.pkl")
    fixed_path = Path("ml_final2/xgb_v7_basic_fixed.pkl")
    
    # Make sure we have a backup
    if not backup_path.exists():
        print("Creating backup of the original model...")
        with open(model_path, 'rb') as f_in, open(backup_path, 'wb') as f_out:
            f_out.write(f_in.read())
    
    print("Attempting to load the model...")
    
    try:
        # Try loading with different encodings if needed
        with open(backup_path, 'rb') as f:
            model = pickle.load(f)
        print("Model loaded successfully!")
        
    except (pickle.UnpicklingError, AttributeError, ImportError, EOFError) as e:
        print(f"Error loading model: {e}")
        print("Attempting to fix the model...")
        
        # Try loading with xgboost's built-in loader
        try:
            model = xgb.Booster()
            model.load_model(backup_path)
            print("Successfully loaded model using xgboost's loader")
        except Exception as e:
            print(f"Failed to load model: {e}")
            return False
    
    # Save the model in a clean format
    try:
        model.save_model(fixed_path)
        print(f"Successfully saved fixed model to: {fixed_path}")
        return True
    except Exception as e:
        print(f"Failed to save fixed model: {e}")
        return False

if __name__ == "__main__":
    fix_xgb_model()
