import xgboost as xgb
import pickle
import joblib
import json
import os

def try_load_model(filepath):
    print(f"\nTrying to load: {filepath}")
    
    # Try 1: Direct XGBoost load
    try:
        model = xgb.Booster()
        model.load_model(filepath)
        print("✓ Loaded using xgboost.Booster")
        return model
    except Exception as e:
        print(f"✗ xgboost.Booster failed: {str(e)}")
    
    # Try 2: Python pickle
    try:
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
            print("✓ Loaded using pickle")
            return model
    except Exception as e:
        print(f"✗ pickle failed: {str(e)}")
    
    # Try 3: joblib
    try:
        model = joblib.load(filepath)
        print("✓ Loaded using joblib")
        return model
    except Exception as e:
        print(f"✗ joblib failed: {str(e)}")
    
    return None

def recover_model():
    input_file = "ml_final2/xgb_v7_basic_original.pkl"
    output_file = "ml_final2/xgb_v7_basic.pkl"
    
    # Try to load the model
    model = try_load_model(input_file)
    
    if model is None:
        print("\n❌ Failed to load the model. The file might be corrupted.")
        print("Please try to obtain a fresh copy of the model file.")
        return False
    
    # Try to save in a clean format
    try:
        model.save_model(output_file)
        print(f"\n✅ Successfully saved fixed model to: {output_file}")
        print(f"File size: {os.path.getsize(output_file) / 1024:.2f} KB")
        return True
    except Exception as e:
        print(f"\n❌ Failed to save model: {str(e)}")
        return False

if __name__ == "__main__":
    recover_model()
