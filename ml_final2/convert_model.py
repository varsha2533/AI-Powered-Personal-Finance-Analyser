import xgboost as xgb
import pickle
import os

def convert_model():
    # Paths
    backup_path = "ml_final2/xgb_v7_basic_original.pkl"
    output_path = "ml_final2/xgb_v7_basic.pkl"
    
    print("Loading the original model...")
    try:
        # Try loading with xgboost's native loader
        model = xgb.Booster()
        model.load_model(backup_path)
        print("Successfully loaded model using xgboost's loader")
        
        # Save in a clean format
        model.save_model(output_path)
        print(f"Successfully saved fixed model to: {output_path}")
        
        # Verify the new file
        if os.path.exists(output_path):
            print(f"Verification: New model size: {os.path.getsize(output_path) / 1024:.2f} KB")
            return True
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

if __name__ == "__main__":
    convert_model()
