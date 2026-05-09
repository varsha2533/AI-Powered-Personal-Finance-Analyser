from xgb_v7_explainer_runtime import explain_from_features
from nlp_explanations_gemini_v7 import generate_nlp_explanation

example_features = {
    "id": 123456,
    "user_id": 1001,
    "amount": 95000,
    "hour": 23,
    "day_of_week": 5,
    "day_of_month": 17,
    "month": 11,
    "is_weekend": 1,
    "is_night": 1,
    "user_mean_amount": 2200,
    "user_std_amount": 3100,
    "user_tx_count": 350,
    "user_amount_z": 4.2,
    "cat_mean_amount": 1800,
    "cat_std_amount": 2500,
    "cat_amount_z": 6.1,
    "time_since_last_tx": 80000,
    "user_median_gap": 50000,
    "gap_to_user_median": 30000,
    "rolling_5_mean_amount": 2500,
    "rolling_5_tx_count": 5,
    "rolling_20_mean_amount": 2800,
    "rolling_20_tx_count": 20,
    "amount_to_user_mean": 40.0,
    "amount_to_cat_mean": 52.0,
    "abs_user_amount_z": 4.2,
    "abs_cat_amount_z": 6.1,
    "night_x_amount": 95000,
    "weekend_x_amount": 95000,
    "high_gap_x_amount": 80000,
    "log_amount": 11.46,
}

transaction_context = {
    "transaction_id": 123456,
    "user_id": 1001,
    "amount": 95000,
    "currency": "INR",
    "category": "Shopping",
    "timestamp": "2025-01-14T23:10:00+05:30",
    "data_scope": "full",
    "description": "Swiggy Instamart purchase",
}

exp = explain_from_features(example_features)

print("\n======= SHAP EXPLANATION (raw) =======")
print(exp)

text = generate_nlp_explanation(
    transaction_context=transaction_context,
    shap_explanation=exp,
    detail_level="medium",
)

print("\n======= NLP EXPLANATION =======")
print(text)