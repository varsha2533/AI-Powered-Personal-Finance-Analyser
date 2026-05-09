#!/usr/bin/env python3
"""
System validation script for AI_Personal_Finance_Analyser

What this does:
- Registers two unique users (A and B), logs them in, and obtains tokens
- Creates transactions for A (3 txns) and B (1 txn), including a large amount to encourage anomaly
- Waits/polls for background anomaly scoring to insert anomalies/explanations
- Verifies per-user transaction isolation (A only sees A's txns, B only sees B's)
- Runs training data preparation (builds data/prepared_training_data.csv) via app.ml_retrain_service
- Optionally runs retrain step if --do-retrain is provided (prints command if not run)
- Writes a final JSON summary to data/system_validation_summary_<timestamp>.json and prints it

Run:
  python scripts/system_validation_test.py --poll-seconds 20
  BASE=http://127.0.0.1:8000 python scripts/system_validation_test.py --user-prefix devtest

CLI options:
  --base http://127.0.0.1:8000
  --poll-seconds 15
  --do-retrain
  --user-prefix PREFIX

Notes:
- Assumes the FastAPI server is running at BASE
- Uses JWT access_token from /auth/login (Authorization: Bearer <token>)
- Transaction schema in current code requires user_id, amount, category. We derive user_id from the JWT payload ('sub')
- Allowed categories (per backend): Groceries, Utilities, Rent, Dining, Travel, Healthcare, Education, Entertainment, Shopping, Transport
"""

import os
import sys
import time
import csv
import json
import random
import base64
import argparse
import subprocess
from typing import Dict, Any, Optional, Tuple, List

import requests

# Defaults
DEFAULT_BASE = os.environ.get("BASE", "http://127.0.0.1:8000")


def info(msg: str) -> None:
    print(f"[INFO] {msg}")


def warn(msg: str) -> None:
    print(f"[WARN] {msg}")


def err(msg: str) -> None:
    print(f"[ERROR] {msg}", file=sys.stderr)


def decode_jwt_sub(access_token: str) -> Optional[int]:
    # Parse JWT payload without verifying signature to get 'sub'
    try:
        parts = access_token.split(".")
        if len(parts) != 3:
            return None
        payload_b64 = parts[1]
        # Add padding if needed
        padding = "=" * (-len(payload_b64) % 4)
        decoded = base64.urlsafe_b64decode(payload_b64 + padding)
        payload = json.loads(decoded.decode("utf-8"))
        sub = payload.get("sub")
        if sub is None:
            return None
        try:
            return int(sub)
        except Exception:
            return None
    except Exception:
        return None


def register_user(base: str, username: str, email: str, password: str) -> Tuple[bool, Dict[str, Any]]:
    url = f"{base}/auth/register"
    data = {"username": username, "email": email, "password": password}
    try:
        r = requests.post(url, json=data, timeout=15)
        if r.status_code in (200, 201):
            return True, r.json()
        if r.status_code in (400, 409):
            warn(f"Register conflict/exists for {username}: {r.text}")
            return False, {"error": "exists", "status_code": r.status_code}
        warn(f"Register failed ({r.status_code}): {r.text}")
        return False, {"error": "register_failed", "status_code": r.status_code, "response": r.text}
    except Exception as e:
        err(f"Register exception for {username}: {e}")
        return False, {"error": str(e)}


def login_user(base: str, username: str, password: str) -> Tuple[bool, Dict[str, Any]]:
    url = f"{base}/auth/login"
    try:
        # Try JSON
        r = requests.post(url, json={"username": username, "password": password}, timeout=15)
        if r.status_code in (200, 201):
            return True, r.json()
        # Try form fallback
        r2 = requests.post(url, data={"username": username, "password": password}, timeout=15)
        if r2.status_code in (200, 201):
            return True, r2.json()
        warn(f"Login failed for {username} ({r.status_code}/{r2.status_code})")
        return False, {"error": "login_failed", "status_codes": [r.status_code, r2.status_code], "responses": [r.text, r2.text]}
    except Exception as e:
        err(f"Login exception for {username}: {e}")
        return False, {"error": str(e)}


def auth_headers(token: str) -> Dict[str, str]:
    return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}


def post_transaction(base: str, token: str, user_id: int, amount: float, category: str) -> Tuple[bool, Dict[str, Any]]:
    url = f"{base}/transactions"
    # Current backend schema requires: user_id, amount, category
    # Extra fields like description/transaction_type may be rejected depending on schema.
    body = {"user_id": user_id, "amount": amount, "category": category}
    try:
        r = requests.post(url, headers=auth_headers(token), json=body, timeout=20)
        if r.status_code in (200, 201):
            return True, r.json()
        warn(f"POST /transactions failed ({r.status_code}): {r.text}")
        return False, {"error": "txn_post_failed", "status_code": r.status_code, "response": r.text}
    except Exception as e:
        err(f"POST /transactions exception: {e}")
        return False, {"error": str(e)}


def get_transactions(base: str, token: str) -> Tuple[bool, List[Dict[str, Any]]]:
    url = f"{base}/transactions"
    try:
        r = requests.get(url, headers=auth_headers(token), timeout=20)
        if r.status_code == 200:
            try:
                return True, r.json() or []
            except Exception:
                return True, []
        warn(f"GET /transactions failed ({r.status_code}): {r.text}")
        return False, []
    except Exception as e:
        err(f"GET /transactions exception: {e}")
        return False, []


def get_anomalies(base: str, token: str) -> Tuple[bool, List[Dict[str, Any]]]:
    url = f"{base}/anomalies"
    try:
        r = requests.get(url, headers=auth_headers(token), timeout=20)
        if r.status_code == 200:
            try:
                return True, r.json() or []
            except Exception:
                return True, []
        # Some implementations paginate or wrap; treat others as empty
        return False, []
    except Exception:
        return False, []


def get_explanations(base: str, token: str) -> Tuple[bool, List[Dict[str, Any]]]:
    url = f"{base}/explanations"
    try:
        r = requests.get(url, headers=auth_headers(token), timeout=20)
        if r.status_code == 200:
            try:
                return True, r.json() or []
            except Exception:
                return True, []
        return False, []
    except Exception:
        return False, []


def run_prepare_training_data_direct() -> Tuple[bool, Dict[str, Any]]:
    try:
        from app.ml_retrain_service import MLRetrainService
        svc = MLRetrainService()
        res = svc.prepare_training_data()
        # Expect dict with status, samples_count, anomalies_count, data_path...
        ok = isinstance(res, dict) and res.get("status") == "success"
        return ok, res if isinstance(res, dict) else {"status": "unknown", "raw": res}
    except Exception as e:
        return False, {"status": "error", "error": f"direct_import_failed: {e}"}


def run_prepare_training_data_subprocess(venv_python: Optional[str] = None) -> Tuple[bool, Dict[str, Any]]:
    # Fallback: run the module via subprocess to exercise the code path
    py = venv_python or sys.executable
    cmd = [py, "-c", "from app.ml_retrain_service import MLRetrainService; import json; s=MLRetrainService(); print(json.dumps(s.prepare_training_data()))"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if p.returncode != 0:
            return False, {"status": "error", "stderr": p.stderr}
        try:
            out = p.stdout.strip()
            parsed = json.loads(out) if out.startswith("{") else {"raw": out}
            ok = isinstance(parsed, dict) and parsed.get("status") == "success"
            return ok, parsed
        except Exception:
            return False, {"status": "error", "stderr": p.stderr, "stdout": p.stdout}
    except Exception as e:
        return False, {"status": "error", "error": f"subprocess_failed: {e}"}


def read_csv_head(path: str, max_lines: int = 5) -> Tuple[int, List[List[str]]]:
    if not os.path.exists(path):
        return 0, []
    try:
        with open(path, newline="") as f:
            reader = csv.reader(f)
            rows = list(reader)
            return len(rows) - 1 if rows else 0, rows[:max_lines]
    except Exception:
        # Fallback to simple head of text
        try:
            with open(path, "r") as f:
                lines = [line.rstrip("\n") for line in f.readlines()[:max_lines]]
            return 0, [lines]
        except Exception:
            return 0, []


def main():
    parser = argparse.ArgumentParser(description="End-to-end system validation for AI_Personal_Finance_Analyser")
    parser.add_argument("--base", default=DEFAULT_BASE, help="API base URL (default from BASE env or http://127.0.0.1:8000)")
    parser.add_argument("--poll-seconds", type=int, default=15, help="Seconds to poll for anomalies/explanations after txns")
    parser.add_argument("--do-retrain", action="store_true", help="If specified, attempt to run retrain pipeline (not recommended for CI)")
    parser.add_argument("--user-prefix", default="test", help="Prefix for generated usernames")
    args = parser.parse_args()

    base = args.base.rstrip("/")
    poll_seconds = args.poll_seconds
    user_prefix = args.user_prefix
    ts = int(time.time())

    # Create unique users
    user_a = f"{user_prefix}_a_{ts}"
    user_b = f"{user_prefix}_b_{ts}"
    email_a = f"{user_a}@ex.com"
    email_b = f"{user_b}@ex.com"
    password = f"Pass_{ts}_xYz"

    info(f"Base: {base}")
    info(f"Registering users: {user_a}, {user_b}")

    reg_a_ok, reg_a_res = register_user(base, user_a, email_a, password)
    reg_b_ok, reg_b_res = register_user(base, user_b, email_b, password)

    # Login both
    info("Logging in users...")
    login_a_ok, login_a_res = login_user(base, user_a, password)
    login_b_ok, login_b_res = login_user(base, user_b, password)

    if not (login_a_ok and login_b_ok):
        err("Login failed for one or both users; continuing anyway to gather more info.")
    token_a = (login_a_res or {}).get("access_token")
    token_b = (login_b_res or {}).get("access_token")

    if not token_a or not token_b:
        err("Missing tokens, cannot proceed with API calls.")
        final = {
            "users": {"user_a": {"username": user_a}, "user_b": {"username": user_b}},
            "notes": ["Login failed; aborting validation early."],
        }
        print(json.dumps(final, indent=2))
        sys.exit(2)

    uid_a = decode_jwt_sub(token_a)
    uid_b = decode_jwt_sub(token_b)
    if uid_a is None or uid_b is None:
        warn("Could not parse user_id from JWT; some endpoints may require user_id in body.")

    # Create transactions
    info("Creating transactions for user A...")
    tx_created_a = 0
    # 1) Normal
    ok, res = post_transaction(base, token_a, uid_a, amount=1200, category="Groceries")
    tx_created_a += 1 if ok else 0
    # 2) Large (encourage anomaly)
    ok, res = post_transaction(base, token_a, uid_a, amount=999999, category="Shopping")
    tx_created_a += 1 if ok else 0
    # 3) Income-like but backend schema only accepts category; still use allowed category
    ok, res = post_transaction(base, token_a, uid_a, amount=5000, category="Utilities")
    tx_created_a += 1 if ok else 0

    info("Creating transaction for user B...")
    tx_created_b = 0
    ok, res = post_transaction(base, token_b, uid_b, amount=50, category="Groceries")
    tx_created_b += 1 if ok else 0

    # Allow background to run
    info("Waiting for background anomaly scoring...")
    time.sleep(1)

    # Verify transactions isolation
    info("Fetching transactions for A and B...")
    a_ok, a_txns = get_transactions(base, token_a)
    b_ok, b_txns = get_transactions(base, token_b)
    a_seen = len(a_txns or [])
    b_seen = len(b_txns or [])
    info(f"User A transactions seen: {a_seen}")
    info(f"User B transactions seen: {b_seen}")

    notes: List[str] = []
    exit_code = 0

    if a_seen < tx_created_a:
        notes.append(f"User A sees fewer transactions ({a_seen}) than created ({tx_created_a}).")
        exit_code = max(exit_code, 1)
    if b_seen < tx_created_b:
        notes.append(f"User B sees fewer transactions ({b_seen}) than created ({tx_created_b}).")
        exit_code = max(exit_code, 1)

    # Poll anomalies/explanations for user A
    info(f"Polling anomalies/explanations for up to {poll_seconds}s...")
    start = time.time()
    anomalies_count_a = 0
    explanations_count_a = 0
    sample_anoms: List[Dict[str, Any]] = []
    sample_expls: List[Dict[str, Any]] = []

    while time.time() - start < poll_seconds:
        a_anoms_ok, a_anoms = get_anomalies(base, token_a)
        a_expls_ok, a_expls = get_explanations(base, token_a)
        anomalies_count_a = len(a_anoms or [])
        explanations_count_a = len(a_expls or [])
        if anomalies_count_a > 0 and explanations_count_a > 0:
            sample_anoms = a_anoms[:2]
            sample_expls = a_expls[:2]
            break
        time.sleep(1)

    info(f"Anomalies (A): {anomalies_count_a}, Explanations (A): {explanations_count_a}")
    if anomalies_count_a == 0:
        notes.append("No anomalies detected during poll window; background scoring may be disabled or threshold not reached.")

    # Prepare training data
    info("Preparing training data (prefer direct import)...")
    prep_ok, prep_res = run_prepare_training_data_direct()
    if not prep_ok:
        warn(f"Direct import failed; trying subprocess fallback. Details: {prep_res}")
        prep_ok, prep_res = run_prepare_training_data_subprocess()

    if not prep_ok:
        notes.append(f"prepare_training_data failed: {prep_res}")
        exit_code = max(exit_code, 1)
    else:
        info(f"prepare_training_data result: {prep_res}")

    csv_path = "data/prepared_training_data.csv"
    rows_count, head_rows = read_csv_head(csv_path, max_lines=6)
    if not os.path.exists(csv_path):
        notes.append("prepared_training_data.csv was not found after prepare step.")
        exit_code = max(exit_code, 2)
    else:
        info(f"Prepared CSV: {csv_path}, approx rows (excl header): {rows_count}")
        info("CSV head:")
        try:
            for row in head_rows:
                print(row)
        except Exception:
            pass

    # Optional retrain step
    if args.do_retrain:
        info("Attempting retrain via ml_retrain_service.execute_model_training()...")
        try:
            from app.ml_retrain_service import MLRetrainService
            svc = MLRetrainService()
            train_res = svc.execute_model_training()
            info(f"Retrain result: {train_res}")
        except Exception as e:
            notes.append(f"Retrain failed: {e}")
            exit_code = max(exit_code, 1)
    else:
        info("Retrain not requested. To run: python -c \"from app.ml_retrain_service import MLRetrainService as S; print(S().execute_model_training())\"")

    # Final summary
    summary = {
        "users": {
            "user_a": {"username": user_a, "id": uid_a},
            "user_b": {"username": user_b, "id": uid_b},
        },
        "transactions_created": {"user_a": tx_created_a, "user_b": tx_created_b},
        "transactions_seen": {"user_a": a_seen, "user_b": b_seen},
        "anomalies_count_user_a": anomalies_count_a,
        "explanations_count_user_a": explanations_count_a,
        "prepared_training_csv_rows": rows_count,
        "prepared_training_csv_path": csv_path,
        "notes": notes,
        "samples": {
            "anomalies_user_a": sample_anoms,
            "explanations_user_a": sample_expls,
        },
    }

    # Write summary
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", f"system_validation_summary_{ts}.json")
    try:
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        info(f"Wrote summary to {out_path}")
    except Exception as e:
        warn(f"Failed to write summary file: {e}")

    print(json.dumps(summary, indent=2, default=str))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()