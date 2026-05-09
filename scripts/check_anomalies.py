import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Database connection
db_url = os.getenv("DATABASE_URL")
engine = create_engine(db_url)

# Check the structure of the training_transactions table
print("\n=== Checking ml.training_transactions table structure ===")
with engine.connect() as conn:
    # Get table structure
    result = conn.execute(text("""
        SELECT column_name, data_type 
        FROM information_schema.columns 
        WHERE table_schema = 'ml' AND table_name = 'training_transactions'
    """))
    print("\nTable columns:")
    for row in result:
        print(f"- {row[0]} ({row[1]})")
    
    # Check for anomaly-related columns
    result = conn.execute(text("""
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_schema = 'ml' 
          AND table_name = 'training_transactions'
          AND column_name IN ('is_anomaly', 'is_anomalous', 'anomaly', 'label')
    """))
    anomaly_cols = [row[0] for row in result]
    print(f"\nAnomaly-related columns found: {anomaly_cols or 'None'}")
    
    # If we found an anomaly column, show some sample data
    if anomaly_cols:
        anomaly_col = anomaly_cols[0]
        print(f"\nSample of anomaly values from column '{anomaly_col}':")
        result = conn.execute(text(f"""
            SELECT {anomaly_col}, COUNT(*) as count 
            FROM ml.training_transactions 
            GROUP BY {anomaly_col}
        """))
        for row in result:
            print(f"{anomaly_col} = {row[0]}: {row[1]} records")
    
    # Show some sample data
    print("\nSample data from ml.training_transactions:")
    result = conn.execute(text("""
        SELECT * FROM ml.training_transactions 
        LIMIT 5
    """))
    for row in result:
        print(dict(row))
    
    # Check if there's a view for anomalies
    print("\n=== Checking for anomaly views/tables ===")
    result = conn.execute(text("""
        SELECT table_name 
        FROM information_schema.views 
        WHERE table_schema = 'ml' 
        AND table_name LIKE '%anomal%'
    """))
    anomaly_views = [row[0] for row in result]
    print(f"Anomaly views found: {anomaly_views or 'None'}")
    
    # Check for anomaly tables
    result = conn.execute(text("""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'ml' 
        AND table_name LIKE '%anomal%'
    """))
    anomaly_tables = [row[0] for row in result]
    print(f"Anomaly tables found: {anomaly_tables or 'None'}")

print("\n=== Checking transactions table for anomaly flag ===")
with engine.connect() as conn:
    # Check if transactions table has an anomaly flag
    result = conn.execute(text("""
        SELECT column_name 
        FROM information_schema.columns 
        WHERE table_name = 'transactions' 
        AND column_name IN ('is_anomaly', 'anomaly', 'is_fraud')
    """))
    transaction_anomaly_cols = [row[0] for row in result]
    print(f"Anomaly-related columns in transactions table: {transaction_anomaly_cols or 'None'}")

print("\n=== Checking for anomaly tables in public schema ===")
with engine.connect() as conn:
    # Check for anomaly tables in public schema
    result = conn.execute(text("""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = 'public' 
        AND table_name LIKE '%anomal%'
    """))
    public_anomaly_tables = [row[0] for row in result]
    print(f"Anomaly tables in public schema: {public_anomaly_tables or 'None'}")
    
    if public_anomaly_tables:
        for table in public_anomaly_tables:
            print(f"\nStructure of {table}:")
            result = conn.execute(text(f"""
                SELECT column_name, data_type 
                FROM information_schema.columns 
                WHERE table_schema = 'public' 
                AND table_name = '{table}'
            """))
            for row in result:
                print(f"- {row[0]} ({row[1]})")
            
            # Show count of records
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            print(f"Total records: {count}")
            
            # Show sample data
            print("Sample data:")
            sample = pd.read_sql(f"SELECT * FROM {table} LIMIT 5", conn)
            print(sample)
