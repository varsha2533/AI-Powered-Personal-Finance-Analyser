import os
import sys
from sqlalchemy import create_engine, inspect, text
from dotenv import load_dotenv

def main():
    # Load environment variables
    load_dotenv()
    
    # Get database URL from environment
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        print("Error: DATABASE_URL environment variable not set")
        print("Please set DATABASE_URL=postgresql://user:password@host:port/dbname")
        sys.exit(1)
    
    try:
        # Create engine
        engine = create_engine(db_url)
        
        # Get table names
        inspector = inspect(engine)
        tables = inspector.get_table_names()
        print("\nTables in database:")
        for table in tables:
            print(f"- {table}")
        
        # Get columns for transactions table
        if 'transactions' in tables:
            print("\nColumns in 'transactions' table:")
            columns = inspector.get_columns('transactions')
            for column in columns:
                print(f"- {column['name']} ({column['type']})")
        
        # Check for ml.training_transactions
        with engine.connect() as conn:
            try:
                result = conn.execute(text("SELECT * FROM information_schema.tables WHERE table_schema = 'ml' AND table_name = 'training_transactions'"))
                if result.fetchone():
                    print("\nColumns in 'ml.training_transactions' table:")
                    result = conn.execute(text("SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = 'ml' AND table_name = 'training_transactions'"))
                    for row in result:
                        print(f"- {row[0]} ({row[1]})")
                else:
                    print("\n'ml.training_transactions' table not found")
            except Exception as e:
                print(f"\nError checking ml.training_transactions: {e}")
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
