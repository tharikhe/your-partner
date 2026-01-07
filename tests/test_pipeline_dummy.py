import sys
import os
# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data_processing.parser import InstagramParser
from src.data_processing.cleaner import DataCleaner
from src.analysis.style_analyzer import StyleAnalyzer
from src.data_processing.formatter import DatasetFormatter
from pathlib import Path

def run_test_pipeline():
    print("=== STARTING PIPELINE TEST WITH DUMMY DATA ===")
    
    # 1. Parse
    data_path = "data/raw/dummy_instagram_export.json"
    print(f"\n[1] Parsing {data_path}...")
    parser = InstagramParser(data_path)
    df = parser.parse()
    
    if df.empty:
        print("❌ Parsing failed or empty data.")
        return
    print("✅ Parsing successful.")

    # 2. Clean
    print("\n[2] Cleaning data...")
    cleaner = DataCleaner(df)
    clean_df = cleaner.clean()
    print("✅ Cleaning successful.")

    # 3. Analyze Style
    target_user = "BestFriend" # From dummy data
    print(f"\n[3] Analyzing style for user: {target_user}...")
    analyzer = StyleAnalyzer(clean_df, target_user)
    stats = analyzer.analyze()
    print("Style Stats:", stats)
    print("✅ Style analysis successful.")

    # 4. Format for Training
    print("\n[4] Formatting for training...")
    output_path = "data/processed/dummy_train.jsonl"
    formatter = DatasetFormatter(clean_df, target_user)
    count = formatter.create_chatml_dataset(output_path)
    
    if count > 0:
        print(f"✅ Created {count} training pairs at {output_path}")
    else:
        print("⚠️ No training pairs created (maybe logic issue or insufficient data).")

    print("\n=== PIPELINE TEST COMPLETE ===")

if __name__ == "__main__":
    run_test_pipeline()
