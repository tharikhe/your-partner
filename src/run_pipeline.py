import sys
import os
import argparse
import io
from pathlib import Path

# Force UTF-8 for stdout/stderr to generally avoid UnicodeEncodeError on Windows consoles
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add src to path
sys.path.append(os.path.dirname(__file__))

from data_processing.parser import InstagramParser
from data_processing.cleaner import DataCleaner
from analysis.style_analyzer import StyleAnalyzer
from data_processing.formatter import DatasetFormatter

def main():
    parser = argparse.ArgumentParser(description="Instagram Chat Processing Pipeline")
    parser.add_argument("--input", type=str, required=True, help="Path to input JSON file")
    parser.add_argument("--user", type=str, help="Target user name to replicate. If not provided, will try to infer or ask.")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Error: File not found at {input_path}")
        return

    # 1. Parse
    print(f"--- [1] Parsing {input_path.name} ---")
    insta_parser = InstagramParser(str(input_path))
    df = insta_parser.parse()
    
    if df.empty:
        print("❌ No messages parsed.")
        return

    # 2. Identify Target User
    participants = insta_parser.participants
    target_user = args.user
    
    if not target_user:
        print("\nParticipants found:", participants)
        # Simple heuristic: The user is likely NOT the one who exported the data if it's 'Inbox' data, 
        # BUT usually Instagram export contains "You" or the username.
        # Let's simple ask or defaults to the first one that is NOT 'Instagram User'
        # For automation, we'll pick the one with MOST messages if we are replicating them?
        # Actually, if we want to replicate a specific person, we need to know who.
        # If we want to replicate "Me" (the data owner), we need to find my username.
        
        counts = df['sender'].value_counts()
        print("\nMessage Counts:")
        print(counts)
        
        print("\n⚠️ Target user not specified.")
        print("Please re-run with --user \"Username\"")
        print("For now, valid users are: " + ", ".join(participants))
        return

    if target_user not in participants and target_user not in df['sender'].unique():
        print(f"❌ Warning: '{target_user}' found in participants? {target_user in participants}")
        print("Standardizing user name checks might be needed.")
        # Continue anyway?
    
    # 3. Clean
    print(f"\n--- [2] Cleaning Data for {target_user} ---")
    cleaner = DataCleaner(df)
    clean_df = cleaner.clean()

    # 4. Analyze Style
    print(f"\n--- [3] Analyzing Style ---")
    analyzer = StyleAnalyzer(clean_df, target_user)
    stats = analyzer.analyze()
    for k, v in stats.items():
        print(f"{k}: {v}")

    # 5. Format
    print(f"\n--- [4] Formatting Dataset ---")
    output_dir = Path("data/processed")
    output_dir.mkdir(exist_ok=True)
    
    train_file = output_dir / "train.jsonl"
    val_file = output_dir / "validation.jsonl"
    
    formatter = DatasetFormatter(clean_df, target_user)
    # We'll create one big file for now, splitting can be added to formatter
    count = formatter.create_chatml_dataset(str(train_file))
    
    print(f"\n✅ Pipeline Complete!")
    print(f"Training data saved to: {train_file}")
    print(f"Total pairs: {count}")

if __name__ == "__main__":
    main()
