import json
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple

class InstagramParser:
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.raw_data = None
        self.participants = []
        self.messages = []

    def load_data(self) -> bool:
        """Loads JSON file(s) from disk."""
        if not self.file_path.exists():
            print(f"Error: Path not found at {self.file_path}")
            return False
        
        try:
            if self.file_path.is_dir():
                print(f"Detected directory. Merging JSONs from {self.file_path}...")
                self.raw_data = {"messages": [], "participants": []}
                # Sort by name to ensure order (message_1, message_2...)
                # usually message_1 is the newest, so order matters for simple concatenation if we didn't sort by time.
                files = sorted(self.file_path.glob("*.json"), key=lambda x: x.name)
                
                if not files:
                    print("No JSON files found in directory.")
                    return False

                for fpath in files:
                    with open(fpath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        self.raw_data["messages"].extend(data.get("messages", []))
                        if not self.raw_data["participants"]:
                            self.raw_data["participants"] = data.get("participants", [])
                
                print(f"Merged {len(files)} files.")
                return True
            else:
                # Single file
                with open(self.file_path, 'r', encoding='utf-8') as f:
                    self.raw_data = json.load(f)
                return True
        except Exception as e:
            print(f"Error loading JSON: {e}")
            return False

    def parse(self) -> pd.DataFrame:
        """
        Parses messages from the raw JSON data.
        Returns a DataFrame with columns: [sender, content, timestamp, type]
        """
        if not self.raw_data:
            if not self.load_data():
                return pd.DataFrame()

        # Handle different Instagram export formats
        
        if "participants" in self.raw_data:
            if isinstance(self.raw_data['participants'], list):
                if len(self.raw_data['participants']) > 0 and isinstance(self.raw_data['participants'][0], dict):
                     self.participants = [p['name'] for p in self.raw_data.get('participants', []) if 'name' in p]
                else:
                     # sometimes just strings?
                     self.participants = [str(p) for p in self.raw_data.get('participants', [])]
        
        raw_msgs = self.raw_data.get('messages', [])
        parsed_msgs = []

        for msg in raw_msgs:
            # Skip unsent or media-only messages if content is missing
            content = msg.get('content')
            
            # Text cleaning could happen here or in a separate cleaner module
            # For now, we just encode generic issues
            if content:
                try:
                    # Instagram JSON often has Mojibake encoding issues (Latin-1 vs UTF-8)
                    # e.g. "ð\x9f\x98\x82" instead of emoji. 
                    # Attempt to fix: encode latin1 -> decode utf-8
                    content = content.encode('latin1').decode('utf-8')
                except:
                    pass # Keep original if fix fails

            parsed_msgs.append({
                'sender': msg.get('sender_name', 'Unknown'),
                'content': content,
                'timestamp_ms': msg.get('timestamp_ms'),
                'type': msg.get('type', 'Generic'),
                'is_unsent': msg.get('is_unsent', False)
            })

        df = pd.DataFrame(parsed_msgs)
        
        # Convert timestamp
        if 'timestamp_ms' in df.columns:
            df['datetime'] = pd.to_datetime(df['timestamp_ms'], unit='ms')
        
        self.messages = df
        
        print(f"Parsed {len(df)} messages.")
        print(f"Participants: {self.participants}")
        
        return df

    def get_stats(self):
        if self.messages is None or self.messages.empty:
            print("No messages parsed.")
            return
        
        print("\n--- Chat Statistics ---")
        print(f"Total Messages: {len(self.messages)}")
        print("Message Counts by Sender:")
        print(self.messages['sender'].value_counts())
        print("-----------------------")

if __name__ == "__main__":
    # Example usage
    # Replace with actual path or use argument parser
    import sys
    
    # Default to data/raw/instagram_export.json if it exists
    default_path = Path("instagram-chat-ai/data/raw/instagram_export.json")
    
    if len(sys.argv) > 1:
        target_path = sys.argv[1]
    elif default_path.exists():
        target_path = str(default_path)
    else:
        # Create a dummy file for testing if main is run
        print("No input file provided and default not found.")
        sys.exit(1)

    print(f"Processing: {target_path}")
    parser = InstagramParser(target_path)
    df = parser.parse()
    parser.get_stats()
