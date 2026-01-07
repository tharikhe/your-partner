import pandas as pd
import json
from pathlib import Path

class DatasetFormatter:
    def __init__(self, df: pd.DataFrame, target_user: str):
        self.df = df
        self.target_user = target_user

    def create_chatml_dataset(self, output_path: str):
        """
        Converts linear messages into Instruction (Others) -> Response (Target User) pairs.
        Format: ChatML
        """
        conversations = []
        
        # Sort by time
        if 'timestamp_ms' in self.df.columns:
            self.df = self.df.sort_values('timestamp_ms')
        
        # Simple heuristic: If prev msg is NOT target_user AND curr msg IS target_user -> PAIR
        # This ignores multi-turn context for now, focusing on single turn response.
        
        msgs = self.df.to_dict('records')
        
        for i in range(1, len(msgs)):
            curr = msgs[i]
            prev = msgs[i-1]
            
            if str(curr['sender']) == self.target_user and str(prev['sender']) != self.target_user:
                # Valid pair
                # Check time gap? (e.g. if > 1 hour, maybe not a reply)
                # For now, ignore time gap
                
                conversation = {
                    "messages": [
                        {"role": "user", "content": str(prev['content'])},
                        {"role": "assistant", "content": str(curr['content'])}
                    ]
                }
                conversations.append(conversation)

        # Save to JSONL
        output_path = Path(output_path)
        with open(output_path, 'w', encoding='utf-8') as f:
            for conv in conversations:
                f.write(json.dumps(conv, ensure_ascii=False) + '\n')
        
        print(f"Created {len(conversations)} training pairs at {output_path}")
        return len(conversations)
