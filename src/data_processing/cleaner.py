import pandas as pd
import re

class DataCleaner:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def clean(self) -> pd.DataFrame:
        if self.df.empty:
            return self.df

        # Remove rows with empty content or just whitespace
        cleaned = self.df.dropna(subset=['content']).copy()
        cleaned = cleaned[cleaned['content'].str.strip().astype(bool)]

        # Remove system messages if caught (e.g. "You unsent a message")
        # Depending on export language, this varies. 
        # For now, rely on `type` field if available
        if 'type' in cleaned.columns:
            cleaned = cleaned[cleaned['type'] != 'Call'] # Remove call logs
            cleaned = cleaned[cleaned['type'] != 'Subscribe']

        # Remove typical automated messages
        # "Liked a message", "Reacted..."
        # Regex for "Reacted .* to your message"
        cleaned = cleaned[~cleaned['content'].str.contains(r"^Reacted .* to your message", regex=True, na=False)]
        
        # Strip whitespace
        cleaned['content'] = cleaned['content'].str.strip()
        
        print(f"Cleaned data: {len(self.df)} -> {len(cleaned)} messages.")
        return cleaned
