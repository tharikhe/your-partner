from collections import Counter
import re
import pandas as pd
from typing import Dict, List, Any

class StyleAnalyzer:
    def __init__(self, df: pd.DataFrame, target_user: str):
        self.df = df
        self.target_user = target_user
        self.user_msgs = df[df['sender'] == target_user]['content'].dropna().astype(str).tolist()

    def analyze(self) -> Dict[str, Any]:
        if not self.user_msgs:
            return {"error": "No messages found for this user"}

        stats = {
            "total_messages": len(self.user_msgs),
            "avg_length_chars": sum(len(m) for m in self.user_msgs) / len(self.user_msgs),
            "avg_length_words": sum(len(m.split()) for m in self.user_msgs) / len(self.user_msgs),
            "common_emojis": self._extract_emojis(),
            "vocabulary_size": len(set(" ".join(self.user_msgs).lower().split())),
            "punctuation_style": self._analyze_punctuation(),
            "top_phrases": self._get_top_phrases(n=3)
        }
        return stats

    def _extract_emojis(self) -> List[tuple]:
        # Simple regex for emojis range (basic implementation)
        # For production, use 'emoji' library
        emojis = re.findall(r'[^\w\s,.]', " ".join(self.user_msgs))
        return Counter(emojis).most_common(10)

    def _analyze_punctuation(self) -> Dict[str, float]:
        total = len(self.user_msgs)
        return {
            "exclamations": sum(1 for m in self.user_msgs if "!" in m) / total,
            "questions": sum(1 for m in self.user_msgs if "?" in m) / total,
            "lowercase_start": sum(1 for m in self.user_msgs if m and m[0].islower()) / total
        }

    def _get_top_phrases(self, n=3) -> List[tuple]:
        words = " ".join(self.user_msgs).lower().split()
        # Basic n-grams could be implemented here
        return Counter(words).most_common(10)
