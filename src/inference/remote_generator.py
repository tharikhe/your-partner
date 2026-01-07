import requests
import json

class RemoteGenerator:
    def __init__(self, api_url):
        """
        Initialize Remote Generator.
        
        Args:
            api_url (str): The public ngrok URL of the Colab server
        """
        self.api_url = api_url.rstrip('/') + '/generate'

    def generate_stream(self, prompt, max_new_tokens=100, temperature=0.7):
        """
        Generate response from remote API.
        Note: The current simple API is not streaming, so we yield the full response once.
        """
        payload = {
            "prompt": prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature
        }
        
        try:
            response = requests.post(self.api_url, json=payload, timeout=120)
            
            if response.status_code == 200:
                result = response.json()
                video_response = result.get('response', '')
                yield video_response
            else:
                yield f"[Error: Server returned status {response.status_code}]"
                
        except requests.exceptions.ConnectionError:
            yield "[Error: Could not connect to Colab server. Check the URL.]"
        except Exception as e:
            yield f"[Error: {str(e)}]"
