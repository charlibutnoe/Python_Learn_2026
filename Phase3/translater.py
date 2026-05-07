import os
import json
from google import genai
from google.genai import types
from google.api_core import exceptions as google_exceptions
from dotenv import load_dotenv


class Translator:
    """
    An AI powered translater that can translate any foreign language text into another target language. 
    """

    def __init__(self, model_name='gemini-2.5-flash'):
        load_dotenv()
        self.client = genai.Client(
            vertexai=True,
            project=os.getenv('GOOGLE_CLOUD_PROJECT'),
            location=os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1')
        )
        self.model_name = model_name
        self.total_tokens = 0
        self.extractions_done = 0
        print(f'Translator ready! Model: {model_name}')

    def translate(self, text, target_language):
        prompt = f"""
translate the given text to {target_language}.
preserve the original tone and meaning.
Return only the translated text, no explanation. 

Text:
{text}
"""
        try:
            response = self.client.models.generate_content(
                model = self.model_name,
                contents = prompt,
                config = types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=3000
                )
            )
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            return response.text
        except google_exceptions.ResourceExhausted:
            print('Rate limit hit!')
            return None
        except Exception as e:
            print(f"Error: {e}")
            return None
        


    







