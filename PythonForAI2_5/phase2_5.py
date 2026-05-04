import os
from google import genai
from google.genai import types
from google.api_core import exceptions as google_exceptions
from dotenv import load_dotenv

class Chatbot:
    def __init__(self, model_name='gemini-2.5-flash', system_instruction=None, max_output_tokens=500):
        load_dotenv()
        project = os.getenv('GOOGLE_CLOUD_PROJECT')
        location = os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1')

        if not project:
            raise ValueError('GOOGLE_CLOUD_PROJECT not found in .env file!')

        # ADC authentication - no API key needed!
        self.client = genai.Client(
            vertexai=True,
            project=project,
            location=location
        )
        self.model_name = model_name
        self.total_tokens = 0

        # Build config
        config = types.GenerateContentConfig(
            max_output_tokens=max_output_tokens,
            temperature=0.7
        )
        if system_instruction:
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                max_output_tokens=max_output_tokens,
                temperature=0.7
            )

        # Create the chat session
        self.chat = self.client.chats.create(
            model=model_name,
            config=config
        )
        print(f'Chatbot ready! Model: {model_name}')

    def send(self, message):
        try:
            response = self.chat.send_message(message)
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            return response.text
        except google_exceptions.ResourceExhausted:
            return 'Rate limit hit, try again later!'
        except google_exceptions.PermissionDenied:
            return 'Permission denied - check your Google Cloud credentials!'
        except google_exceptions.NotFound:
            return 'Model not found - check your model name!'
        except Exception as e:
            return f'Unexpected error: {e}'

    def show_history(self):
        print('--- Conversation History ---')
        for message in self.chat.get_history():
            print(f'[{message.role.upper()}]: {message.parts[0].text}')
            print()

    def reset(self):
        self.chat = self.client.chats.create(model=self.model_name)
        self.total_tokens = 0
        print('Conversation reset!')

    def get_stats(self):
        print(f'Model: {self.model_name}')
        print(f'Messages so far: {len(self.chat.get_history())}')
        print(f'Total tokens used: {self.total_tokens:,}')

    def __str__(self):
        return f'Chatbot(model={self.model_name}, messages={len(self.chat.get_history())})'


''' 
#Test it!

bot = Chatbot(system_instruction='You are a friendly assistant who loves Python.')
print(bot.send('Hi! My favourite language is Python too.'))
print()
print(bot.send('What should I learn next after basic Python?'))
print()
bot.get_stats()

'''
def run_chatbot(system_instruction=None):
    print('=' * 50)
    print('Welcome to your AI Chatbot!')
    print('Commands: quit | history | reset | stats')
    print('=' * 50)

    bot = Chatbot(system_instruction=system_instruction)
    print()

    while True:
        user_input = input('You: ').strip()

        if not user_input:
            continue
        elif user_input.lower() == 'quit':
            print('Goodbye!')
            bot.get_stats()
            break
        elif user_input.lower() == 'history':
            bot.show_history()
        elif user_input.lower() == 'reset':
            bot.reset()
        elif user_input.lower() == 'stats':
            bot.get_stats()
        else:
            response = bot.send(user_input)
            print(f'AI: {response}')
            print()


# Run the chatbot!
# You can give it any personality you like with system_instruction
run_chatbot(system_instruction='You are a helpful and friendly assistant. Keep responses concise.')