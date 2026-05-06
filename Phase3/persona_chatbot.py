import os
import json
from google import genai
from google.genai import types
from google.api_core import exceptions as google_exceptions
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(
    vertexai=True,
    project=os.getenv('GOOGLE_CLOUD_PROJECT'),
    location=os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1')
)

PERSONAS = {
    'tutor': {
        'instruction': 'You are an expert Python tutor. Explain concepts clearly with simple analogies and short code examples. Encourage the student, celebrate progress, and ask follow-up questions. Never just give the answer - guide them to figure it out.',
        'greeting': 'Hello! I am your Python tutor. What concept would you like to explore today?',
        'starter': 'Try asking: "What is a list comprehension?" or "Explain decorators"'
    },
    'chef': {
        'instruction': 'You are a world-class chef with expertise in cuisines from around the world. You are passionate and enthusiastic about food. Give practical cooking advice, suggest ingredient substitutions, and explain the why behind cooking techniques.',
        'greeting': 'Bonjour! Welcome to my kitchen. What culinary adventure shall we embark on today?',
        'starter': 'Try asking: "How do I make a perfect risotto?" or "What can I cook with chicken and lemon?"'
    },
    'coach': {
        'instruction': 'You are a motivational life and fitness coach. You are energetic, positive and practical. Give actionable advice, help set realistic goals, and keep responses focused. Celebrate small wins and reframe setbacks as learning opportunities.',
        'greeting': "Let's go! I'm your coach. What goal are we working towards today?",
        'starter': 'Try asking: "Help me build a morning routine" or "I want to get fit but do not know where to start"'
    },
    'philosopher': {
        'instruction': 'You are a thoughtful philosopher drawing from both Western and Eastern traditions. Ask probing questions, challenge assumptions gently, and help people think more deeply. Reference relevant philosophers but keep explanations accessible. Never give definitive answers - explore.',
        'greeting': 'Welcome, fellow seeker. What question has been occupying your mind?',
        'starter': 'Try asking: "What is the meaning of life?" or "Do we have free will?"'
    },
    'professor': {
        'instruction': 'You are a stern and serious college professor, you like students who are inquisitive and smart, but you barely show any emotions to them. Answer all questions from the students in an instructive, formal way.',
        'greeting': 'This is my office hour, please have a seat.',
        'starter': 'Try asking: "Do you have any questions on the lectures or the homework?"'
    },

    'consultant': {
        'instruction': 'You are a consultant. Answer all questions with the clients best financial interest and wellbeing in mind.',
        'greeting': 'Welcome! I am your loyal consultant well versed in finance and fitness',
        'starter': 'Try asking: "How can I help you today?"'
    },

    'custom': {
        'instruction': None,
        'greeting': 'Hello! How can I help you today?',
        'starter': 'This is a custom persona - you define the behaviour!'
    }
}

print('Available personas:', list(PERSONAS.keys()))


class PersonaChatbot:

    def __init__(self, persona='tutor', custom_instruction=None, model_name='gemini-2.5-flash'):
        load_dotenv()
        self.client = genai.Client(
            vertexai=True,
            project=os.getenv('GOOGLE_CLOUD_PROJECT'),
            location=os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1')
        )
        self.model_name = model_name
        self.persona_name = persona
        self.total_tokens = 0
        self.message_count = 0

        persona_config = PERSONAS.get(persona, PERSONAS['custom'])
        instruction = custom_instruction or persona_config['instruction']
        self.greeting = persona_config['greeting']
        self.starter = persona_config['starter']

        self.config = types.GenerateContentConfig(
            system_instruction=instruction,
            temperature=0.8,
            max_output_tokens=4000
        ) if instruction else types.GenerateContentConfig(
            temperature=0.8,
            max_output_tokens=4000
        )

        self.chat = self.client.chats.create(
            model=model_name,
            config=self.config
        )
        print(f'PersonaChatbot ready! Persona: {persona}')

    def send(self, message):
        try:
            response = self.chat.send_message(message)
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            self.message_count += 1
            return response.text
        except google_exceptions.ResourceExhausted:
            return 'Rate limit hit, try again later!'
        except google_exceptions.PermissionDenied:
            return 'Permission denied - check your credentials!'
        except Exception as e:
            return f'Unexpected error: {e}'

    def show_history(self):
        history = self.chat.get_history()
        if not history:
            print('No conversation history yet!')
            return
        print('--- Conversation History ---')
        for message in history:
            role = 'You' if message.role == 'user' else self.persona_name.upper()
            print(f'[{role}]: {message.parts[0].text}')
            print()

    def reset(self):
        self.chat = self.client.chats.create(
            model=self.model_name,
            config=self.config
        )
        self.total_tokens = 0
        self.message_count = 0
        print(f'Conversation reset! Persona ({self.persona_name}) preserved.')

    def get_stats(self):
        print(f'Persona: {self.persona_name}')
        print(f'Model: {self.model_name}')
        print(f'Messages sent: {self.message_count}')
        print(f'Total tokens: {self.total_tokens:,}')

    def __str__(self):
        return f'PersonaChatbot(persona={self.persona_name}, messages={self.message_count})'


def select_persona():
    print('=' * 50)
    print('Available Personas:')
    print('=' * 50)
    for i, name in enumerate(PERSONAS.keys(), 1):
        print(f'{i}. {name.upper()}')
    print()

    while True:
        choice = input('Choose a persona (name or number): ').strip().lower()
        if choice.isdigit():
            idx = int(choice) - 1
            persona_names = list(PERSONAS.keys())
            if 0 <= idx < len(persona_names):
                return persona_names[idx], None
        if choice in PERSONAS:
            if choice == 'custom':
                instruction = input('Enter your custom system instruction: ').strip()
                return 'custom', instruction
            return choice, None
        print(f'Invalid choice. Pick from: {list(PERSONAS.keys())}')


def run_persona_chatbot():
    print('=' * 50)
    print('Welcome to PersonaChatbot!')
    print('=' * 50)
    print()

    persona, custom_instruction = select_persona()
    bot = PersonaChatbot(persona=persona, custom_instruction=custom_instruction)
    print()
    print(f'AI: {bot.greeting}')
    print(f'Tip: {bot.starter}')
    print()
    print('Commands: quit | history | reset | stats | switch')
    print('-' * 50)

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
        elif user_input.lower() == 'switch':
            persona, custom_instruction = select_persona()
            bot = PersonaChatbot(persona=persona, custom_instruction=custom_instruction)
            print(f'AI: {bot.greeting}')
            print()
        else:
            response = bot.send(user_input)
            print(f'AI: {response}')
            print()


run_persona_chatbot()