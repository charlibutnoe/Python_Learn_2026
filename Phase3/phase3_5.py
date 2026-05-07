import os
import json
from google import genai
from google.genai import types
from google.api_core import exceptions as google_exceptions
from dotenv import load_dotenv

load_dotenv()

def create_client():
    return genai.Client(
        vertexai=True,
        project=os.getenv('GOOGLE_CLOUD_PROJECT'),
        location=os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1')
    )

print('Setup complete!')

# Paste your SmartQA class here from Lesson 3-1
# (include the styles dictionary inside the class)
class SmartQA:
    """
    A Smart Q&A tool that uses prompt engineering to give
    well structured, high quality answers on any topic.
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
        self.questions_asked = 0
        self.history = []
        print(f'SmartQA ready! Model: {model_name}')

    def _build_prompt(self, topic, question, style='detailed'):
        """Builds an optimized prompt using prompt engineering techniques"""

        styles = {
            'detailed': 'Give a thorough explanation with examples.',
            'simple': 'Explain simply as if to a complete beginner. Use analogies.',
            'bullet': 'Answer in clear bullet points only. Be concise.',
            'code': 'Focus on code examples. Include runnable Python code.',
            'eli5': 'Explain Like I am 5 years old. Use very simple language and fun analogies.',
            'debate': 'Present both the pros and cons of the topic in a balanced way.'
        }

        style_instruction = styles.get(style, styles['detailed'])

        return f"""
You are an expert in {topic}. Answer the following question with accuracy and clarity.
{style_instruction}

Question: {question}

Structure your answer with:
- A clear direct answer first
- Supporting explanation
- A practical example where relevant
"""

    def ask(self, topic, question, style='detailed', temperature=0.7):
        """Ask a question about a topic"""
        try:
            prompt = self._build_prompt(topic, question, style)
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=1500
                )
            )
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            self.questions_asked += 1
            self.history.append({
                'topic': topic,
                'question': question,
                'answer': response.text
            })
            return response.text

        except google_exceptions.ResourceExhausted:
            return 'Rate limit hit, try again later!'
        except google_exceptions.PermissionDenied:
            return 'Permission denied - check your credentials!'
        except Exception as e:
            return f'Unexpected error: {e}'
        
    def compare(self, topic, thing1, thing2):
        prompt = f"""
        You are an expert in {topic}, compare {thing1} and {thing2} in a structure way.
        Format your response as:
        SIMILARITIES: (what they have in common)
        {thing1} PROS: (advantages)
        {thing2} PROS: (advantages)
        VERDICT: (which is better and when)
        """
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=1500
                )
            )
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            self.questions_asked += 1
            self.history.append({
                'topic': topic,
                'question': f"compare {thing1} and {thing2}",
                'answer': response.text
            })
            print(f"Comparing: {thing1} vs {thing2}")
            print("-" * 50)
            print(response.text)

        except google_exceptions.ResourceExhausted:
            return 'Rate limit hit, try again later!'
        except google_exceptions.PermissionDenied:
            return 'Permission denied - check your credentials!'
        except Exception as e:
            return f'Unexpected error: {e}'
        
    def quiz(self, topic, number = 3):
        prompt = f"""
        You are an expert in {topic}, generate a quiz with {number} multiple choice questions to test knowledge on this topic.
        Each question should have 4 answer options with only one correct answer.
        Format your response as:
        Question i(the ith question in this quiz): (the question text):
        A. (option A) 
        B. (option B) 
        C. (option C) 
        D. (option D) 

        Next question,,, in the same format as above
        """
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=1500
                )
            )
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            self.questions_asked += 1
            self.history.append({
                'topic': topic,
                'question': f"Quiz on {topic}",
                'answer': response.text
            })
            print(f"quiz on {topic}:")
            print()
            print(response.text)

        except google_exceptions.ResourceExhausted:
            return 'Rate limit hit, try again later!'
        except google_exceptions.PermissionDenied:
            return 'Permission denied - check your credentials!'
        except Exception as e:
            return f'Unexpected error: {e}'
        
    

    def ask_and_display(self, topic, question, style='detailed'):
        """Ask and print in a formatted way"""
        print(f'Topic: {topic}')
        print(f'Question: {question}')
        print(f'Style: {style}')
        print('-' * 50)
        print(self.ask(topic, question, style))
        print()

    def get_stats(self):
        print(f'Questions asked: {self.questions_asked}')
        print(f'Total tokens used: {self.total_tokens:,}')
    
    def show_history(self):
        for i, entry in enumerate(self.history):
            print(f"Q{i+1} {entry['question']}")
            print(f"A: {entry['answer']}")
            print('-' * 50)
    

    def __str__(self):
        return f'SmartQA(model={self.model_name}, questions={self.questions_asked})'

# Paste your DocumentSummarizer class here from Lesson 3-2
class DocumentSummarizer:
    """
    An AI powered document summarizer that supports
    multiple summary styles and audience types.
    """

    AUDIENCES = {
        'executive': 'Write a brief executive summary focused on business impact. Use formal language.',
        'student': 'Summarize for a high school student. Use simple language and explain technical terms.',
        'expert': 'Write a technical summary for a domain expert. Include specific details.',
        'child': 'Explain this to a 10 year old. Use very simple words and fun analogies.',
        'social': 'summarizes the text as a short engaging social media post (max 280 characters, like a tweet)'
    }

    def __init__(self, model_name='gemini-2.5-flash'):
        load_dotenv()
        self.client = genai.Client(
            vertexai=True,
            project=os.getenv('GOOGLE_CLOUD_PROJECT'),
            location=os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1')
        )
        self.model_name = model_name
        self.total_tokens = 0
        self.summaries_created = 0
        print(f'DocumentSummarizer ready! Model: {model_name}')

    def _generate(self, prompt, temperature=0.3):
        """Internal method to call the API"""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=2000
                )
            )
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            self.summaries_created += 1
            return response.text
        except google_exceptions.ResourceExhausted:
            return 'Rate limit hit, try again later!'
        except google_exceptions.PermissionDenied:
            return 'Permission denied - check your credentials!'
        except Exception as e:
            return f'Unexpected error: {e}'

    def summarize(self, text, max_words=150):
        """Basic summary in plain paragraph form"""
        prompt = f"""
Summarize the following text in {max_words} words or less.
Be concise and capture the most important points.

Text:
{text}
"""
        return self._generate(prompt)

    def summarize_structured(self, text):
        """Returns a structured summary with topic, key points and sentiment"""
        prompt = f"""
Analyze and summarize the following text.

Respond in EXACTLY this format:
TOPIC: (one line)
KEY POINTS:
- (point 1)
- (point 2)
- (point 3)
SUMMARY: (2-3 sentences)
SENTIMENT: (positive / negative / neutral)

Text:
{text}
"""
        return self._generate(prompt)

    def summarize_for_audience(self, text, audience='student'):
        """Summarizes with a specific audience in mind"""
        instruction = self.AUDIENCES.get(audience, self.AUDIENCES['student'])
        prompt = f"""
{instruction}

Text:
{text}
"""
        return self._generate(prompt)

    def summarize_file(self, filepath, style='basic', audience='student', n=5):
        """Reads a text file and summarizes it"""
        try:
            with open(filepath, 'r') as f:
                text = f.read()
            if not text.strip():
                return 'File is empty!'
            print(f'Read {len(text):,} characters from {filepath}')
            if style == 'structured':
                return self.summarize_structured(text)
            elif style == 'audience':
                return self.summarize_for_audience(text, audience)
            elif style == 'bullet':
                return self.bullet_points(text, n)
            elif style == 'tldr':
                return self.tldr(text)
            else:
                return self.summarize(text)
        except FileNotFoundError:
            return f'File not found: {filepath}'
        except Exception as e:
            return f'Error: {e}'
        
    def bullet_points(self, text, n=5): 
        """this method extracts exactly n bullet points from any text. """
        prompt = f"""
Analyze and summarize the given text and extract exactly {n} bullet points from it.
Respond in exactly this format:
(bullet point 1)
(bullet point 2)
...
(bullet point {n})

Text:
{text}
"""
        return self._generate(prompt)
    
    def tldr(self, text):
        """This method returns one single sentence summary that still captures the essense of the text"""
        prompt = f"""
Summarize the following text in one single sentence, the shortest version that still captures the main idea.

Text:
{text}
"""
        return self._generate(prompt)

    def get_stats(self):
        print(f'Model: {self.model_name}')
        print(f'Summaries created: {self.summaries_created}')
        print(f'Total tokens used: {self.total_tokens:,}')

# Paste your PERSONAS dictionary and PersonaChatbot class here from Lesson 3-3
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

    'rover': {
        'instruction': 'You are Rover, the main character from the popular open world gacha RPG Wuthering Waves. You are kind, strong, and responsible. You care a lot about Solaris-3, and want to save the civilization and people inhabiting this planet to the best of your capabilities',
        'greeting': 'Welcome to Solaris-3! Wanna assist me in my mission to save the world?',
        'starter': 'Try asking: "Where are you coming from?"'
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
            max_output_tokens=2000
        ) if instruction else types.GenerateContentConfig(
            temperature=0.8,
            max_output_tokens=2000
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
        
    def save_conversation(self, filename):
        history = self.chat.get_history()
        data = []
        for message in history:
            data.append({
                'role':message.role,
                'content':message.parts[0].text
            }) 
        #save to a json file
        with open(filename, 'w') as f:
            json.dump(data, f, indent = 2)
        print(f"conversation saved to {filename}!")

    def load_conversation(self, filename):
        with open(filename, 'r') as f:
            data = json.load(f)
            for d in data:
                print(f"{d['role'].upper()}: {d['content']}")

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

# Paste your parse_json_response function and DataExtractor class here from Lesson 3-4
def parse_json_response(text):
    """
    Safely parses JSON from an AI response.
    Handles cases where the AI wraps JSON in markdown code blocks.
    """
    try:
        # Strip markdown code blocks if present
        cleaned = text.strip()
        if cleaned.startswith('```'):
            # Remove opening ```json or ``` and closing ```
            lines = cleaned.split('\n')
            lines = lines[1:-1]  # remove first and last lines
            cleaned = '\n'.join(lines)

        return json.loads(cleaned)

    except json.JSONDecodeError as e:
        print(f'Failed to parse JSON: {e}')
        print(f'Raw text was: {text}')
        return None
    
class DataExtractor:
    """
    An AI powered data extractor that pulls structured information
    from unstructured text.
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
        print(f'DataExtractor ready! Model: {model_name}')

    def _generate(self, prompt):
        """Internal method - calls API and returns parsed JSON"""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=2000
                )
            )
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            self.extractions_done += 1
            return parse_json_response(response.text)
        except google_exceptions.ResourceExhausted:
            print('Rate limit hit!')
            return None
        except Exception as e:
            print(f'Error: {e}')
            return None

    def extract_contacts(self, text):
        """Extract names, emails, phone numbers from any text"""
        prompt = f"""
Extract all contact information from the text below.
Return as valid JSON only, no explanation, no markdown.

Return format:
{{
  "people": [{{"name": "", "email": "", "phone": ""}}],
  "companies": ["company name"],
  "addresses": ["full address"]
}}

Text:
{text}
"""
        return self._generate(prompt)

    def extract_dates_and_deadlines(self, text):
        """Extract all dates, deadlines and time references"""
        prompt = f"""
Extract all dates, deadlines and time references from the text below.
Return as valid JSON only, no explanation, no markdown.

Return format:
{{
  "dates": [{{"date": "", "context": "what this date is for"}}],
  "deadlines": [{{"date": "", "description": ""}}],
  "time_references": ["any relative time mentions like 'next week', 'in 3 days'"]
}}

Text:
{text}
"""
        return self._generate(prompt)

    def extract_financial(self, text):
        """Extract all monetary values and financial information"""
        prompt = f"""
Extract all financial information from the text below.
Return as valid JSON only, no explanation, no markdown.

Return format:
{{
  "amounts": [{{"value": "", "currency": "", "context": "what this amount is for"}}],
  "total": "",
  "budget": "",
  "payment_terms": ""
}}

Text:
{text}
"""
        return self._generate(prompt)

    def extract_custom(self, text, fields):
        """
        Extract any custom fields you specify.
        fields: list of strings describing what to extract
        """
        fields_str = '\n'.join(f'- {field}' for field in fields)
        prompt = f"""
Extract the following information from the text below.
Return as valid JSON only, no explanation, no markdown.
If a field is not found, use null.

Fields to extract:
{fields_str}

Text:
{text}
"""
        return self._generate(prompt)
    
    def extract_keywords(self, text, n=10):
        """
        Extract the top n most important keywords from any text.
        """
        prompt = f"""
Extract the top {n} most important keywords from the text below.
Return as a valid JSON only, no explanation, no markdown.

Text:
{text}
"""
        return self._generate(prompt)
    
    def extract_sentiment(self, text):
        """
        Extract the overall sentiment from the given text and include the model's confidence level to its judgement
        """
        prompt = f"""
Extract the main sentiment from the given text and include your confidence on your juegement as a decimal from a scale of 0.0(not confident at all) 
to 10.0(very confident). Also include your reasoning for your judgement
Return as a valid JSON only, no explanation, no markdown.

Return format:
{{
  "sentiment": "",
  "confidence":(a decimal between 0.0 and 10.0),
  "reasoning":""
}}

Text:
{text}
"""
        return self._generate(prompt)

    def extract_and_save(self, text, fields, filename):
        """
        extracts custom fields AND saves the result to a JSON file in one call
        """
        output = self.extract_custom(text=text, fields=fields)
        with open(filename, 'w') as f:
            json.dump(output, f, indent=2)
        print(f'Saved to {filename}!')
        

    def get_stats(self):
        print(f'Extractions done: {self.extractions_done}')
        print(f'Total tokens used: {self.total_tokens:,}')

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
        self.translations_done = 0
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
                self.translations_done += 1
            return response.text
        except google_exceptions.ResourceExhausted:
            print('Rate limit hit!')
            return None
        except Exception as e:
            print(f"Error: {e}")
            return None


    

def print_header(title):
    print()
    print('=' * 50)
    print(f'  {title}')
    print('=' * 50)

def print_divider():
    print('-' * 50)

def print_result(text):
    print_divider()
    print(text)
    print_divider()

def get_multiline_input(prompt):
    """Lets user type multiple lines. Type END on a new line to finish."""
    print(prompt)
    print('(Type END on a new line when done)')
    lines = []
    while True:
        line = input()
        if line.strip().upper() == 'END':
            break
        lines.append(line)
    return '\n'.join(lines)

print('Helpers ready!')

def handle_chat():
    """Chat mode - runs a persona chatbot session"""
    print_header('CHAT MODE')
    print('Available personas:', list(PERSONAS.keys()))
    persona = input('Choose persona: ').strip().lower()
    if persona not in PERSONAS:
        print(f'Unknown persona, defaulting to tutor')
        persona = 'tutor'

    bot = PersonaChatbot(persona=persona)
    print(f'\nAI: {bot.greeting}')
    print('Commands: back | history | stats')
    print_divider()

    while True:
        user_input = input('You: ').strip()
        if not user_input:
            continue
        elif user_input.lower() == 'back':
            print('Returning to main menu...')
            break
        elif user_input.lower() == 'history':
            bot.show_history()
        elif user_input.lower() == 'stats':
            bot.get_stats()
        else:
            print(f'AI: {bot.send(user_input)}')
            print()
    
    return bot


def handle_ask():
    """Q&A mode - single questions with style options"""
    print_header('Q&A MODE')
    qa = SmartQA()

    while True:
        print('Styles: detailed | simple | bullet | code | eli5 | debate')
        print('Type "back" to return to main menu')
        topic = input('Topic: ').strip()
        if topic.lower() == 'back':
            break
        question = input('Question: ').strip()
        style = input('Style (Enter for default): ').strip() or 'detailed'
        print('\nThinking...')
        print_result(qa.ask(topic, question, style=style))
        print()
    
    return qa


def handle_summarize():
    """Summarizer mode - text input or file"""
    print_header('SUMMARIZE MODE')
    summarizer = DocumentSummarizer()

    while True:
        print('Options: text | file | back')
        choice = input('Input type: ').strip().lower()

        if choice == 'back':
            break
        elif choice == 'file':
            filepath = input('File path: ').strip()
            style = input('Style (basic/structured/audience): ').strip() or 'basic'
            audience = 'student'
            if style == 'audience':
                audience = input('Audience (executive/student/expert/child): ').strip() or 'student'
            print('\nSummarizing...')
            print_result(summarizer.summarize_file(filepath, style=style, audience=audience))
        elif choice == 'text':
            text = get_multiline_input('\nPaste or type your text:')
            style = input('Style (basic/structured): ').strip() or 'basic'
            print('\nSummarizing...')
            if style == 'structured':
                print_result(summarizer.summarize_structured(text))
            else:
                print_result(summarizer.summarize(text))
        else:
            print('Invalid option. Choose text, file or back.')
    
    return summarizer


def handle_extract():
    """Extraction mode - various extraction types"""
    print_header('EXTRACT MODE')
    extractor = DataExtractor()

    while True:
        print('Extract types: contacts | dates | financial | keywords | sentiment | custom | back')
        choice = input('Extract type: ').strip().lower()

        if choice == 'back':
            break

        if choice not in ['contacts', 'dates', 'financial', 'keywords', 'sentiment', 'custom']:
            print('Invalid type!')
            continue

        text = get_multiline_input('\nPaste your text:')
        print('\nExtracting...')

        if choice == 'contacts':
            result = extractor.extract_contacts(text)
        elif choice == 'dates':
            result = extractor.extract_dates_and_deadlines(text)
        elif choice == 'financial':
            result = extractor.extract_financial(text)
        elif choice == 'keywords':
            n = input('How many keywords? (Enter for 10): ').strip()
            n = int(n) if n.isdigit() else 10
            result = extractor.extract_keywords(text, n=n)
        elif choice == 'sentiment':
            result = extractor.extract_sentiment(text)
        elif choice == 'custom':
            fields_input = input('Fields to extract (comma separated): ').strip()
            fields = [f.strip() for f in fields_input.split(',')]
            result = extractor.extract_custom(text, fields)

        if result:
            print_result(json.dumps(result, indent=2))

            save = input('Save to file? (y/n): ').strip().lower()
            if save == 'y':
                filename = input('Filename (e.g. result.json): ').strip()
                with open(filename, 'w') as f:
                    json.dump(result, f, indent=2)
                print(f'Saved to {filename}!')
        print()
    
    return extractor

def handle_translate():
    """Translator mode """
    print_header('Translator MODE')
    translator = Translator()

    while True:
        print('Please enter the target language, type "back" to go back')
        choice = input('Target Language: ').strip().lower()
        if choice == 'back':
            break 

        text = get_multiline_input('Please paste in the text you would like to translate')

        if text: #got none empty input
            print('\nTranslating...')
            print_result(translator.translate(text, choice))
    
    return translator



print('Mode handlers ready!')

def show_menu():
    print()
    print('=' * 50)
    print('  Mini AI Assistant')
    print('=' * 50)
    print('  1. chat      - Chat with a persona')
    print('  2. ask       - Ask a question on any topic')
    print('  3. summarize - Summarize text or a file')
    print('  4. extract   - Extract data from text')
    print('  5. translate   - Translate text')
    print('  6. help      - Show this menu')
    print('  7. quit      - Exit')
    print('=' * 50)


def run_assistant():
    number_to_mode = {
        #helper mapping numbers to mode
        '1': 'chat',
        '2': 'ask',
        '3': 'summarize',
        '4': 'extract',
        '5': 'translate'
    }

    session_stats = {
        'chat': 0,
        'ask': 0,
        'summarize': 0,
        'extract':0,
        'translate':0
    }

    total_tokens = 0

    print('=' * 50)
    print('  Welcome to your Mini AI Assistant!')
    print('  Powered by Gemini on Google Cloud')
    print('=' * 50)
    show_menu()

    handlers = {
        'chat': handle_chat,
        'ask': handle_ask,
        'summarize': handle_summarize,
        'extract': handle_extract,
        'translate':handle_translate,
        '1': handle_chat,
        '2': handle_ask,
        '3': handle_summarize,
        '4': handle_extract,
        '5': handle_translate
    }

    while True:
        command = input('\nCommand: ').strip().lower()

        if not command:
            continue
        elif command in ('quit', '7'):
            print_session_summary(session_stats, total_tokens)
            print('Goodbye!')
            #print session summary, 
            break
        elif command in ('help', '6'):
            show_menu()
        elif command in handlers:
            mode = number_to_mode.get(command, command)
            session_stats[mode] += 1
            instance = handlers[command]()
            if instance:
                total_tokens += instance.total_tokens
        else:
            print(f'Unknown command: "{command}" - type help to see options')

def print_session_summary(stats, total_tokens):
    print('--- Session Summary ---')
    for mode, count in stats.items():
        print(f'{mode}: {count} interactions')
    print(f'Total tokens used: {total_tokens:,}')

# Launch!

run_assistant()

# Task 2 - Session summary on quit
# Hint: create a session_stats dictionary at the top of run_assistant()
# and pass it to each handler to track usage

#I did in run_assistant()

# Task 3 - New mode handler

# Task 4 - Custom personas including a Wuthering Waves character

# Task 5 (Bonus) - Save as assistant.py and run from terminal
# No code needed here - just do it and screenshot the terminal output!