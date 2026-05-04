import os
from google import genai
from google.genai import types
from google.api_core import exceptions as google_exceptions
from dotenv import load_dotenv


class SmartQA:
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

    def _build_prompt(self, topic, question, style='detailed'):
        styles = {
            'detailed': 'Give a thorough explanation with examples.',
            'simple': 'Explain simply as if to a complete beginner. Use analogies.',
            'bullet': 'Answer in clear bullet points only. Be concise.',
            'code': 'Focus on code examples. Include runnable Python code.',
            'eli5': 'Explain Like I am 5 years old. Use very simple language and fun analogies.',
            'debate': 'Present both pros and cons. Give a balanced view of both sides.'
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
        try:
            prompt = self._build_prompt(topic, question, style)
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
            self.questions_asked += 1
            self.history.append({
                'topic': topic,
                'question': question,
                'style': style,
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
        try:
            prompt = f"""
You are an expert in {topic}.
Compare {thing1} and {thing2} in a structured way.

Format your response as:
SIMILARITIES: (what they have in common)
{thing1} PROS: (advantages)
{thing2} PROS: (advantages)
VERDICT: (which is better and when)
"""
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=2000
                )
            )
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            self.questions_asked += 1
            self.history.append({
                'topic': topic,
                'question': f'compare {thing1} vs {thing2}',
                'style': 'compare',
                'answer': response.text
            })
            return response.text
        except Exception as e:
            return f'Unexpected error: {e}'

    def quiz(self, topic, number=3):
        try:
            prompt = f"""
You are an expert in {topic}, generate a quiz with {number} multiple choice questions
to test knowledge on this topic. Include the correct answer at the end of each question.
"""
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    max_output_tokens=2000
                )
            )
            if response.usage_metadata:
                self.total_tokens += response.usage_metadata.total_token_count
            self.questions_asked += 1
            return response.text
        except Exception as e:
            return f'Unexpected error: {e}'

    def show_history(self):
        if not self.history:
            print('No history yet!')
            return
        print('--- Question History ---')
        for i, entry in enumerate(self.history):
            print(f"Q{i+1} [{entry['topic']}] ({entry['style']}): {entry['question']}")
            print(f"A: {entry['answer'][:200]}...")  # show first 200 chars
            print('-' * 50)

    def get_stats(self):
        print(f'Model: {self.model_name}')
        print(f'Questions asked: {self.questions_asked}')
        print(f'Total tokens used: {self.total_tokens:,}')


def print_help():
    print("""
Commands:
  ask      - Ask a question about any topic
  compare  - Compare two things on a topic
  quiz     - Generate a quiz on any topic
  history  - Show question history
  stats    - Show usage stats
  styles   - Show available answer styles
  help     - Show this menu
  quit     - Exit
""")


def print_styles():
    print("""
Available styles:
  detailed - Thorough explanation with examples (default)
  simple   - Beginner friendly with analogies
  bullet   - Concise bullet points
  code     - Focus on code examples
  eli5     - Explain Like I'm 5
  debate   - Pros and cons of both sides
""")


def run_smartqa():
    print('=' * 50)
    print('Welcome to SmartQA — AI Powered Q&A Tool')
    print('Type "help" to see available commands')
    print('=' * 50)
    print()

    qa = SmartQA()
    print('SmartQA ready!')
    print()

    while True:
        command = input('Command: ').strip().lower()

        if not command:
            continue

        elif command == 'quit':
            print('Goodbye!')
            qa.get_stats()
            break

        elif command == 'help':
            print_help()

        elif command == 'styles':
            print_styles()

        elif command == 'history':
            qa.show_history()

        elif command == 'stats':
            qa.get_stats()

        elif command == 'ask':
            topic = input('Topic: ').strip()
            question = input('Question: ').strip()
            print('Style (press Enter for default): ', end='')
            style = input().strip() or 'detailed'
            if not topic or not question:
                print('Topic and question cannot be empty!')
                continue
            print()
            print('Thinking...')
            print('-' * 50)
            print(qa.ask(topic, question, style=style))
            print()

        elif command == 'compare':
            topic = input('Topic/field: ').strip()
            thing1 = input('First thing to compare: ').strip()
            thing2 = input('Second thing to compare: ').strip()
            if not topic or not thing1 or not thing2:
                print('All fields required!')
                continue
            print()
            print('Comparing...')
            print('-' * 50)
            print(qa.compare(topic, thing1, thing2))
            print()

        elif command == 'quiz':
            topic = input('Topic: ').strip()
            print('Number of questions (press Enter for 3): ', end='')
            n_input = input().strip()
            n = int(n_input) if n_input.isdigit() else 3
            if not topic:
                print('Topic cannot be empty!')
                continue
            print()
            print('Generating quiz...')
            print('-' * 50)
            print(qa.quiz(topic, number=n))
            print()

        else:
            print(f'Unknown command: "{command}" — type "help" to see available commands')


if __name__ == '__main__':
    run_smartqa()
