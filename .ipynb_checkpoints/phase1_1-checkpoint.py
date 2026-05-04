'''
 🏋️ Quick Exercise

Try writing this yourself:

1. Create a dictionary called `ai_config` with these keys: `model`, `temperature`, `max_tokens` with any values you like
2. Create a function called `print_config` that takes the dictionary and prints each setting nicely using f-strings
3. Call the function with your config

Give it a shot and paste your code here — don't worry about it being perfect! 😊

'''
ai_config = {
    'model': 'claude-5.6',
    'temperature':0.8,
    'max_tokens': 500
}

def print_config(config):
    print(f"Model: {config['model']}")
    print(f"Temperature: {config['temperature']}")
    print(f"Max Tokens: {config['max_tokens']}")

#print_config(ai_config)

#EX2
conversation =[#asking for help
    {'role':"user", 'content':"I got a flat tire, help!"},
    {'role':"assistant", 'content':"'Ok, don't panic, here is what you can do:..."},
    {'role':"user", 'content':"ok I am.. now..?"},
    {'role':"assistant", 'content':"Next, ......"},
    {'role':"user", 'content':"But..."},
    {'role':"assistant", 'content':"Next, do.. and it should be ok!"},
] 


def display_conversation(val):
    for m in val:
        print(f"[{m['role'].upper()}] {m['content']}")
        

display_conversation(conversation) 

'''
Write a second function called count_messages that takes the conversation and prints:

Total messages: 4
User messages: 2
Assistant messages: 2
'''

def count_messages(val):
    total = len(val)
    user_count = 0
    assistant_count = 0
    for m in val:
        if m['role']=="user":
            user_count +=1
        elif m['role']=="assistant":
            assistant_count +=1
    print(f"Total Messages: {total}")
    print(f"User Messages: {user_count}")
    print(f"Assistant Messages: {assistant_count}")

count_messages(conversation)

