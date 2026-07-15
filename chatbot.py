import os

import ollama

from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HF_TOKEN")

print(f"Token loaded: {hf_token[:10] if hf_token else 'NOT FOUND'}")

client = InferenceClient(
    provider="hf-inference",
    api_key=hf_token
)

# SYSTEM PROMPT - this is where you give your bot a personality
system_prompt = "You are a helpful AI assistant. \
Your name is MyBot. \
Keep all answers short — maximum 3 sentences. \
Do not introduce yourself unless asked. \
Just answer what the user asks directly."

print("ChatBot ready! Type 'quit' to exit")
print("-" * 30)

messages = [{}]

while True:
    user_input = input("You: ")
    
    if user_input.lower() == 'quit':
        break
    
    messages.append({"role": "user", "content": user_input})
    
    #response = ollama.chat(model="tinyllama", messages=messages ,system=system_prompt)
    
    response = client.chat_completion(
        model="mistralai/Mistral-7B-Instruct-v0.3", 
        messages=messages,
         max_tokens=500)

   # bot_reply = response['message']['content']

    bot_reply = response.choices[0].message.content
    messages.append({"role": "assistant", "content": bot_reply})
    
    print(f"Bot: {bot_reply}")
    print()