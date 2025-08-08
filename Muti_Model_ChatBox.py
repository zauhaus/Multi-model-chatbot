import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import anthropic
import pathlib

# Print current working directory (to debug .env location)
print("Current working directory:", pathlib.Path().resolve())

# Load environment variables from .env in current directory
load_dotenv(override=True)

openai_api_key = os.getenv('OPENAI_API_KEY')
anthropic_api_key = os.getenv('ANTHROPIC_API_KEY')

# Check and print API key presence
if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
else:
    print("OpenAI API Key not set")

if anthropic_api_key:
    print(f"Anthropic API Key exists and begins {anthropic_api_key[:7]}")
else:
    print("Anthropic API Key not set")

# Initialize clients with keys
openai = OpenAI(api_key=openai_api_key)
claude = anthropic.Anthropic(api_key=anthropic_api_key)

MODEL_OPTIONS = {
    "OpenAI GPT-4o-mini": "openai",
    "Anthropic Claude 3 Haiku": "claude"
}

def multi_model_chat(message, history, model_choice):
    if MODEL_OPTIONS[model_choice] == "openai":
        system_message = "You are a helpful assistant."
        messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
        try:
            stream = openai.chat.completions.create(model="gpt-4o-mini", messages=messages, stream=True)
            response = ""
            for chunk in stream:
                response += chunk.choices[0].delta.content or ''
                yield response
        except Exception as e:
            yield f"[OpenAI Error] {e}"
    else:  # Claude
        try:
            with claude.messages.stream(
                model="claude-3-haiku-20240307",
                messages=[{"role": "user", "content": message}],
                max_tokens=1024
            ) as stream:
                response = ""
                for text in stream.text_stream:
                    response += text
                    yield response
        except Exception as e:
            yield f"[Claude Error] {e}"

with gr.Blocks() as demo:
    gr.Markdown("# 🤖 Multi-Model Chat Assistant")
    with gr.Row():
        model_selector = gr.Dropdown(label="Choose Model", choices=list(MODEL_OPTIONS.keys()), value="OpenAI GPT-4o-mini")
    gr.ChatInterface(fn=multi_model_chat, type="messages", additional_inputs=[model_selector])
demo.launch(inbrowser=True)