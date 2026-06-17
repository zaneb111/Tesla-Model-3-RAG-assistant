# app.py - Gradio UI for Tesla Model 3 RAG Assistant

import gradio as gr
from chat import load_vectorstore, setup_retriever_and_llm, ask_question
import os
from dotenv import load_dotenv

# --- One-time setup (runs once when the app starts) ---
load_dotenv()
groq_api_key = os.environ.get("GROQ_API_KEY")

vectorstore = load_vectorstore()
retriever, llm = setup_retriever_and_llm(vectorstore, groq_api_key)


# --- Function Gradio calls on every user message ---
def chat_fn(message, history):
    answer = ask_question(message, retriever, llm)
    return answer


# --- Build and launch the UI ---
demo = gr.ChatInterface(
    fn=chat_fn,
    title="Tesla Model 3 Owner's Manual Assistant",
    description=(
        "Ask me anything about your Tesla Model 3 — features, controls, "
        "Autopilot, charging, maintenance, warning lights, and more. "
        "Answers are grounded in the official owner's manual."
    ),
    examples=[
        "How do I enable Autopark?",
        "What is the towing capacity of the Model 3?",
        "How do I pair my phone via Bluetooth?",
        "How do I turn on Sentry Mode?",
    ],
)

if __name__ == "__main__":
    demo.launch()