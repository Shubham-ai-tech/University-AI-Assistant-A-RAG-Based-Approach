import gradio as gr
import os  # <--- THIS WAS MISSING!
from chatbot_logic import get_answer

def chat_interface(message, history):
    # 1. Get the answer from the logic file
    answer, sources = get_answer(message)
    
    # 2. Format the sources nicely
    # We use os.path.basename to show just the filename (e.g., "rules.pdf")
    # instead of the full messy path (e.g., "C:/Users/Desktop/...")
    if sources:
        source_str = "\n\n*Sources used: " + ", ".join([os.path.basename(s) for s in sources]) + "*"
    else:
        source_str = ""
    
    return answer + source_str

# Create the UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎓 University AI Assistant")
    gr.Markdown("Ask me anything about course syllabus, fees, exam rules, or campus life!")
    
    # Gradio's built-in Chat Interface
    gr.ChatInterface(
        fn=chat_interface, 
        examples=[
            "What are the rules for attendance?", 
            "What is the fee structure?", 
            "How is CGPA calculated?"
        ],
        title="Student Help Desk",
        type="messages"  # Fixes the warning you saw earlier
    )

if __name__ == "__main__":
    demo.launch(share=True)