import gradio as gr
from utils import process_uploaded_files, call_claude
import os

# Custom CSS for a polished look
CUSTOM_CSS = """
footer {display: none !important;}
.gr-box {border-radius: 12px;}
"""

def generate_study_guide(files, system_prompt, temperature):
    """Main function called by Gradio."""
    if not files:
        return "Please upload at least one file (text, image, or audio)."
    
    # Check for API keys
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    if not anthropic_key:
        return "❌ ANTHROPIC_API_KEY not set. Please add it to your Space secrets."
    
    try:
        contents = process_uploaded_files(files, openai_key)
        if not contents:
            return "No readable content found in uploaded files."
        result = call_claude(contents, system_prompt, temperature, anthropic_key)
        return result
    except Exception as e:
        return f"❌ Error generating study guide: {str(e)}"

# Default system prompt
DEFAULT_SYSTEM_PROMPT = """You are an expert study guide creator. Given a collection of messy lecture notes (text, images of handwritten notes, screenshots, and transcribed audio), produce a clean, structured study guide. Include:

1. **Key Concepts** – bullet points of the most important ideas, definitions, and formulas.
2. **Practice Questions** – 5–10 questions (multiple choice, short answer, or essay) to test understanding.
3. **Glossary** – key terms with brief definitions.

Format the output in Markdown. Be thorough but concise. Assume the student needs to review for an exam."""

# Build the Gradio interface
with gr.Blocks(css=CUSTOM_CSS, title="Study Guide Generator") as demo:
    gr.Markdown("# 📚 Study Guide Generator")
    gr.Markdown("Upload your messy lecture notes (text, handwritten notes, screenshots, voice memos) and get back a clean, structured study guide with key concepts, practice questions, and a glossary. Powered by Claude.")
    
    with gr.Row():
        with gr.Column(scale=2):
            file_input = gr.File(
                label="Upload your notes",
                file_count="multiple",
                file_types=[".txt", ".md", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp3", ".wav", ".m4a"],
                interactive=True
            )
            with gr.Accordion("Advanced settings", open=False):
                system_prompt = gr.Textbox(
                    label="System prompt",
                    value=DEFAULT_SYSTEM_PROMPT,
                    lines=6,
                    placeholder="Customize the system prompt..."
                )
                temperature = gr.Slider(
                    minimum=0.0, maximum=1.0, value=0.3, step=0.05,
                    label="Temperature"
                )
            generate_btn = gr.Button("✨ Generate Study Guide", variant="primary")
        with gr.Column(scale=3):
            output = gr.Markdown(label="Your Study Guide", value="Your study guide will appear here...")
    
    generate_btn.click(
        fn=generate_study_guide,
        inputs=[file_input, system_prompt, temperature],
        outputs=output
    )
    
    # Examples
    gr.Markdown("### Try these examples")
    gr.Examples(
        examples=[
            ["./sample_notes.txt"],  # We'll create a sample file in the repo
        ],
        inputs=file_input,
        label="Click to load a sample text note"
    )

if __name__ == "__main__":
    demo.launch()
# works
# good enough
# tweak
# recheck this
