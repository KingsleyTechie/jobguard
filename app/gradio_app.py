"""Web demo (Gradio). Runs locally or as a Hugging Face Space.

    pip install "jobguard[demo]"
    python app/gradio_app.py
"""

from __future__ import annotations

import gradio as gr

from jobguard import JobGuard

EXAMPLES = [
    "Software Engineer at a mid-size fintech company in Austin, TX. Requirements: 3+ years Python "
    "experience, BSc in Computer Science or equivalent. Benefits: health insurance, 401k matching, "
    "hybrid work. Apply through our official careers page.",
    "URGENT HIRING! Work from home and earn $5000 per week, no experience needed! Contact us on WhatsApp "
    "immediately. A small processing fee and starter kit purchase is required before we can send your "
    "equipment. Limited positions, act now!",
    "Simple online job: rate videos and like products for cash. Complete easy tasks to unlock higher "
    "paying tasks. No interview necessary, hired the same day. Message us on Telegram to start earning today.",
    "asdfghjkl qwertyuiop zxcvbnm 1234567890 !@#$%^&*() job apply now",
    "Hiring now!!",
]

guard = JobGuard.from_pretrained()


def classify(text: str):
    if not text.strip():
        return {}, "Enter a job posting."
    p = guard.predict(text)
    flags = "\n".join(f"- **{c.replace('_', ' ')}**: {', '.join(h)}" for c, h in p.red_flags.items())
    return p.probabilities, (flags or "No lexicon red flags found (the model decides from the full text).")


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=10, label="Job posting", placeholder="Paste the full job advert here"),
    outputs=[gr.Label(num_top_classes=3, label="Prediction"), gr.Markdown(label="Scam red flags (FTC/BBB lexicon)")],
    examples=EXAMPLES,
    title="JobGuard: Real, Fake or Invalid job posting?",
    description="Fine-tuned DistilBERT, 98.9% accuracy on a balanced held-out test set. "
                "A decision aid, not a verdict: always verify an employer independently.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
