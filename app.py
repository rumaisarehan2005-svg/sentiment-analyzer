from transformers import pipeline
import gradio as gr

# Explicit model load (Hugging Face se)
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

def analyze(text):
    result = classifier(text)
    return result[0]['label'] + " (Confidence: " + str(result[0]['score']) + ")"

demo = gr.Interface(
    fn=analyze,
    inputs="text",
    outputs="text",
    title="Sentiment Analyzer AI"
)

demo.launch(share=True)