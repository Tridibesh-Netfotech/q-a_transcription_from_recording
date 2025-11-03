# questions and answers transcription from call recording (my approch)

# Gemini 

import whisper
import google.generativeai as genai
import pandas as pd

genai.configure(api_key="api_key")

model = whisper.load_model("small")
audio_path = r"C:\Users\Tridibesh Debnath\OneDrive\Desktop\exotel\4ed5c31ca86c3b57_20251024041316.wav"
result = model.transcribe(audio_path)
context = result["text"]

print("Transcription:\n", context)

MODEL_NAME = "models/gemini-flash-latest"

def ask_gemini(question):
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer based only on context."
    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt)
    return response.text.strip()

predefined_questions = [
    "What is the speaker's name?",
    "What is the speaker's experience?",
    "What skills does the speaker have?",
    "What kind of job is the speaker looking for?",
    "What are the speaker’s career goals?"
]

qa_list = []
for q in predefined_questions:
    answer = ask_gemini(q)
    qa_list.append({"Question": q, "Answer": answer})

df = pd.DataFrame(qa_list)
print("\nQuestions and Answers Table:")
print(df)

df.to_csv("audio_qa.csv", index=False)