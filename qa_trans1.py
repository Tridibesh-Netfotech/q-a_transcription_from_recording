# questions and answers transcription from call recording (my approch)


# OpenAI

import whisper
from openai import OpenAI
import pandas as pd

client = OpenAI(api_key="your_api_key")

model = whisper.load_model("small")
audio_path = r"C:\Users\Tridibesh Debnath\OneDrive\Desktop\exotel\4ed5c31ca86c3b57_20251024041316.wav"
result = model.transcribe(audio_path)
context = result["text"]

print("Transcription:\n", context)

def ask_openai(question):
    prompt = f"""
You are a helpful assistant. Use only the context below to answer.

Context:
{context}

Question:
{question}

Answer briefly and clearly.
"""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )
    return response.choices[0].message.content.strip()

predefined_questions = [
    # "What foods are mentioned?",
    # "What restores health?",
    # "Which drinks are mentioned?",
    # "Which foods taste fine with ham?"
    "What is the speaker's name?",
    "What is the speaker's experience?",
    "What skills does the speaker have?",
    "What kind of job is the speaker looking for?",
    "What are the speaker’s career goals?"
]

qa_list = []
for q in predefined_questions:
    answer = ask_openai(q)
    qa_list.append({"Question": q, "Answer": answer})

df = pd.DataFrame(qa_list)
print("\nQuestions and Answers Table:")
print(df)

df.to_csv("audio_qa_openai.csv", index=False)
