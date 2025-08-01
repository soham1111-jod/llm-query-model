import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

async def evaluate_answer(question, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are an insurance policy analyst.
Given the following context:

{context}

Answer this question: "{question}"

Return your answer in this JSON format:
{{
  "question": "...",
  "answer": "...",
  "covered": true/false,
  "conditions": [...],
  "matched_clause": "...",
  "rationale": "..."
}}
"""

    try:
        # Create chat completion using correct v1 client usage
        response = client.chat.completions.create(
            model="gpt-4",  # or "gpt-3.5-turbo"
            messages=[
                {"role": "system", "content": "You are a helpful assistant that returns structured JSON output."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3
        )

        response_content = response.choices[0].message.content.strip()

        # Log the raw response if needed for debugging
        # print("RAW GPT RESPONSE:", response_content)

        # Parse as JSON
        return json.loads(response_content)

    except json.JSONDecodeError:
        return {
            "question": question,
            "answer": response_content,
            "covered": False,
            "conditions": [],
            "matched_clause": "",
            "rationale": "Failed to parse JSON from GPT response"
        }

    except Exception as e:
        return {
            "question": question,
            "answer": f"Error: {str(e)}",
            "covered": False,
            "conditions": [],
            "matched_clause": "",
            "rationale": "OpenAI API call failed"
        }
