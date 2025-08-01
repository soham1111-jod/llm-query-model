import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

async def parse_query(question: str):
    prompt = f"""
    Extract structured intent from the query below:
    Query: "{question}"
    Return format:
    {{
      "intent": "...",
      "target": "...",
      "conditions_required": true/false
    }}
    """
    
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}]
        )
        
        # Parse JSON response safely instead of using eval()
        response_content = response.choices[0].message.content
        return json.loads(response_content)
    
    except json.JSONDecodeError:
        # Fallback if JSON parsing fails
        return {
            "intent": "question_answering",
            "target": question,
            "conditions_required": False
        }
    except Exception as e:
        return {
            "intent": "error",
            "target": question,
            "conditions_required": False
        }