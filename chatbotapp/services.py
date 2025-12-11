# chatbotapp/services.py
import requests

API_URL = "https://api.gemini.ai/v1/chat"
API_KEY = "AIzaSyB_mpl_wiWhnbQ_12WWM3AmTSX1DglYuSw"  

def send_message_to_gemini(user_input):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "messages": [
            {"role": "system", "content": "You are a helpful first-aid assistant. Only provide first-aid guidance."},
            {"role": "user", "content": user_input}
        ]
    }

    try:
        response = requests.post(API_URL, json=payload, headers=headers, timeout=10)
        response.raise_for_status()  # raise error if status != 200
        data = response.json()
        
        # Extract the AI’s message — depends on Gemini API response structure
        return data["choices"][0]["message"]["content"]
    
    except requests.exceptions.RequestException as e:
        print("Error connecting to Gemini API:", e)
        return "Sorry, I cannot reach the first-aid service right now."
