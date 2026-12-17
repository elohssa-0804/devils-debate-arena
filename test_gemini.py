from google import genai

# SDK 會自動讀取環境變數 GEMINI_API_KEY
client = genai.Client()

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="用繁體中文打聲招呼，並用一句話說明你現在可以幫忙什麼。",
)

print(response.text)
