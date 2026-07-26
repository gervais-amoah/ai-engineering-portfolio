from openai import OpenAI

client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1/")

# Test 1: Simple prompt
response = client.chat.completions.create(
    model="deepseek-r1:1.5b",
    messages=[{"role": "user", "content": "What is 2+2? Think step by step."}],
    stream=False,
)
print("Raw response:")
print(repr(response.choices[0].message.content))
print("\nNormal response:")
print(response.choices[0].message.content)
