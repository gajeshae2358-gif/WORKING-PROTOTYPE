
import time
import requests
import mlflow

from google import genai
from dotenv import load_dotenv


# Load API key from .env file
load_dotenv()


# Initialize Gemini client
client = genai.Client()


# Create MLflow experiment
mlflow.set_experiment("LLM-Performance-Comparison")


# Common prompt for both models
prompt = "Explain LLM Management in simple English."


# Function to track model performance
def track_model(model_name, generate_answer):

    print(f"\nTesting {model_name}...")

    with mlflow.start_run(run_name=model_name):

        start_time = time.time()

        answer = generate_answer()

        response_time = time.time() - start_time

        # Log model information
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("prompt", prompt)

        # Log performance metrics
        mlflow.log_metric(
            "response_time_seconds",
            response_time
        )

        mlflow.log_metric(
            "response_length",
            len(answer)
        )

        # Save generated response
        mlflow.log_text(
            answer,
            f"{model_name}_response.txt"
        )

        # Display results
        print(f"\n{model_name} RESPONSE:\n")
        print(answer)

        print(
            "\nResponse time:",
            round(response_time, 2),
            "seconds"
        )

        print("\nExperiment recorded successfully!")


# Gemini model function
def gemini_answer():

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text


# Ollama model function
def ollama_answer():

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:1b",
            "prompt": prompt,
            "stream": False
        },
        timeout=300
    )

    response.raise_for_status()

    answer = response.json()["response"]

    if not answer:
        raise ValueError("Ollama returned an empty response.")

    return answer


# Compare both AI models
models = [
    ("Gemini", gemini_answer),
    ("Ollama-Llama-3.2", ollama_answer)
]


for model_name, function in models:

    try:
        track_model(model_name, function)

    except Exception as error:

        print(f"\n{model_name} ERROR:")
        print(error)


print("\nMLflow experiment completed!")
