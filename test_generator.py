#!/usr/bin/env python3
import json
from src.generator import Generator

def main():
    # Load the context data
    with open('data/context.json', 'r', encoding='utf-8') as f:
        context_data = json.load(f)

    # Convert context to string format for the model
    context_str = json.dumps(context_data, ensure_ascii=False, indent=2)

    # Initialize the generator
    generator = Generator()

    # Test questions
    test_questions = [
        "Bakı regionunun Q2 gəliri nə qədərdir?",
        "Ən yüksək brut marja hansı məhsuldadır?",
        "Ümumi satış gəliri nə qədərdir?",
        "Ən çox müştərisi olan region hansıdır?"
    ]

    print("Testing Generator with Context Data")
    print("=" * 50)

    for question in test_questions:
        print(f"\nSual: {question}")
        try:
            response = generator.generate(question, context_str)
            print(f"Cavab: {response}")
        except Exception as e:
            print(f"Xəta: {e}")
        print("-" * 30)

if __name__ == "__main__":
    main()

