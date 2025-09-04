#!/usr/bin/env python3
import json
from src.generator import Generator

def main():
    # Load the context data
    try:
        with open('data/context.json', 'r', encoding='utf-8') as f:
            context_data = json.load(f)
    except FileNotFoundError:
        print("Xəta: data/context.json faylı tapılmadı!")
        return
    except json.JSONDecodeError:
        print("Xəta: JSON faylı düzgün formatda deyil!")
        return

    # Convert context to string format for the model
    context_str = json.dumps(context_data, ensure_ascii=False, indent=2)

    # Initialize the generator
    try:
        generator = Generator()
        print("Generator uğurla yükləndi!")
    except Exception as e:
        print(f"Generator yüklənərkən xəta baş verdi: {e}")
        return

    # Sample questions
    sample_questions = [
        "Bakı regionunun Q2 gəliri nə qədərdir?",
        "Ən yüksək brut marja hansı məhsuldadır?",
        "Ümumi satış gəliri nə qədərdir?",
        "Ən çox müştərisi olan region hansıdır?",
        "Şirkətin adı nədir?"
    ]

    print("\n" + "="*60)
    print("STATISTIK RAG SISTEMI - TEST SUALLARI")
    print("="*60)

    for question in sample_questions:
        print(f"\nSual: {question}")
        try:
            response = generator.generate(question, context_str)
            print(f"Cavab: {response}")
        except Exception as e:
            print(f"Xəta: {e}")
        print("-" * 50)

    # Interactive mode
    print("\n" + "="*60)
    print("INTERAKTIV REJIM")
    print("="*60)
    print("Statistik məlumatlar haqqında suallarınızı verin.")
    print("Çıxmaq üçün 'exit' yazın.\n")

    while True:
        try:
            query = input("Sual: ").strip()
            if not query:
                continue

            if query.lower() in ['exit', 'çıx', 'q', 'quit']:
                print("Sistemdən çıxılır...")
                break

            print("Cavab hazırlanır...")
            response = generator.generate(query, context_str)
            print(f"Cavab: {response}\n")

        except KeyboardInterrupt:
            print("\n\nSistemdən çıxılır...")
            break
        except Exception as e:
            print(f"Xəta baş verdi: {e}\n")

if __name__ == "__main__":
    main()