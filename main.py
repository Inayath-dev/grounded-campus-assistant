"""Interactive terminal campus assistant."""
import sys

from assistant import CampusAssistant
from gemini import Gemini, GeminiError, ROOT, usage_summary
from retrieval import Retriever, load_documents


def build_assistant(api):
    chunks = load_documents(ROOT / "documents")
    return CampusAssistant(Retriever(chunks, api), api.generate)


def main():
    api = None
    try:
        api = Gemini()
        print("Grounded Campus Assistant | Fictional campus")
        print("Indexing the demo documents...")
        assistant = build_assistant(api)
        print("Ask about the library, computer lab, academics or services. Type exit to quit.")
        while True:
            question = input("\nQuestion: ")
            if question.strip().lower() in {"exit", "quit"}:
                break
            result = assistant.ask(question)
            print(f"[{result.status}] {result.answer}")
            if result.sources:
                print("Sources:", ", ".join(result.sources))
            if result.error:
                print(result.error)
            print("Session usage:", usage_summary(api.usage.snapshot()))
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")
    except GeminiError as error:
        sys.exit(str(error))
    except (ValueError, KeyError, TypeError, OSError):
        sys.exit("Could not index documents. Check the text files and embedding model.")
    finally:
        if api:
            api.close()


if __name__ == "__main__":
    main()
