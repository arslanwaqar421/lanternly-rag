"""Interactive chatbot.   Run:  python -m scripts.chat   (add --show-chunks to see retrieval)

Commands:  /sources  toggle showing retrieved chunks
           /reset    clear conversation history
           /quit     exit
"""
import argparse

from rag.pipeline import RAGPipeline


def print_chunks(answer) -> None:
    print(f"\n  Searched: {answer.search_query}")
    print("  Retrieved:")
    for rank, c in enumerate(answer.chunks, start=1):
        preview = " ".join(c.content.split())[:110]
        print(f"   {rank}. ({c.score:.3f}) {c.doc_path}#{c.chunk_index}: {preview}...")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--show-chunks", action="store_true")
    show_chunks = parser.parse_args().show_chunks

    pipeline = RAGPipeline()
    history: list[dict] = []
    print("Lanternly support bot. Ask a question (/sources, /reset, /quit).\n")

    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question == "/quit":
            break
        if question == "/reset":
            history = []
            print("(history cleared)\n")
            continue
        if question == "/sources":
            show_chunks = not show_chunks
            print(f"(show chunks: {show_chunks})\n")
            continue

        answer = pipeline.ask(question, history)
        print(f"\nbot> {answer.text}")
        if show_chunks:
            print_chunks(answer)
        print()

        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": answer.text}]


if __name__ == "__main__":
    main()
