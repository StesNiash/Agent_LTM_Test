import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.llm import LLM
from src.memory import MemoryStore
from src.agent import Agent


def main():
    llm = LLM()
    memory = MemoryStore()

    if not llm.client.api_key:
        print("OPENROUTER_API_KEY not set. Create a .env file or set the env variable.")
        return

    print(f"Memory store: {memory.count()} existing memories")

    objective = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Objective: ").strip()
    if not objective:
        print("No objective given.")
        return

    agent = Agent(llm, memory)
    result = agent.run(objective)

    print(f"\n{'='*60}")
    print(f"RESULT: {result}")
    print(f"Total memories stored: {memory.count()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
