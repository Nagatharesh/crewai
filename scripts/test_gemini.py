"""Test that the Gemini API key works through the CrewAI LLM layer.

Reads the key from MEDICREW_GEMINI_API_KEY (falls back to GEMINI_API_KEY),
then runs a trivial CrewAI agent against gemini/gemini-2.5-flash.

Run:
    $env:MEDICREW_GEMINI_API_KEY = "AIza....your_key"
    py scripts/test_gemini.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    try:
        from crewai import Agent, Crew, Process, Task
        from crewai import LLM
    except ImportError:
        print("crewai is not installed. Install it with: pip install crewai")
        return 1

    from app.config import settings

    key = settings.llm_api_key
    if not key:
        print("No Gemini key found. Set MEDICREW_GEMINI_API_KEY or GEMINI_API_KEY and retry.")
        return 1

    print(f"Model: {settings.llm_model}  Provider: {settings.llm_provider}")
    print("Contacting Gemini via CrewAI ...")

    llm = LLM(model=settings.llm_model, temperature=0.1, api_key=key)
    agent = Agent(
        role="Connectivity Tester",
        goal="Echo a fixed confirmation string",
        backstory="You confirm API connectivity for MediSense AI.",
        verbose=False,
        llm=llm,
    )
    task = Task(
        description="Reply with exactly the two words: GEMINI OK. Do not add anything else.",
        expected_output="GEMINI OK",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    out = crew.kickoff()
    text = str(out).strip()
    print("LLM response:", repr(text))

    if "GEMINI OK" in text.upper():
        print("PASS: Gemini API key is valid and CrewAI can use it.")
        return 0
    print("WARN: received a response but it did not match the echo. The key is very likely valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
