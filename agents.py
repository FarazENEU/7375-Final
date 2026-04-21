"""
CrewAI agent definitions.
Three agents, each with a focused role and a strict tool subset.
"""

import os
from dotenv import load_dotenv
from crewai import Agent, LLM

from tools import (
    get_user_history,
    detect_mood,
    recommend_song,
    sequence_playlist,
    evaluate_session,
    update_preferences,
)

load_dotenv()

llm = LLM(
    model="groq/meta-llama/llama-4-scout-17b-16e-instruct",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
)

curator = Agent(
    role="Curator",
    goal="Set genre strategy for the session.",
    backstory="Music curator.",
    tools=[get_user_history, detect_mood],
    llm=llm,
    max_iter=4,
    max_rpm=10,
    allow_delegation=False,
    verbose=False,
)

recommender = Agent(
    role="Recommender",
    goal="Select songs using RL tools.",
    backstory="DJ using bandit and policy models.",
    tools=[recommend_song, sequence_playlist],
    llm=llm,
    max_iter=5,
    max_rpm=10,
    allow_delegation=False,
    verbose=False,
)

analyst = Agent(
    role="Analyst",
    goal="Score session and update preferences.",
    backstory="Behavioral analyst.",
    tools=[evaluate_session, update_preferences],
    llm=llm,
    max_iter=3,
    max_rpm=10,
    allow_delegation=False,
    verbose=False,
)
