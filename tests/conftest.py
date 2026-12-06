import pytest
from langchain_core.prompts import ChatPromptTemplate


@pytest.fixture
def prompt_value():
    """A filled-in prompt like the one a chain hands to its model step."""
    return ChatPromptTemplate.from_messages([("system", "SYSTEM"), ("human", "HUMAN")]).invoke({})
