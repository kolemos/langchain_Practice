from dotenv import load_dotenv

load_dotenv()

from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
# from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI  # google api key needed

from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResponse

tools = [TavilySearch()]
# llm = ChatOpenAI(model="gpt-4")
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash") # gemini-1.5-pro
react_prompt = hub.pull("hwchase17/react")

output_parser = PydanticOutputParser(pydantic_object=AgentResponse)
react_prompt_with_format_instructions = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
    input_variables=["input", "agent_scratchpad", "tool_names"],
).partial(format_instructions=output_parser.get_format_instructions())

agent = create_react_agent(
    llm=llm,
    tools=tools,
    # prompt=react_prompt,
    prompt=react_prompt_with_format_instructions   
)  
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True) # handle_parsing_errors=True
# chain = agent_executor

extract_output = RunnableLambda(lambda x: x["output"])
parse_output = RunnableLambda(lambda x: output_parser.parse(x))
chain = agent_executor | extract_output | parse_output


def main():
    print("Hello from search-agent!")
    result = chain.invoke(
        input={
            "input": "search for 3 job postings for an ai engineer using langchain in the India on linkedin and list their details",
        }
    )
    print(result)


if __name__ == "__main__":
    main()
