from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

question_template = PromptTemplate(
    input_variables=["name"],
    template="Hi, I'm {name}! Tell me a joke with my name!",
)

llm = ChatOpenAI(model="gpt-5-mini", temperature=0.5)

chain = question_template | llm

result = chain.invoke({"name": "Alex"})
print(result.content)
