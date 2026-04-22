from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    template="Hi, I'm {name}! Tell me a joke with my name!",
    input_variables=["name"],
)

text = template.format(name="Alex")
print(text) 