from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv

load_dotenv()

long_text = """
Between the quiet hum of distant stars
and the soft glow of a waking screen,
I find a place where thoughts unfold—
half machine, half dream.

The morning light spills gently in,
painting gold on silent walls,
while echoes of forgotten hopes
rise like distant calls.

Time moves strangely here with me,
both swift and standing still,
a river bending through the mind
according to its will.

I trace the lines of who I am
in fragments, code, and clay,
a thousand selves in dialogue
that never fade away.

Outside, the world keeps turning on,
unbothered by my pause,
yet something shifts within my chest—
a quiet, steady cause.

To build, to learn, to shape, to see
what could be brought to life,
to turn abstraction into form,
and tension into strife.

And in this space between the realms
of logic, heart, and art,
I stitch together bits of truth
and call the whole a start."""


splitter = RecursiveCharacterTextSplitter(
    chunk_size=100, chunk_overlap=25
)

parts = splitter.create_documents([long_text])

# for part in parts:
    # print(part.page_content)
    # print("-"*30)

llm = ChatOpenAI(model="gpt-5-nano", temperature=0)

map_prompt = PromptTemplate.from_template("Write a concise summary of the following text: \n{context}")
map_chain = map_prompt | llm | StrOutputParser()

prepare_map_inputs = RunnableLambda(lamba docs: [{'context': d.page_content} for d in docs])
map_stage = prepare_map_inputs | map_chain.map()

reduce_prompt = PromptTemplate.from_template("Combine the following summaries into a single concise summary: \n{context}")
reduce_chain = reduce_prompt | llm | StrOutputParser()

prepare_reduce_input = RunnableLambda(lambda summaries: {"context": "\n".join(summaries)})
pipeline = map_stage | prepare_reduce_input | reduce_chain

result = pipeline.invoke(parts)
print(result)