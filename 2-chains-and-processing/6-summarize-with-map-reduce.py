from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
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

chain_summarize = load_summarize_chain(llm, chain_type="map_reduce", verbose=True)

result = chain_summarize.invoke({"input_documents": parts})
print(result)