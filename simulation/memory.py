from simulation.base.abstract_memory import abstract_memory
from langchain.schema import BaseMemory, Document, BaseRetriever
from langchain.schema.language_model import BaseLanguageModel
from langchain.vectorstores import FAISS
from langchain.docstore import InMemoryDocstore
from langchain.chat_models import ChatOpenAI
from langchain.utils import mock_now
from simulation.retriever import AvatarRetriver
from openai import OpenAI, APIError, RateLimitError, APITimeoutError
from termcolor import cprint
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional, Tuple
from copy import deepcopy
import simulation.vars as vars
import wandb
import logging
import datetime
import numpy as np
import faiss
import time
import re
import os

# 配置 OpenAI 参数
OPENAI_CONFIG = {
    "api_key": os.getenv("OPENAI_API_KEY", "sk-7fd20eb47cb444c88dd02a7ab04ff423"),
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
}

class CustomOpenAIEmbeddings:
    def __init__(self, client, model="text-embedding-v1", dimensions=1536):
        self.client = client
        self.model = model
        self.dimensions = dimensions

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        chunk_size = 1000
        max_retries = 3
        base_wait_time = 2

        for i in range(0, len(texts), chunk_size):
            chunk = texts[i:i + chunk_size]
            for attempt in range(max_retries):
                try:
                    response = self.client.embeddings.create(
                        input=chunk,
                        model=self.model
                    )
                    embeddings.extend([data.embedding for data in response.data])
                    print(f"Successfully embedded chunk {i//chunk_size + 1}, embeddings length: {len(embeddings)}")
                    break
                except (APITimeoutError, APIError, RateLimitError) as e:
                    print(f"Embedding attempt {attempt + 1} failed for chunk {i//chunk_size + 1}: {str(e)}")
                    if attempt == max_retries - 1:
                        print(f"Failed to embed chunk {i//chunk_size + 1} after {max_retries} attempts")
                        raise
                    wait_time = min(base_wait_time * (2 ** attempt), 32)
                    print(f"Waiting {wait_time}s before retry {attempt + 2}...")
                    time.sleep(wait_time)
                except Exception as e:
                    print(f"Unexpected error in embedding chunk {i//chunk_size + 1}: {str(e)}")
                    raise
            time.sleep(1)  # 添加休眠以避免速率限制
        return embeddings

class AvatarMemory(BaseMemory):
    llm: BaseLanguageModel
    memory_retriever: AvatarRetriver
    reflection_threshold: Optional[float] = None
    importance_weight: float = 0.15
    aggregate_importance: float = 0.0
    reflecting: bool = False
    now_key: str = "now"
    max_tokens_limit: int = 1200
    user_k_tokens: float = 0.0
    use_wandb: bool = False
    client: Any = Field(default=None, exclude=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.client is None:
            self.client = OpenAI(
                api_key=OPENAI_CONFIG["api_key"],
                base_url=OPENAI_CONFIG["base_url"]
            )

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        pass

    @property
    def memory_variables(self) -> List[str]:
        return []

    def clear(self) -> None:
        pass

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, str]:
        return {}

    @staticmethod
    def _parse_list(text: str) -> List[str]:
        lines = re.split(r"\n", text.strip())
        lines = [line for line in lines if line.strip()]
        return [re.sub(r"^\s*\d+\.\s*", "", line).strip() for line in lines]

    def fetch_memories(
        self, observation: str, now: Optional[datetime.datetime] = None
    ) -> List[Document]:
        return self.memory_retriever.get_relevant_documents(observation, now)

    def format_memories_detail(self, relevant_memories: List[Document]) -> str:
        content = []
        for mem in relevant_memories:
            content.append(self._format_memory_detail(mem, prefix="- "))
        return "\n".join([f"{mem}" for mem in content])

    def _format_memory_detail(self, memory: Document, prefix: str = "") -> str:
        created_time = memory.metadata["created_at"].strftime("%B %d, %Y, %I:%M %p")
        return f"{prefix}{memory.page_content.strip()}"

    def format_memories_simple(self, relevant_memories: List[Document]) -> str:
        return "; ".join([f"{mem.page_content}" for mem in relevant_memories])

    def _get_memories_until_limit(self, consumed_tokens: int) -> str:
        result = []
        for doc in self.memory_retriever.memory_stream[::-1]:
            if consumed_tokens >= self.max_tokens_limit:
                break
            consumed_tokens += self.llm.get_num_tokens(doc.page_content)
            if consumed_tokens < self.max_tokens_limit:
                result.append(doc)
        return self.format_memories_simple(result)

    def get_completion(self, prompt, llm="qwen-plus", temperature=0.7):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        max_retries = 3
        base_wait_time = 2
        for retry in range(max_retries):
            try:
                if self.use_wandb:
                    start_time = time.time()
                    if (start_time - vars.global_start_time) // vars.global_interval > vars.global_steps:
                        if vars.lock.acquire(False):
                            vars.global_steps += 1
                            wandb.log(
                                data={
                                    "Real-time Traffic": vars.global_k_tokens - vars.global_last_tokens_record,
                                    "Total Traffic": vars.global_k_tokens,
                                    "Finished Users": vars.global_finished_users,
                                    "Finished Pages": vars.global_finished_pages,
                                    "Error Cast": vars.global_error_cast / 1000
                                },
                                step=vars.global_steps
                            )
                            vars.global_last_tokens_record = vars.global_k_tokens
                            vars.lock.release()

                response = self.client.chat.completions.create(
                    model=llm,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=1000
                )

                print(f"Token count: prompt={response.usage.prompt_tokens}, "
                      f"completion={response.usage.completion_tokens}, "
                      f"total={response.usage.total_tokens}")
                k_tokens = response.usage.total_tokens / 1000
                self.user_k_tokens += k_tokens
                vars.global_k_tokens += k_tokens
                time.sleep(1)  # 添加休眠
                return response.choices[0].message.content

            except Exception as e:
                vars.global_error_cast += 1
                print(f"API call failed on attempt {retry + 1}: {str(e)}")
                if retry == max_retries - 1:
                    raise Exception(f"Failed after {max_retries} retries: {str(e)}")
                wait_time = min(base_wait_time * (2 ** retry), 32)
                time.sleep(wait_time)
        return ""

    def _user_taste_reflection(self, last_k: int = 10) -> List[str]:
        prompt = """
            The user has watched following movie recently:
            <INPUT>\n\n
            Given only the information above, conclude the user's taste of movie using five adjective words, which should be conclusive, descriptive and movie-genre related.
            The output format must be: 
            user's recent taste are: <word1>,<word2>,<word3>,<word4>,<word5>.
            """
        observations = self.memory_retriever.memory_stream[-last_k:]
        observation_str = "\n".join(
            [self._format_memory_detail(o) for o in observations]
        )
        prompt_filled = prompt.replace("<INPUT>", observation_str)
        result = self.get_completion(prompt=prompt_filled, llm="qwen-plus", temperature=0.7)
        print(result)
        return result
    
    def _user_satisfaction_reflection(self, last_k: int = 10) -> List[str]:
        prompt = """
            <INPUT>\n\n
            Given only the information above, describe your feeling of the recommendation result using a sentence. 
            The output format must be:
            [unsatisfied/satisfied] with the recommendation result because [reason].
            """
        observations = "what's your interaction history with each page of recommender?"
        relevant_memories = self.fetch_memories(observations)
        observation_str = self.format_memories_detail(relevant_memories)
        prompt_filled = prompt.replace("<INPUT>", observation_str)
        result = self.get_completion(prompt=prompt_filled, llm="qwen-plus", temperature=0.7)
        print(result)
        return result
    
    def _user_feeling_reflection(self, last_k: int = 10) -> List[str]:
        prompt = """
            user persona: a 22-year-old woman working in a clerical/administrative role. She is intelligent, imaginative, and adventurous. With a passion for movies, Emily has a diverse taste and enjoys a wide range of genres. Her favorite films include "Princess Bride," "Fried Green Tomatoes," "Men in Black," "Cinderella," "Elizabeth," "Star Wars: Episode V - The Empire Strikes Back," "Ghost in the Shell," "Mad Max 2," "Usual Suspects," "My Left Foot," "Last Emperor," "Dangerous Liaisons," "Misérables," "Howards End," and "Spy Who Loved Me." Emily's movie preferences reflect her love for captivating stories, fantasy, action, and historical dramas. She appreciates thought-provoking narratives and enjoys exploring different worlds through cinema.
            3,3,"Sound of Music, The (1965); Star Wars: Episode IV - A New Hope (1977); Fish Called Wanda, A (1988); One Flew Over the Cuckoo's Nest (1975); Silence of the Lambs, The (1991); Dead Poets Society (1989); Goldfinger (1964); To Kill a Mockingbird (1962); Reservoir Dogs (1992); Witness (1985); Steel Magnolias (1989); Godfather: Part II, The (1974); In the Line of Fire (1993); Shawshank Redemption, The (1994); Seven (Se7en) (1995)",Musical; Action|Adventure|Fantasy|Sci-Fi; Comedy; Drama; Drama|Thriller; Drama; Action; Drama; Crime|Thriller; Drama|Romance|Thriller; Drama; Action|Crime|Drama; Action|Thriller; Drama; Crime|Thriller,Male,45-49,clerical/admin,55421,"<Part 1>

            This user has watched following movies recently:
            <INPUT 2>\n\n
            Given only the information above, describe the user's feeling of each of the movie he/she watched recently.
            """
        observations = self.memory_retriever.memory_stream[-last_k:]
        observation_str = "\n".join(
            [self._format_memory_detail(o) for o in observations]
        )
        prompt_filled = prompt.replace("<INPUT 2>", observation_str)
        result = self.get_completion(prompt=prompt_filled, llm="qwen-plus", temperature=0.7)
        print(result)
        return result

    def pause_to_reflect_taste(self, now: Optional[datetime.datetime] = None) -> List[str]:
        taste = self._user_taste_reflection()
        self.add_memory(taste, now=now)
        return 'taste reflected:\n' + taste
    
    def pause_to_reflect_satisfaction(self, now: Optional[datetime.datetime] = None) -> List[str]:
        satisfaction = self._user_satisfaction_reflection()
        self.add_memory(satisfaction, now=now)
        return 'satisfaction reflected:\n' + satisfaction
    
    def pause_to_reflect_feeling(self, now: Optional[datetime.datetime] = None) -> List[str]:
        feeling = self._user_feeling_reflection()
        self.add_memory(feeling, now=now)
        return 'feeling reflected:\n' + feeling

    def add_memory(
        self, memory_content: str, now: Optional[datetime.datetime] = None
    ) -> List[str]:
        importance_score = 1
        self.aggregate_importance += importance_score
        document = Document(
            page_content=memory_content,
            metadata={"importance": importance_score, "created_at": now or datetime.datetime.now()}
        )
        try:
            result = self.memory_retriever.add_documents([document], current_time=now)
        except Exception as e:
            print(f"Failed to add memory: {str(e)}")
            raise
        if (
            self.reflection_threshold is not None
            and self.aggregate_importance > self.reflection_threshold
            and not self.reflecting
        ):
            self.reflecting = True
            self.reflect(now=now)
            self.aggregate_importance = 0.0
            self.reflecting = False
        return result
    
    def update_memory(self, reaction):
        return

    def time_weighting(self):
        raise NotImplementedError
    
    def importance_weighting(self):
        raise NotImplementedError
    
    def reflect(self, now: Optional[datetime.datetime] = None):
        self.pause_to_reflect_satisfaction(now=now)
        return 0