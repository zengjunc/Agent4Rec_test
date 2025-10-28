# from simulation.base.abstract_avatar import abstract_avatar
# from simulation.memory import AvatarMemory, CustomOpenAIEmbeddings
# from termcolor import colored, cprint
# from openai import OpenAI
# import os
# import time
# import datetime
# import re
# import numpy as np
# import faiss
# from langchain.vectorstores import FAISS
# from langchain.docstore import InMemoryDocstore
# from langchain.chat_models import ChatOpenAI
# from simulation.retriever import AvatarRetriver
# import pandas as pd
# import wandb
# import simulation.vars as vars

# # 配置 OpenAI 参数
# OPENAI_CONFIG = {
#     "api_key": os.getenv("OPENAI_API_KEY", "sk-7fd20eb47cb444c88dd02a7ab04ff423"),
#     "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
# }

# class Avatar(abstract_avatar):
#     def __init__(self, args, avatar_id, init_property, init_statistic):
#         super().__init__(args, avatar_id)
#         self.parse_init_property(init_property)
#         self.parse_init_statistic(init_statistic)
#         self.log_file = f"storage/{args.dataset}/{args.modeltype}/{args.simulation_name}/running_logs/{avatar_id}.txt"
#         if os.path.exists(self.log_file):
#             os.remove(self.log_file)
#         self.init_memory()

#     def parse_init_property(self, init_property):
#         self.taste = init_property["taste"].split("| ")
#         self.high_rating = init_property["high_rating"]

#     def parse_init_statistic(self, init_statistic):
#         activity_dict = {
#             1: "An Incredibly Elusive Occasional Viewer, so seldom attracted by movie recommendations that it's almost a legendary event when you do watch a movie. Your movie-watching habits are extraordinarily infrequent. And you will exit the recommender system immediately even if you just feel little unsatisfied.",
#             2: "An Occasional Viewer, seldom attracted by movie recommendations. Only curious about watching movies that strictly align the taste. The movie-watching habits are not very infrequent. And you tend to exit the recommender system if you have a few unsatisfied memories.",
#             3: "A Movie Enthusiast with an insatiable appetite for films, willing to watch nearly every movie recommended to you. Movies are a central part of your life, and movie recommendations are integral to your existence. You are tolerant of recommender system, which means you are not easy to exit recommender system even if you have some unsatisfied memory."
#         }
#         conformity_dict = {
#             1: "A Dedicated Follower who gives ratings heavily relies on movie historical ratings, rarely expressing independent opinions. Usually give ratings that are same as historical ratings.",
#             2: "A Balanced Evaluator who considers both historical ratings and personal preferences when giving ratings to movies. Sometimes give ratings that are different from historical rating.",
#             3: "A Maverick Critic who completely ignores historical ratings and evaluates movies solely based on own taste. Usually give ratings that are a lot different from historical ratings."
#         }
#         diversity_dict = {
#             1: "An Exceedingly Discerning Selective Viewer who watches movies with a level of selectivity that borders on exclusivity. The movie choices are meticulously curated to match personal taste, leaving no room for even a hint of variety.",
#             2: "A Niche Explorer who occasionally explores different genres and mostly sticks to preferred movie types.",
#             3: "A Cinematic Trailblazer, a relentless seeker of the unique and the obscure in the world of movies. The movie choices are so diverse and avant-garde that they defy categorization."
#         }
#         self.conformity_group = init_statistic["conformity"]
#         self.activity_group = init_statistic["activity"]
#         self.diversity_group = init_statistic["diversity"]
#         self.conformity_dsc = conformity_dict[self.conformity_group]
#         self.activity_dsc = activity_dict[self.activity_group]
#         self.diversity_dsc = diversity_dict[self.diversity_group]

#     def init_memory(self):
#         t1 = time.time()
#         def score_normalizer(val: float) -> float:
#             return 1 - 1 / (1 + np.exp(val))
        
#         client = OpenAI(
#             api_key=OPENAI_CONFIG["api_key"],
#             base_url=OPENAI_CONFIG["base_url"]
#         )
        
#         embeddings_model = CustomOpenAIEmbeddings(
#             client=client,
#             model="text-embedding-v1",
#             dimensions=1536
#         )
#         embedding_size = 1536
#         index = faiss.IndexFlatL2(embedding_size)
#         vectorstore = FAISS(embeddings_model.embed_query, index, InMemoryDocstore({}), {}, relevance_score_fn=score_normalizer)

#         LLM = ChatOpenAI(
#             client=client,
#             model_name="qwen-plus",
#             max_tokens=1000,
#             temperature=0.7,
#             request_timeout=30
#         )
#         avatar_retriever = AvatarRetriver(vectorstore=vectorstore, k=5)
#         self.memory = AvatarMemory(
#             memory_retriever=avatar_retriever,
#             llm=LLM,
#             reflection_threshold=3,
#             use_wandb=self.use_wandb,
#             client=client
#         )
#         t2 = time.time()
        
#         cprint(f"Avatar {self.avatar_id} is initialized with memory", color='green', attrs=['bold'])
#         cprint(f"Time cost: {t2-t1}s", color='green', attrs=['bold'])

#     def _reaction(self, messages=None, timeout=30):
#         max_retries = 3
#         base_wait_time = 2
#         for retry in range(max_retries):
#             try:
#                 start_time = time.time()
#                 time_local = time.localtime(start_time)
#                 l_start = time.strftime("%Y-%m-%d %H:%M:%S", time_local)

#                 if self.use_wandb and (start_time - vars.global_start_time) // vars.global_interval > vars.global_steps:
#                     if vars.lock.acquire(False):
#                         try:
#                             vars.global_steps += 1
#                             wandb.log(
#                                 data={
#                                     "Real-time Traffic": vars.global_k_tokens - vars.global_last_tokens_record,
#                                     "Total Traffic": vars.global_k_tokens,
#                                     "Finished Users": vars.global_finished_users,
#                                     "Finished Pages": vars.global_finished_pages,
#                                     "Error Cast": vars.global_error_cast / 1000,
#                                 },
#                                 step=vars.global_steps
#                             )
#                             vars.global_last_tokens_record = vars.global_k_tokens
#                         finally:
#                             vars.lock.release()

#                 from concurrent.futures import ThreadPoolExecutor
#                 with ThreadPoolExecutor(max_workers=1) as executor:
#                     future = executor.submit(
#                         lambda: self.memory.client.chat.completions.create(
#                             model="qwen-plus",
#                             messages=messages,
#                             temperature=0.7,
#                             max_tokens=1000
#                         )
#                     )
#                     completion = future.result(timeout=timeout)
                    
#                     l_end = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time()))
#                     k_tokens = completion.usage.total_tokens / 1000
#                     response = completion.choices[0].message.content
#                     print(f"Avatar {self.avatar_id}: Got response on attempt {retry + 1}")
#                     print(f"User {self.avatar_id} used {k_tokens} tokens from {l_start} to {l_end}")
                    
#                     self.memory.user_k_tokens += k_tokens
#                     vars.global_k_tokens += k_tokens
#                     time.sleep(1)  # 添加休眠以避免速率限制
#                     return response

#             except Exception as e:
#                 vars.global_error_cast += 1
#                 print(f"Avatar {self.avatar_id}: API error on attempt {retry + 1}: {str(e)}")
#                 if retry == max_retries - 1:
#                     raise Exception(f"Failed after {max_retries} retries: {str(e)}")
#                 wait_time = min(base_wait_time * (2 ** retry), 32)
#                 print(f"Avatar {self.avatar_id}: Waiting {wait_time}s before retry {retry + 2}...")
#                 time.sleep(wait_time)
#         return ""

#     def make_next_decision(self, remember=False, current_page=None):
#         observation = "Do you satisfy with current recommendation system and what's your interaction history?"
#         relevant_memories = self.memory.fetch_memories(observation)
#         formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
#         sys_prompt = (
#             "You excel at role-playing. Picture yourself as a user exploring a movie recommendation system. You have the following social traits: "
#             + f"\nYour activity trait is described as: {self.activity_dsc}"
#             + f"\nNow you are in Page {current_page}. You may get tired with the increase of the pages you have browsed. (above 2 pages is a little bit tired, above 4 pages is very tired)"
#             + f"\nRelevant context from your memory:"
#             + f"\n{formated_relevant_memories}"
#         )
#         prompt = (
#             "Firstly, generate an overall feeling based on your memory, in accordance with your activity trait and your satisfaction on recommender system."
#             + "\nIf your overall feeling is positive, write: POSITIVE: [reason]"
#             + "\nIf it's negative, write: NEGATIVE: [reason]"
#             + "\nNext, assess your level of fatigue. You may become tired more easily if you have an inactive activity trait."
#             + "\nNow, decide whether to continue browsing or exit the recommendation system based on your overall feeling, activity trait, and tiredness."
#             + "\nYou will exit the recommender system either you have negative feelings or you are tired, especially if you have a low activity trait."
#             + "\nTo leave, write: [EXIT]; Reason: [brief reason]"
#             + "\nTo continue browsing, write: [NEXT]; Reason: [brief reason]"
#         )
#         messages = [
#             {"role": "system", "content": sys_prompt},
#             {"role": "user", "content": prompt}
#         ]
        
#         self.write_log("\n" + sys_prompt, color="blue")
#         self.write_log("\n" + prompt, color="blue")
#         response = self._reaction(messages)
#         self.write_log("\n" + response, color="white")
#         return response
    
#     def response_to_question(self, question, remember=False):
#         relevant_memories = self.memory.memory_retriever.memory_stream
#         formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
#         sys_prompt = (
#             f"You excel at role-playing. Picture yourself as user {self.avatar_id} who has just finished exploring a movie recommendation system. You have the following social traits:"
#             + f"\nYour activity trait is described as: {self.activity_dsc}"
#             + f"\nYour conformity trait is described as: {self.conformity_dsc}"
#             + f"\nYour diversity trait is described as: {self.diversity_dsc}"
#             + f"\nBeyond that, your movie tastes are: {'; '.join(self.taste).replace('I ','')}. "
#             + "\nThe activity characteristic pertains to the frequency of your movie-watching habits. The conformity characteristic measures the degree to which your ratings are influenced by historical ratings. The diversity characteristic gauges your likelihood of watching movies that may not align with your usual taste."
#         )
#         prompt = (
#             f"Relevant context from user {self.avatar_id}'s memory:\n"
#             f"{formated_relevant_memories}\n"
#             f"Act as user {self.avatar_id}, assume you are having an interview, respond to the following question:\n"
#             f"{question}"
#         )
#         messages = [
#             {"role": "system", "content": sys_prompt},
#             {"role": "user", "content": prompt}
#         ]
        
#         self.write_log("\n" + sys_prompt, color="blue")
#         self.write_log("\n" + prompt, color="blue")
#         response = self._reaction(messages)
#         self.write_log("\n" + response, color="blue")
#         if remember:
#             self.memory.add_memory(
#                 f"I was asked '{question}', and I responded: '{response}'",
#                 now=datetime.datetime.now()
#             )
#         return response
    
#     def reaction_to_forced_items(self, recommended_items_str):
#         sys_prompt = (
#             "Assume you are a user browsing movie recommendation system who has the following characteristics: "
#             + f"\nYour movie tastes are: {'; '.join(self.taste).replace('I ','')}. "
#         )
#         prompt = (
#             "##recommended list## \n"
#             + recommended_items_str
#             + "\nPlease choose movies in the ##recommended list## that you want to watch and explain why. After watching the movie, evaluate each movie based on your characteristics, taste and historical ratings to give a rating from 1 to 5."
#             + "\nYou only watch movies which align with your taste."
#             + "\nUse this format: MOVIE: [movie name]; WATCH: [yes or no]; REASON: [brief reason]"
#             + "\nYou must judge all the movies. If you don't want to watch a movie, use WATCH: no; REASON: [brief reason]"
#             + "\nEach response should be on one line. Do not include any additional information or explanations and stay grounded in reality."
#         )
#         messages = [
#             {"role": "system", "content": sys_prompt},
#             {"role": "user", "content": prompt}
#         ]
#         reaction = self._reaction(messages, timeout=60)
#         return reaction
    
#     def reaction_to_recommended_items(self, recommended_items_str, current_page):
#         try:
#             high_rating = self.high_rating.replace('You are','')
#         except:
#             high_rating = ''
        
#         sys_prompt = (
#             "You excel at role-playing. Picture yourself as a user exploring a movie recommendation system. You have the following social traits:"
#             + f"\nYour activity trait is described as: {self.activity_dsc}"
#             + f"\nYour conformity trait is described as: {self.conformity_dsc}"
#             + f"\nYour diversity trait is described as: {self.diversity_dsc}"
#             + f"\nBeyond that, your movie tastes are: {'; '.join(self.taste).replace('I ','')}. "
#             + f"\nAnd your rating tendency is {high_rating}"
#             + "\nThe activity characteristic pertains to the frequency of your movie-watching habits. The conformity characteristic measures the degree to which your ratings are influenced by historical ratings. The diversity characteristic gauges your likelihood of watching movies that may not align with your usual taste."
#         )
#         if self.memory.memory_retriever.memory_stream:
#             observation = "What movies have you watched on the previous pages of the current recommender system?"
#             relevant_memories = self.memory.fetch_memories(observation)
#             formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
#             sys_prompt += f"\nRelevant context from your memory:{formated_relevant_memories}"

#         prompt = (
#             "#### Recommended List #### \n"
#             + f"PAGE {current_page}\n"
#             + recommended_items_str
#             + "\nPlease respond to all the movies in the ## Recommended List ## and provide explanations."
#             + "\nFirstly, determine which movies align with your taste and which do not, and provide reasons. You must respond to all the recommended movies using this format:"
#             + "\nMOVIE: [movie name]; ALIGN: [yes or no]; REASON: [brief reason]"
#             + "\nSecondly, among the movies that align with your tastes, decide the number of movies you want to watch based on your activity and diversity traits. Use this format:"
#             + "\nNUM: [number of movie you choose to watch]; WATCH: [all movie name you choose to watch]; REASON: [brief reason];"
#             + "\nThirdly, assume it's your first time watching the movies you've chosen, and rate them on a scale of 1-5 to reflect different degrees of liking, considering your feeling and conformity trait. Use this format:"
#             + "\n MOVIE:[movie you choose to watch]; RATING: [integer between 1-5]; FEELING: [aftermath sentence]; "
#             + "\n Do not include any additional information or explanations and stay grounded."
#         )
#         messages = [
#             {"role": "system", "content": sys_prompt},
#             {"role": "user", "content": prompt}
#         ]
        
#         self.write_log("\n" + sys_prompt, color="blue")
#         self.write_log("\n" + prompt, color="blue")
#         reaction = self._reaction(messages, timeout=60)
#         self.write_log("\n" + reaction, color="yellow")

#         pattern1 = re.compile(r'MOVIE: (.+?); RATING: (\d+); FEELING: (.*)')
#         match1 = pattern1.findall(reaction)
#         pattern2 = re.compile(r'MOVIE: (.+?); ALIGN: (.+?); REASON: (.*)')
#         match2 = pattern2.findall(reaction)
#         all_movies = ", ".join([movie_title.strip(';') for movie_title, align, reason in match2])
#         watched_movies = [movie_title.strip(';') for movie_title, rating, feeling in match1]
#         watched_movies_ratings = [rating.strip(';') for movie_title, rating, feeling in match1]
#         like_movies = [movie_title.strip(';') for movie_title, rating, feeling in match1 if int(rating.strip(';')) == 5]
#         dislike_movies = [movie_title.strip(';') for movie_title, rating, feeling in match1 if int(rating.strip(';')) < 4]
#         dislike_movies.extend([movie_title.strip(';') for movie_title, align, reason in match2 if align.strip(';').lower() == 'no'])
#         self.memory.add_memory(
#             f"The recommender recommended the following movies to me on page {current_page}: {all_movies}, "
#             f"among them, I watched {watched_movies} and rate them {watched_movies_ratings} respectively. "
#             f"I dislike the rest movies: {dislike_movies}.",
#             now=datetime.datetime.now()
#         )

#         next_decision = self.make_next_decision(current_page=current_page)
#         if '[EXIT]' in next_decision or '[exit]' in next_decision:
#             self.exit_flag = True
#             self.memory.add_memory(
#                 f"After browsing {current_page} pages, I decided to leave the recommendation system.",
#                 now=datetime.datetime.now()
#             )
#         else:
#             self.memory.add_memory(
#                 f"Turn to page {current_page+1} of the recommendation.",
#                 now=datetime.datetime.now()
#             )
#         return reaction

#     def write_log(self, log, color=None, attrs=None, print=False):
#         with open(self.log_file, 'a') as f:
#             f.write(log + '\n')
#             f.flush()
#         if print:
#             cprint(log, color=color, attrs=attrs)

# from simulation.base.abstract_avatar import abstract_avatar
# from simulation.memory import AvatarMemory, CustomOpenAIEmbeddings
# from termcolor import colored, cprint
# from openai import OpenAI
# import os
# import time
# import datetime
# import re
# import numpy as np
# import faiss
# from langchain.vectorstores import FAISS
# from langchain.docstore import InMemoryDocstore
# from langchain.chat_models import ChatOpenAI
# from simulation.retriever import AvatarRetriver
# import pandas as pd
# import wandb
# import simulation.vars as vars

# # 配置 OpenAI 参数
# OPENAI_CONFIG = {
#     "api_key": os.getenv("OPENAI_API_KEY", "sk-7fd20eb47cb444c88dd02a7ab04ff423"),
#     "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
# }

# class Avatar(abstract_avatar):
#     def __init__(self, args, avatar_id, init_property, init_statistic):
#         super().__init__(args, avatar_id)
#         self.parse_init_property(init_property)
#         self.parse_init_statistic(init_statistic)
#         self.log_file = f"storage/{args.dataset}/{args.modeltype}/{args.simulation_name}/running_logs/{avatar_id}.txt"
#         if os.path.exists(self.log_file):
#             os.remove(self.log_file)
#         self.init_memory()

#     def parse_init_property(self, init_property):
#         self.taste = init_property["taste"].split("| ")
#         self.high_rating = init_property["high_rating"]

#     def parse_init_statistic(self, init_statistic):
#         activity_dict = {
#             1: "An Incredibly Selective Shopper, so rarely attracted by product recommendations that it's almost a legendary event when you make a purchase. Your shopping habits are extraordinarily infrequent, and you will exit the recommender system immediately if you feel slightly unsatisfied.",
#             2: "An Occasional Shopper, seldom attracted by product recommendations. Only curious about purchasing products that strictly align with your taste. Your shopping habits are not very frequent, and you tend to exit the recommender system if you have a few unsatisfied experiences.",
#             3: "A Shopping Enthusiast with an insatiable appetite for products, willing to consider nearly every product recommended to you. Shopping is a central part of your life, and product recommendations are integral to your experience. You are tolerant of the recommender system, meaning you are not likely to exit even if you have some unsatisfied experiences."
#         }
#         conformity_dict = {
#             1: "A Dedicated Follower who gives ratings heavily based on product historical ratings, rarely expressing independent opinions. Usually gives ratings that align with historical ratings.",
#             2: "A Balanced Evaluator who considers both historical ratings and personal preferences when rating products. Sometimes gives ratings that differ from historical ratings.",
#             3: "A Maverick Critic who completely ignores historical ratings and evaluates products solely based on personal taste. Usually gives ratings that differ significantly from historical ratings."
#         }
#         diversity_dict = {
#             1: "An Exceedingly Discerning Selective Shopper who chooses products with a level of selectivity that borders on exclusivity. Your product choices are meticulously curated to match your taste, leaving little room for variety.",
#             2: "A Niche Explorer who occasionally explores different product categories but mostly sticks to preferred types.",
#             3: "A Trendsetting Shopper, a relentless seeker of unique and diverse products. Your product choices are so varied and innovative that they defy categorization."
#         }
#         self.conformity_group = init_statistic["conformity"]
#         self.activity_group = init_statistic["activity"]
#         self.diversity_group = init_statistic["diversity"]
#         self.conformity_dsc = conformity_dict[self.conformity_group]
#         self.activity_dsc = activity_dict[self.activity_group]
#         self.diversity_dsc = diversity_dict[self.diversity_group]

#     def init_memory(self):
#         t1 = time.time()
#         def score_normalizer(val: float) -> float:
#             return 1 - 1 / (1 + np.exp(val))
        
#         client = OpenAI(
#             api_key=OPENAI_CONFIG["api_key"],
#             base_url=OPENAI_CONFIG["base_url"]
#         )
        
#         embeddings_model = CustomOpenAIEmbeddings(
#             client=client,
#             model="text-embedding-v1",
#             dimensions=1536
#         )
#         embedding_size = 1536
#         index = faiss.IndexFlatL2(embedding_size)
#         vectorstore = FAISS(embeddings_model.embed_query, index, InMemoryDocstore({}), {}, relevance_score_fn=score_normalizer)

#         LLM = ChatOpenAI(
#             client=client,
#             model_name="qwen-plus",
#             max_tokens=1000,
#             temperature=0.7,
#             request_timeout=30
#         )
#         avatar_retriever = AvatarRetriver(vectorstore=vectorstore, k=5)
#         self.memory = AvatarMemory(
#             memory_retriever=avatar_retriever,
#             llm=LLM,
#             reflection_threshold=3,
#             use_wandb=self.use_wandb,
#             client=client
#         )
#         t2 = time.time()
        
#         cprint(f"Avatar {self.avatar_id} is initialized with memory", color='green', attrs=['bold'])
#         cprint(f"Time cost: {t2-t1}s", color='green', attrs=['bold'])

#     def _reaction(self, messages=None, timeout=30):
#         max_retries = 3
#         base_wait_time = 2
#         for retry in range(max_retries):
#             try:
#                 start_time = time.time()
#                 time_local = time.localtime(start_time)
#                 l_start = time.strftime("%Y-%m-%d %H:%M:%S", time_local)

#                 if self.use_wandb and (start_time - vars.global_start_time) // vars.global_interval > vars.global_steps:
#                     if vars.lock.acquire(False):
#                         try:
#                             vars.global_steps += 1
#                             wandb.log(
#                                 data={
#                                     "Real-time Traffic": vars.global_k_tokens - vars.global_last_tokens_record,
#                                     "Total Traffic": vars.global_k_tokens,
#                                     "Finished Users": vars.global_finished_users,
#                                     "Finished Pages": vars.global_finished_pages,
#                                     "Error Cast": vars.global_error_cast / 1000,
#                                 },
#                                 step=vars.global_steps
#                             )
#                             vars.global_last_tokens_record = vars.global_k_tokens
#                         finally:
#                             vars.lock.release()

#                 from concurrent.futures import ThreadPoolExecutor
#                 with ThreadPoolExecutor(max_workers=1) as executor:
#                     future = executor.submit(
#                         lambda: self.memory.client.chat.completions.create(
#                             model="qwen-plus",
#                             messages=messages,
#                             temperature=0.7,
#                             max_tokens=1000
#                         )
#                     )
#                     completion = future.result(timeout=timeout)
                    
#                     l_end = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time()))
#                     k_tokens = completion.usage.total_tokens / 1000
#                     response = completion.choices[0].message.content
#                     print(f"Avatar {self.avatar_id}: Got response on attempt {retry + 1}")
#                     print(f"User {self.avatar_id} used {k_tokens} tokens from {l_start} to {l_end}")
                    
#                     self.memory.user_k_tokens += k_tokens
#                     vars.global_k_tokens += k_tokens
#                     time.sleep(1)  # 添加休眠以避免速率限制
#                     return response

#             except Exception as e:
#                 vars.global_error_cast += 1
#                 print(f"Avatar {self.avatar_id}: API error on attempt {retry + 1}: {str(e)}")
#                 if retry == max_retries - 1:
#                     raise Exception(f"Failed after {max_retries} retries: {str(e)}")
#                 wait_time = min(base_wait_time * (2 ** retry), 32)
#                 print(f"Avatar {self.avatar_id}: Waiting {wait_time}s before retry {retry + 2}...")
#                 time.sleep(wait_time)
#         return ""

#     def make_next_decision(self, remember=False, current_page=None):
#         observation = "Are you satisfied with the current product recommendation system and what's your interaction history?"
#         relevant_memories = self.memory.fetch_memories(observation)
#         formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
#         sys_prompt = (
#             "You excel at role-playing. Picture yourself as a user exploring a product recommendation system. You have the following shopping traits: "
#             + f"\nYour activity trait is described as: {self.activity_dsc}"
#             + f"\nNow you are on Page {current_page}. You may get tired with the increase of the pages you have browsed. (above 2 pages is a little bit tired, above 4 pages is very tired)"
#             + f"\nRelevant context from your memory:"
#             + f"\n{formated_relevant_memories}"
#         )
#         prompt = (
#             "Firstly, generate an overall feeling based on your memory, in accordance with your activity trait and your satisfaction with the product recommender system."
#             + "\nIf your overall feeling is positive, write: POSITIVE: [reason]"
#             + "\nIf it's negative, write: NEGATIVE: [reason]"
#             + "\nNext, assess your level of fatigue. You may become tired more easily if you have an inactive shopping trait."
#             + "\nNow, decide whether to continue browsing or exit the product recommendation system based on your overall feeling, activity trait, and tiredness."
#             + "\nYou will exit the recommender system if you have negative feelings or are tired, especially if you have a low activity trait."
#             + "\nTo leave, write: [EXIT]; Reason: [brief reason]"
#             + "\nTo continue browsing, write: [NEXT]; Reason: [brief reason]"
#         )
#         messages = [
#             {"role": "system", "content": sys_prompt},
#             {"role": "user", "content": prompt}
#         ]
        
#         self.write_log("\n" + sys_prompt, color="blue")
#         self.write_log("\n" + prompt, color="blue")
#         response = self._reaction(messages)
#         self.write_log("\n" + response, color="white")
#         return response
    
#     def response_to_question(self, question, remember=False):
#         relevant_memories = self.memory.memory_retriever.memory_stream
#         formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
#         sys_prompt = (
#             f"You excel at role-playing. Picture yourself as user {self.avatar_id} who has just finished exploring a product recommendation system. You have the following shopping traits:"
#             + f"\nYour activity trait is described as: {self.activity_dsc}"
#             + f"\nYour conformity trait is described as: {self.conformity_dsc}"
#             + f"\nYour diversity trait is described as: {self.diversity_dsc}"
#             + f"\nBeyond that, your product preferences are: {'; '.join(self.taste).replace('I ','')}. "
#             + "\nThe activity characteristic pertains to the frequency of your shopping habits. The conformity characteristic measures the degree to which your ratings are influenced by historical product ratings. The diversity characteristic gauges your likelihood of purchasing products that may not align with your usual preferences."
#         )
#         prompt = (
#             f"Relevant context from user {self.avatar_id}'s memory:\n"
#             f"{formated_relevant_memories}\n"
#             f"Act as user {self.avatar_id}, assume you are having an interview, respond to the following question about the product recommendation system:\n"
#             f"{question}"
#         )
#         messages = [
#             {"role": "system", "content": sys_prompt},
#             {"role": "user", "content": prompt}
#         ]
        
#         self.write_log("\n" + sys_prompt, color="blue")
#         self.write_log("\n" + prompt, color="blue")
#         response = self._reaction(messages)
#         self.write_log("\n" + response, color="blue")
#         if remember:
#             self.memory.add_memory(
#                 f"I was asked '{question}', and I responded: '{response}'",
#                 now=datetime.datetime.now()
#             )
#         return response
    
#     def reaction_to_forced_items(self, recommended_items_str):
#         sys_prompt = (
#             "Assume you are a user browsing a product recommendation system with the following characteristics: "
#             + f"\nYour product preferences are: {'; '.join(self.taste).replace('I ','')}. "
#         )
#         prompt = (
#             "##recommended list## \n"
#             + recommended_items_str
#             + "\nPlease choose products in the ##recommended list## that you want to purchase and explain why. After purchasing the product, evaluate each product based on your characteristics, preferences, and historical ratings to give a satisfaction rating from 1 to 5."
#             + "\nYou only purchase products that align with your preferences."
#             + "\nUse this format: PRODUCT: [product name]; BUY: [yes or no]; REASON: [brief reason]"
#             + "\nYou must judge all the products. If you don't want to purchase a product, use BUY: no; REASON: [brief reason]"
#             + "\nEach response should be on one line. Do not include any additional information or explanations and stay grounded in reality."
#         )
#         messages = [
#             {"role": "system", "content": sys_prompt},
#             {"role": "user", "content": prompt}
#         ]
#         reaction = self._reaction(messages, timeout=60)
#         return reaction
    
#     def reaction_to_recommended_items(self, recommended_items_str, current_page):
#         try:
#             high_rating = self.high_rating.replace('You are','')
#         except:
#             high_rating = ''
        
#         sys_prompt = (
#             "You excel at role-playing. Picture yourself as a user exploring a product recommendation system. You have the following shopping traits:"
#             + f"\nYour activity trait is described as: {self.activity_dsc}"
#             + f"\nYour conformity trait is described as: {self.conformity_dsc}"
#             + f"\nYour diversity trait is described as: {self.diversity_dsc}"
#             + f"\nBeyond that, your product preferences are: {'; '.join(self.taste).replace('I ','')}. "
#             + f"\nAnd your satisfaction rating tendency is {high_rating}"
#             + "\nThe activity characteristic pertains to the frequency of your shopping habits. The conformity characteristic measures the degree to which your ratings are influenced by historical product ratings. The diversity characteristic gauges your likelihood of purchasing products that may not align with your usual preferences."
#         )
#         if self.memory.memory_retriever.memory_stream:
#             observation = "What products have you purchased on the previous pages of the current recommender system?"
#             relevant_memories = self.memory.fetch_memories(observation)
#             formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
#             sys_prompt += f"\nRelevant context from your memory:{formated_relevant_memories}"

#         prompt = (
#             "#### Recommended List #### \n"
#             + f"PAGE {current_page}\n"
#             + recommended_items_str
#             + "\nPlease respond to all the products in the ## Recommended List ## and provide explanations."
#             + "\nFirstly, determine which products align with your preferences and which do not, and provide reasons. You must respond to all the recommended products using this format:"
#             + "\nPRODUCT: [product name]; ALIGN: [yes or no]; REASON: [brief reason]"
#             + "\nSecondly, among the products that align with your preferences, decide the number of products you want to purchase based on your activity and diversity traits. Use this format:"
#             + "\nNUM: [number of products you choose to purchase]; BUY: [all product names you choose to purchase]; REASON: [brief reason];"
#             + "\nThirdly, assume it's your first time purchasing the products you've chosen, and rate them on a scale of 1-5 to reflect different degrees of satisfaction, considering your feeling and conformity trait. Use this format:"
#             + "\n PRODUCT:[product you choose to purchase]; RATING: [integer between 1-5]; FEELING: [aftermath sentence]; "
#             + "\n Do not include any additional information or explanations and stay grounded."
#         )
#         messages = [
#             {"role": "system", "content": sys_prompt},
#             {"role": "user", "content": prompt}
#         ]
        
#         self.write_log("\n" + sys_prompt, color="blue")
#         self.write_log("\n" + prompt, color="blue")
#         reaction = self._reaction(messages, timeout=60)
#         self.write_log("\n" + reaction, color="yellow")

#         pattern1 = re.compile(r'PRODUCT: (.+?); RATING: (\d+); FEELING: (.*)')
#         match1 = pattern1.findall(reaction)
#         pattern2 = re.compile(r'PRODUCT: (.+?); ALIGN: (.+?); REASON: (.*)')
#         match2 = pattern2.findall(reaction)
#         all_products = ", ".join([product_title.strip(';') for product_title, align, reason in match2])
#         purchased_products = [product_title.strip(';') for product_title, rating, feeling in match1]
#         purchased_products_ratings = [rating.strip(';') for product_title, rating, feeling in match1]
#         like_products = [product_title.strip(';') for product_title, rating, feeling in match1 if int(rating.strip(';')) == 5]
#         dislike_products = [product_title.strip(';') for product_title, rating, feeling in match1 if int(rating.strip(';')) < 4]
#         dislike_products.extend([product_title.strip(';') for product_title, align, reason in match2 if align.strip(';').lower() == 'no'])
#         self.memory.add_memory(
#             f"The recommender recommended the following products to me on page {current_page}: {all_products}, "
#             f"among them, I purchased {purchased_products} and rated them {purchased_products_ratings} respectively. "
#             f"I disliked the rest products: {dislike_products}.",
#             now=datetime.datetime.now()
#         )

#         next_decision = self.make_next_decision(current_page=current_page)
#         if '[EXIT]' in next_decision or '[exit]' in next_decision:
#             self.exit_flag = True
#             self.memory.add_memory(
#                 f"After browsing {current_page} pages, I decided to leave the product recommendation system.",
#                 now=datetime.datetime.now()
#             )
#         else:
#             self.memory.add_memory(
#                 f"Turn to page {current_page+1} of the product recommendation.",
#                 now=datetime.datetime.now()
#             )
#         return reaction

#     def write_log(self, log, color=None, attrs=None, print=False):
#         with open(self.log_file, 'a') as f:
#             f.write(log + '\n')
#             f.flush()
#         if print:
#             cprint(log, color=color, attrs=attrs)

from simulation.base.abstract_avatar import abstract_avatar
from simulation.memory import AvatarMemory, CustomOpenAIEmbeddings
from termcolor import colored, cprint
from openai import OpenAI
import os
import time
import datetime
import re
import numpy as np
import faiss
from langchain.vectorstores import FAISS
from langchain.docstore import InMemoryDocstore
from langchain.chat_models import ChatOpenAI
from simulation.retriever import AvatarRetriver
import pandas as pd
import wandb
import simulation.vars as vars

# 配置 OpenAI 参数
OPENAI_CONFIG = {
    "api_key": os.getenv("OPENAI_API_KEY", "sk-7fd20eb47cb444c88dd02a7ab04ff423"),
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1"
}

class Avatar(abstract_avatar):
    def __init__(self, args, avatar_id, init_property, init_statistic):
        super().__init__(args, avatar_id)
        self.parse_init_property(init_property)
        self.parse_init_statistic(init_statistic)
        self.log_file = f"storage/{args.dataset}/{args.modeltype}/{args.simulation_name}/running_logs/{avatar_id}.txt"
        if os.path.exists(self.log_file):
            os.remove(self.log_file)
        self.init_memory()

    def parse_init_property(self, init_property):
        self.taste = init_property["taste"].split("| ")
        self.high_rating = init_property["high_rating"]

    def parse_init_statistic(self, init_statistic):
        activity_dict = {
            1: "An Incredibly Selective Shopper, so rarely attracted by product recommendations that it's almost a legendary event when you make a purchase. Your shopping habits are extraordinarily infrequent, and you will exit the recommender system immediately if you feel slightly unsatisfied. Your shopping habits are not very frequent, and you tend to exit the recommender system if you have a few unsatisfied experiences.",
            2: "An Occasional Shopper, seldom attracted by product recommendations. Only curious about purchasing products that strictly align with your taste. Your shopping habits are not very frequent, and you tend to exit the recommender system if you have a few unsatisfied experiences.",
            3: "A Shopping Enthusiast with an insatiable appetite for products, willing to consider nearly every product recommended to you. Shopping is a central part of your life, and product recommendations are integral to your experience. You are tolerant of the recommender system, meaning you are not likely to exit even if you have some unsatisfied experiences."
        }
        conformity_dict = {
            1: "A Dedicated Follower who gives ratings heavily based on product historical ratings, rarely expressing independent opinions. Your ratings are usually aligned with historical ratings.",
            2: "A Balanced Evaluator who considers both historical ratings and personal preferences when rating products. Sometimes gives ratings that differ from historical ratings.",
            3: "A Maverick Critic who completely ignores historical ratings and evaluates products solely based on personal taste. Usually gives ratings that differ significantly from historical ratings."
        }
        diversity_dict = {
            1: "An Exceedingly Discerning Selective Shopper who chooses products with a level of selectivity that borders on exclusivity. Your product choices are meticulously curated to match your taste, leaving little room for variety.",
            2: "A Niche Explorer who occasionally explores different product categories but mostly sticks to preferred types.",
            3: "A Trendsetting Shopper, a relentless seeker of unique and diverse products. Your product choices are so varied and innovative that they defy categorization."
        }
        self.conformity_group = init_statistic["conformity"]
        self.activity_group = init_statistic["activity"]
        self.diversity_group = init_statistic["diversity"]
        self.conformity_dsc = conformity_dict[self.conformity_group]
        self.activity_dsc = activity_dict[self.activity_group]
        self.diversity_dsc = diversity_dict[self.diversity_group]

    def init_memory(self):
        t1 = time.time()
        def score_normalizer(val: float) -> float:
            return 1 - 1 / (1 + np.exp(val))
        
        client = OpenAI(
            api_key=OPENAI_CONFIG["api_key"],
            base_url=OPENAI_CONFIG["base_url"]
        )
        
        embeddings_model = CustomOpenAIEmbeddings(
            client=client,
            model="text-embedding-v1",
            dimensions=1536
        )
        embedding_size = 1536
        index = faiss.IndexFlatL2(embedding_size)
        vectorstore = FAISS(embeddings_model.embed_query, index, InMemoryDocstore({}), {}, relevance_score_fn=score_normalizer)

        LLM = ChatOpenAI(
            client=client,
            model_name="qwen-plus",
            max_tokens=1000,
            temperature=0.3,  # 降低 temperature 以提高一致性
            request_timeout=30
        )
        avatar_retriever = AvatarRetriver(vectorstore=vectorstore, k=5)
        self.memory = AvatarMemory(
            memory_retriever=avatar_retriever,
            llm=LLM,
            reflection_threshold=3,
            use_wandb=self.use_wandb,
            client=client
        )
        t2 = time.time()
        
        cprint(f"Avatar {self.avatar_id} is initialized with memory", color='green', attrs=['bold'])
        cprint(f"Time cost: {t2-t1}s", color='green', attrs=['bold'])

    def _reaction(self, messages=None, timeout=30):
        max_retries = 3
        base_wait_time = 2
        for retry in range(max_retries):
            try:
                start_time = time.time()
                time_local = time.localtime(start_time)
                l_start = time.strftime("%Y-%m-%d %H:%M:%S", time_local)

                if self.use_wandb and (start_time - vars.global_start_time) // vars.global_interval > vars.global_steps:
                    if vars.lock.acquire(False):
                        try:
                            vars.global_steps += 1
                            wandb.log(
                                data={
                                    "Real-time Traffic": vars.global_k_tokens - vars.global_last_tokens_record,
                                    "Total Traffic": vars.global_k_tokens,
                                    "Finished Users": vars.global_finished_users,
                                    "Finished Pages": vars.global_finished_pages,
                                    "Error Cast": vars.global_error_cast / 1000,
                                },
                                step=vars.global_steps
                            )
                            vars.global_last_tokens_record = vars.global_k_tokens
                        finally:
                            vars.lock.release()

                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        lambda: self.memory.client.chat.completions.create(
                            model="qwen-plus",
                            messages=messages,
                            temperature=0.3,  # 降低 temperature 以提高一致性
                            max_tokens=1000
                        )
                    )
                    completion = future.result(timeout=timeout)
                    
                    l_end = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time()))
                    k_tokens = completion.usage.total_tokens / 1000
                    response = completion.choices[0].message.content
                    print(f"Avatar {self.avatar_id}: Got response on attempt {retry + 1}")
                    print(f"User {self.avatar_id} used {k_tokens} tokens from {l_start} to {l_end}")
                    
                    self.memory.user_k_tokens += k_tokens
                    vars.global_k_tokens += k_tokens
                    time.sleep(1)  # 添加休眠以避免速率限制
                    return response

            except Exception as e:
                vars.global_error_cast += 1
                print(f"Avatar {self.avatar_id}: API error on attempt {retry + 1}: {str(e)}")
                if retry == max_retries - 1:
                    raise Exception(f"Failed after {max_retries} retries: {str(e)}")
                wait_time = min(base_wait_time * (2 ** retry), 32)
                print(f"Avatar {self.avatar_id}: Waiting {wait_time}s before retry {retry + 2}...")
                time.sleep(wait_time)
        return ""

    def make_next_decision(self, current_page=None):
        observation = "Are you satisfied with the current product recommendation system and what's your interaction history?"
        relevant_memories = self.memory.fetch_memories(observation)
        formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
        sys_prompt = (
            f"You excel at role-playing. Picture yourself as a user exploring a product recommendation system. You have the following shopping traits: "
            + f"\nYour activity trait is described as: {self.activity_dsc}"
            + f"\nNow you are on Page {current_page}. You may get tired with the increase of the pages you have browsed. (above 2 pages is a little bit tired, above 4 pages is very tired)"
            + f"\nRelevant context from your memory:\n{formated_relevant_memories}"
            + "\nNote: You previously expressed dissatisfaction and decided to exit if recommendations were not aligned with your preferences."
        )
        prompt = (
            "Firstly, generate an overall feeling based on your memory, in accordance with your activity trait and your satisfaction with the product recommender system."
            + "\nIf your overall feeling is positive, write: POSITIVE: [reason]"
            + "\nIf it's negative, write: NEGATIVE: [reason]"
            + "\nNext, assess your level of fatigue. You may become tired more easily if you have an inactive shopping trait."
            + "\nNow, decide whether to continue browsing or exit the product recommendation system based on your overall feeling, activity trait, and tiredness."
            + "\nYou will exit the recommender system if you have negative feelings or are tired, especially if you have previously decided to exit or expressed dissatisfaction."
            + "\nTo leave, write: [EXIT]; Reason: [brief reason]"
            + "\nTo continue browsing, write: [NEXT]; Reason: [brief reason]"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt}
        ]
        
        self.write_log("\n" + sys_prompt, color="blue")
        self.write_log("\n" + prompt, color="blue")
        response = self._reaction(messages)  # 修正：使用 _reaction 而非 helper_load_train
        self.write_log("\n" + response, color="white")
        return response

    def response_to_question(self, question, remember=False):
        relevant_memories = self.memory.memory_retriever.memory_stream
        formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
        sys_prompt = (
            f"You excel at role-playing. Picture yourself as user {self.avatar_id} who has just finished exploring a product recommendation system. You have the following shopping traits:"
            + f"\nYour activity trait is described as: {self.activity_dsc}"
            + f"\nYour conformity trait is described as: {self.conformity_dsc}"
            + f"\nYour diversity trait is described as: {self.diversity_dsc}"
            + f"\nBeyond that, your product preferences are: {'; '.join(self.taste).replace('I ','')}. "
            + "\nThe activity characteristic pertains to the frequency of your shopping habits. The conformity characteristic measures the degree to which your ratings are influenced by historical product ratings. The diversity characteristic gauges your likelihood of purchasing products that may not align with your usual preferences."
        )
        prompt = (
            f"Relevant context from user {self.avatar_id}'s memory:\n"
            f"{formated_relevant_memories}\n"
            f"Act as user {self.avatar_id}, assume you are having an interview, respond to the following question about the product recommendation system:\n"
            f"{question}"
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt}
        ]
        
        self.write_log("\n" + sys_prompt, color="blue")
        self.write_log("\n" + prompt, color="blue")
        response = self._reaction(messages)
        self.write_log("\n" + response, color="blue")
        if remember:
            self.memory.add_memory(
                f"I was asked '{question}', and I responded: '{response}'",
                now=datetime.datetime.now()
            )
        return response
    
    def reaction_to_forced_items(self, recommended_items_str):
        sys_prompt = (
            "Assume you are a user browsing a product recommendation system with the following characteristics: "
            + f"\nYour product preferences are: {'; '.join(self.taste).replace('I ','')}. "
        )
        prompt = (
            "##recommended list## \n"
            + recommended_items_str
            + "\nPlease choose products in the ##recommended list## that you want to purchase and explain why. After purchasing the product, evaluate each product based on your characteristics, preferences, and historical ratings to give a satisfaction rating from 1 to 5."
            + "\nYou only purchase products that align with your preferences."
            + "\nUse this format: PRODUCT: [product name]; BUY: [yes or no]; REASON: [brief reason]"
            + "\nYou must judge all the products. If you don't want to purchase a product, use BUY: no; REASON: [brief reason]"
            + "\nEach response should be on one line. Do not include any additional information or explanations and stay grounded in reality."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt}
        ]
        reaction = self._reaction(messages, timeout=60)
        return reaction

    def reaction_to_recommended_items(self, recommended_items_str, current_page):
        try:
            high_rating = self.high_rating.replace('You are','')
        except:
            high_rating = ''
        
        sys_prompt = (
            "You excel at role-playing. Picture yourself as a user exploring a product recommendation system. You have the following shopping traits:"
            + f"\nYour activity trait is described as: {self.activity_dsc}"
            + f"\nYour conformity trait is described as: {self.conformity_dsc}"
            + f"\nYour diversity trait is described as: {self.diversity_dsc}"
            + f"\nBeyond that, your product preferences are: {'; '.join(self.taste).replace('I ','')}. "
            + f"\nAnd your satisfaction rating tendency is {high_rating}"
            + "\nThe activity characteristic pertains to the frequency of your shopping habits. The conformity characteristic measures the degree to which your ratings are influenced by historical product ratings. The diversity characteristic gauges your likelihood of purchasing products that may not align with your usual preferences."
        )
        if self.memory.memory_retriever.memory_stream:
            observation = "What products have you purchased on the previous pages of the current recommender system?"
            relevant_memories = self.memory.fetch_memories(observation)
            formated_relevant_memories = self.memory.format_memories_detail(relevant_memories)
            sys_prompt += f"\nRelevant context from your memory:{formated_relevant_memories}"

        prompt = (
            "#### Recommended List #### \n"
            + f"PAGE {current_page}\n"
            + recommended_items_str
            + "\nPlease respond to all the products in the ## Recommended List ## and provide explanations."
            + "\nFirstly, determine which products align with your preferences and which do not, and provide reasons. You must respond to all the recommended products using this format:"
            + "\nPRODUCT: [product name]; ALIGN: [yes or no]; REASON: [brief reason]"
            + "\nSecondly, among the products that align with your preferences, decide the number of products you want to purchase based on your activity and diversity traits. Use this format:"
            + "\nNUM: [number of products you choose to purchase]; BUY: [all product names you choose to purchase]; REASON: [brief reason];"
            + "\nThirdly, assume it's your first time purchasing the products you've chosen, and rate them on a scale of 1-5 to reflect different degrees of satisfaction, considering your feeling and conformity trait. Use this format:"
            + "\n PRODUCT:[product you choose to purchase]; RATING: [integer between 1-5]; FEELING: [aftermath sentence]; "
            + "\n Do not include any additional information or explanations and stay grounded."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt}
        ]
        
        self.write_log("\n" + sys_prompt, color="blue")
        self.write_log("\n" + prompt, color="blue")
        reaction = self._reaction(messages, timeout=60)
        self.write_log("\n" + reaction, color="yellow")

        pattern1 = re.compile(r'PRODUCT: (.+?); RATING: (\d+); FEELING: (.*)')
        match1 = pattern1.findall(reaction)
        pattern2 = re.compile(r'PRODUCT: (.+?); ALIGN: (.+?); REASON: (.*)')
        match2 = pattern2.findall(reaction)
        all_products = ", ".join([product_title.strip(';') for product_title, align, reason in match2])
        purchased_products = [product_title.strip(';') for product_title, rating, feeling in match1]
        purchased_products_ratings = [rating.strip(';') for product_title, rating, feeling in match1]
        like_products = [product_title.strip(';') for product_title, rating, feeling in match1 if int(rating.strip(';')) == 5]
        dislike_products = [product_title.strip(';') for product_title, rating, feeling in match1 if int(rating.strip(';')) < 4]
        dislike_products.extend([product_title.strip(';') for product_title, align, reason in match2 if align.strip(';').lower() == 'no'])
        self.memory.add_memory(
            f"The recommender recommended the following products to me on page {current_page}: {all_products}, "
            f"among them, I purchased {purchased_products} and rated them {purchased_products_ratings} respectively. "
            f"I disliked the rest products: {dislike_products}.",
            now=datetime.datetime.now()
        )

        # 修复：将 helper_load_train 替换为 make_next_decision
        next_decision = self.make_next_decision(current_page=current_page)
        self.write_log(f"Next decision for Avatar {self.avatar_id} on page {current_page}: {next_decision}, Exit flag: {self.exit_flag}", color="red")
        
        if '[EXIT]' in next_decision or '[exit]' in next_decision:
            self.exit_flag = True
            self.memory.add_memory(
                f"After browsing {current_page} pages, I decided to leave the product recommendation system.",
                now=datetime.datetime.now()
            )
        else:
            self.memory.add_memory(
                f"Turn to page {current_page+1} of the product recommendation.",
                now=datetime.datetime.now()
            )
        self.write_log(f"Returning from reaction_to_recommended_items, exit_flag: {self.exit_flag}", color="red")
        return reaction, self.exit_flag  # 返回 reaction 和 exit_flag

    def write_log(self, log, color=None, attrs=None, print=False):
        with open(self.log_file, 'a') as f:
            f.write(log + '\n')
            f.flush()
        if print:
            cprint(log, color=color, attrs=attrs)