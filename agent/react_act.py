from langchain.agents import create_agent
from utils.prompt_handler import load_system_prompts
from model.factory import chat_model
from agent.tools.middleware import log_before_model,wrap_tool_call,switch_prompt_for_report
from agent.tools.agent_tools import rag_summerize, get_weather, get_location, get_user_id, get_month, fetch_external_data,fill_context_for_report



class ReactAgent:
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            tools=[rag_summerize, get_weather, get_location, get_user_id, get_month, fetch_external_data, fill_context_for_report],
            middleware=[log_before_model,wrap_tool_call,switch_prompt_for_report],
            system_prompt=load_system_prompts()
        )

    def execute_stream(self,query):
        input_dict= {
                        "messages": [
                            {
                                "role": "user",
                                "content": query,
                            }
                        ]
                    }
        
        res = self.agent.stream( 
            input_dict,
            stream_mode="values",
            context={"report":False}
        )

        for chunk in res:
            latest_message = chunk["messages"][-1]
            if latest_message.content:
                yield(latest_message.content)

if __name__ == "__main__":
    agent = ReactAgent()
    for chunk in agent.execute_stream("帮我生成我的机器人使用报告"):
        print(chunk,end="",flush=True)
