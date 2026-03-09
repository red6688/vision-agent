import json
from .prompt_templates import PLANNER_SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

class AgentPlanner:
    def __init__(self, inference_engine, tools):
        self.inference_engine = inference_engine
        self.tools = tools # ToolRegistry instance

    def plan(self, image_path, question):
        tool_descriptions = self.tools.get_tool_descriptions()
        system_prompt = PLANNER_SYSTEM_PROMPT.format(tool_descriptions=tool_descriptions)
        
        # We need to construct the full prompt for the VLM
        # The VLM inference engine handles chat templates, so we pass messages
        # But here we are using `inference_engine.generate` which takes text input.
        # We'll prepend the system prompt to the user question or handle it in `generate` if supported.
        # Our `VLMInference.generate` uses a hardcoded system prompt "You are a helpful assistant."
        # We might need to modify `VLMInference` to accept custom system prompts or just prepend it here.
        
        # For now, let's prepend it to the user text input in `generate` call, 
        # or better, update `VLMInference` to be more flexible. 
        # But to avoid breaking changes now, I'll just concatenate.
        
        full_prompt = f"{system_prompt}\n\n{USER_PROMPT_TEMPLATE.format(question=question)}"
        
        response = self.inference_engine.generate(image_path, full_prompt)
        return response

    def parse_action(self, response):
        # Simple parsing for JSON code blocks
        try:
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                json_str = response[start:end].strip()
                return json.loads(json_str)
        except:
            pass
        return None
