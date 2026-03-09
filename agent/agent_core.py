from .planner import AgentPlanner
from tools.tool_registry import ToolRegistry

class VisionAgent:
    def __init__(self, inference_engine, tool_registry: ToolRegistry):
        self.planner = AgentPlanner(inference_engine, tool_registry)
        self.tool_registry = tool_registry
        self.inference_engine = inference_engine

    def chat(self, image_path, question):
        # 1. Plan / Reasoning
        response = self.planner.plan(image_path, question)
        
        # 2. Check for tool use
        action = self.planner.parse_action(response)
        
        if action:
            tool_name = action.get('tool')
            tool_args = action.get('arguments')
            
            tool = self.tool_registry.get_tool(tool_name)
            if tool:
                print(f"Executing Tool: {tool_name} with args: {tool_args}")
                # Assuming tools take image path if needed or just args
                # Here we simplify: if arg is 'image', pass image_path, else pass args
                if tool_args == 'image':
                     tool_result = tool.execute(image_path)
                else:
                     tool_result = tool.execute(tool_args)
                
                # 3. Final Answer with Tool Result
                final_prompt = f"Original Question: {question}\nTool Result: {tool_result}\nPlease provide a final answer."
                final_answer = self.inference_engine.generate(image_path, final_prompt)
                return final_answer
            else:
                return f"Error: Tool {tool_name} not found."
        
        return response
