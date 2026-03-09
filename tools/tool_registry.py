class ToolRegistry:
    def __init__(self):
        self.tools = {}

    def register_tool(self, name, tool_instance):
        self.tools[name] = tool_instance

    def get_tool(self, name):
        return self.tools.get(name)

    def get_tool_descriptions(self):
        descriptions = []
        for name, tool in self.tools.items():
            descriptions.append(f"{name}: {tool.description}")
        return "\n".join(descriptions)
