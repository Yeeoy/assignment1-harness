import jsonschema

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    def __init__(self, tools: list[ToolSpec]):
        self.tools = {tool.name: tool for tool in tools}

    def schemas(self) -> list[dict]:
        tool_schemas = []

        for tool in self.tools.values():
            tool_schema = {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }
            tool_schemas.append(tool_schema)
        return tool_schemas

    def validate(self, name: str, args: dict) -> ToolResult | None:

        tool = self.tools.get(name)

        if tool is None:
            return ToolResult(status="unknown_tool", content="unknown_tool")

        validator = jsonschema.Draft202012Validator(tool.parameters)
        if validator.is_valid(args):
            return None
        return ToolResult(status="invalid_args", content="invalid_args")

    def execute(self, name: str, args: dict) -> ToolResult:
        validation_result = self.validate(name, args)
        if validation_result is not None:
            return validation_result

        tool = self.tools[name]
        try:
            fn = tool.fn
            result = fn(**args)
            if isinstance(result, ToolResult):
                return result
            return ToolResult(status="ok", content=str(result))
        except Exception as e:  # noqa
            return ToolResult(status="tool_error", content=str(e))
