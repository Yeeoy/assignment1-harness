import json
from json import JSONDecodeError

from cs329z_hw1.pipelines.prompts import (
    base_agent_instructions,
    doc_tool_instructions,
    terminal_instructions,
    tool_call_instruction,
)
from cs329z_hw1.types import ParsedResponse, ToolCall


def _render_tool(schema: dict) -> str:
    lines = [f"Tool: {schema.get('name', '')}"]
    description = schema.get("description")
    if description:
        lines.append(f"Description: {description}")
    params = schema.get("parameters") or {}
    props = params.get("properties") or {}
    required = set(params.get("required") or [])

    if props:
        lines.append("Arguments:")
        for name, spec in props.items():
            req = "required" if name in required else "optional"
            typ = spec.get("type", "any")
            desc = spec.get("description", "")
            detail = f" - {name} ({typ}, {req})"
            if desc:
                detail += f": {desc}"
            if "enum" in spec:
                detail += f"  Allowed values: {spec['enum']}"
            if "minimum" in spec or "maximum" in spec:
                detail += (
                    f"  Range: {spec.get('minimum', '')} to {spec.get('maximum', '')}"
                )
            lines.append(detail)
    else:
        lines.append("Arguments: none")
    return "\n".join(lines)


def render_tools(schemas: list[dict]) -> str:
    parts = [render_agent_instructions(schemas), "AVAILABLE TOOLS:"]
    for schema in schemas:
        parts.append(_render_tool(schema))
    parts.append(tool_call_instruction.strip())
    return "\n\n".join(parts)


def render_agent_instructions(schemas: list[dict]) -> str:
    # 1. 获取所有已注册的工具名称
    names = {schema.get("name", "") for schema in schemas}

    # 2. 添加通用 Agent Instructions
    parts = [base_agent_instructions.strip()]

    # 3. 如果注册了文档工具，添加文档检索规则
    if "search_docs" in names or "read_doc" in names:
        parts.append(doc_tool_instructions.strip())

    # 4. 如果注册了终端工具，添加终端使用规则
    if "run_terminal" in names:
        parts.append(terminal_instructions.strip())

    # 5. 拼接并返回
    return "\n\n".join(parts)


def parse_tool_response(text: str) -> ParsedResponse:
    # 1. 查找工具调用的开始标记
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"

    # 找到开始标签
    start_index = text.find(open_tag)
    if start_index == -1:
        return ParsedResponse(text=text.strip(), tool_call=None, error=None)

    prefix_text = text[0:start_index].strip()

    # 取出开始标签之后的所有文本
    payload_text = text[start_index + len(open_tag) :].lstrip()

    # 使用 raw_decode() 解析 JSON
    decoder = json.JSONDecoder()
    try:
        payload, end_index = decoder.raw_decode(payload_text)
    except JSONDecodeError as e:
        return ParsedResponse(text=text.strip(), tool_call=None, error=str(e))

    # 根据返回的结束索引截取剩余文本
    remaining_text = payload_text[end_index:].lstrip()

    # 检查剩余文本是否以结束标签开头
    if not remaining_text.startswith(close_tag):
        return ParsedResponse(
            text=text,
            tool_call=None,
            error="Incomplete tool call: missing closing </tool_call>",
        )

    # 检查结束标签之后是否存在第二个调用
    second_call_index = remaining_text.find(open_tag)

    if second_call_index != -1:
        return ParsedResponse(
            text=text, tool_call=None, error="multiple tool calls in one reply"
        )

    if not isinstance(payload, dict):
        return ParsedResponse(
            text=text, tool_call=None, error="no contain a valid json"
        )

    name = payload.get("name")
    args = payload.get("args")
    if isinstance(name, str) and name.strip() and isinstance(args, dict):
        return ParsedResponse(prefix_text, tool_call=ToolCall(name, args), error=None)
    return ParsedResponse(prefix_text, tool_call=None, error="Invalid dict")


def format_tool_call(text: str, call: ToolCall) -> str:
    prompts = [text.strip()]

    payload = {"name": call.name, "args": call.args}
    prompts.append(f"<tool_call>\n{json.dumps(payload)}\n</tool_call>")
    return "\n\n".join(prompts)
