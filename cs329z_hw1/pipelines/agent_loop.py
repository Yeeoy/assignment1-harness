from typing import Any, Literal

from cs329z_hw1.adapters import run_build_doc_index, run_read_doc, run_search_docs
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.data import load_docs
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.pipelines.protocol import parse_tool_response, render_tools
from cs329z_hw1.pipelines.tool_registry import ToolRegistry
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import AgentConfig, AgentResult, LMCallable, ToolSpec


class AgentSession:
    def __init__(
        self, lm: LMCallable, tools: list[ToolSpec] | None, config: AgentConfig
    ):
        self.lm = lm
        self.config = config
        self.doc_index = None
        self.tool_registry = ToolRegistry(
            tools if tools is not None else self.get_all_cardinal_tools(CARDINAL_TOOLS)
        )
        self.tool_schemas = self.tool_registry.schemas()
        self.tool_prompt = render_tools(self.tool_schemas)
        self.messages = [{"role": "system", "content": self.tool_prompt}]
        self.transcript = []
        self.mode: Literal["auto", "confirm"] = config.mode

    def unimplemented_tool(self, **kwargs):
        raise NotImplementedError("Tool not implemented yet")

    def get_all_cardinal_tools(
        self, CARDINAL_TOOLS: dict[str, dict[str, Any]]
    ) -> list[ToolSpec]:

        all_cardinal_tools = []

        tool_functions = {
            "search_docs": self.search_docs,
            "read_doc": self.read_doc,
        }

        tool_descriptions = {
            "search_docs": (
                "Search company documents by keywords. "
                "Return matching document IDs, titles, and relevant snippets."
            ),
            "read_doc": (
                "Read a document by its ID, starting at a specified line. "
                "Return up to 1500 tokens of original text with line numbers "
                "indicating the window boundaries. "
                "Continue reading from end_line + 1 if needed."
            ),
        }

        for tool_name in CARDINAL_TOOLS:
            fn = tool_functions.get(tool_name, self.unimplemented_tool)
            all_cardinal_tools.append(
                cardinal_spec(
                    name=tool_name,
                    description=tool_descriptions.get(tool_name, "no tool description"),
                    fn=fn,
                )
            )
        return all_cardinal_tools

    def send(self, user_message: str) -> AgentResult:
        self.messages.append({"role": "user", "content": user_message})
        self.transcript.append({"type": "user", "content": user_message})

        consecutive_malformed_count = 0
        tokens_used = 0

        for turn in range(self.config.max_turns):
            if tokens_used >= self.config.token_budget:
                # 记录 tool_result 事件
                return AgentResult(
                    text=self.messages[-1]["content"],
                    status="token_budget",
                    transcript=self.transcript.copy(),
                )
            input_tokens = count_message_tokens(self.messages)
            tokens_used += input_tokens

            try:
                # 调用 LLM
                raw_response = self.lm(self.messages)
                # 统计 token 消耗
                tokens_used += count_tokens(raw_response)
            except OutputTruncated as e:
                error_message = str(e)
                consecutive_malformed_count += 1
                self.transcript.append({"type": "error", "content": error_message})
                self.messages.append({"role": "user", "content": error_message})
                if consecutive_malformed_count >= 3:
                    return AgentResult(
                        text=self.messages[-1]["content"],
                        status="malformed",
                        transcript=self.transcript.copy(),
                    )
                continue
            # 解析模型响应
            parsed_response = parse_tool_response(raw_response)
            # 记录 assistant 消息和事件
            self.messages.append({"role": "assistant", "content": raw_response})
            self.transcript.append({"type": "assistant", "content": raw_response})

            # 判断是否出错
            if parsed_response.error is not None:
                consecutive_malformed_count += 1
                # 1. 追加错误事件到 transcript
                self.transcript.append(
                    {"type": "error", "content": parsed_response.error}
                )
                # 2. 追加错误反馈到 messages
                self.messages.append({"role": "user", "content": parsed_response.error})
                # 连续错误超过 3 次
                if consecutive_malformed_count >= 3:
                    return AgentResult(
                        text=self.messages[-1]["content"],
                        status="malformed",
                        transcript=self.transcript.copy(),
                    )
                # 3. 进入下一轮循环
                continue

            # 空回复（模型只返回空白）当作 malformed 重试
            if not raw_response.strip():
                error_message = (
                    "Your previous reply was empty. You must either call a tool "
                    'using <tool_call>{"name": "tool_name", "args": {...}}</tool_call> '
                    "or give a complete final answer."
                )
                consecutive_malformed_count += 1
                self.transcript.append({"type": "error", "content": error_message})
                self.messages.append({"role": "user", "content": error_message})
                if consecutive_malformed_count >= 3:
                    return AgentResult(
                        text=error_message,
                        status="malformed",
                        transcript=self.transcript.copy(),
                    )
                continue

            #  如果没有工具调用：
            if parsed_response.tool_call is None:
                return AgentResult(
                    text=parsed_response.text,
                    status="done",
                    transcript=self.transcript.copy(),
                )

            # 获取工具名称和参数
            tool_call = parsed_response.tool_call
            # 记录 tool_call 事件
            self.transcript.append(
                {"type": "tool_call", "name": tool_call.name, "args": tool_call.args}
            )
            # 执行工具
            tool_result = self.tool_registry.execute(
                name=tool_call.name, args=tool_call.args
            )
            # 记录 tool_result 事件
            self.transcript.append(
                {
                    "type": "tool_result",
                    "name": tool_call.name,
                    "content": tool_result.content,
                    "status": tool_result.status,
                }
            )
            # 将工具结果追加到 messages
            self.messages.append({"role": "user", "content": tool_result.content})

            if tool_result.status in ["unknown_tool", "invalid_args"]:
                consecutive_malformed_count += 1
            else:
                consecutive_malformed_count = 0

            # 连续错误超过 3 次
            if consecutive_malformed_count >= 3:
                return AgentResult(
                    text=self.messages[-1]["content"],
                    status="malformed",
                    transcript=self.transcript.copy(),
                )

        return AgentResult(
            text=self.messages[-1]["content"],
            status="max_turns",
            transcript=self.transcript.copy(),
        )

    def set_mode(self, mode: Literal["auto", "confirm"]):
        self.mode = mode

    def get_doc_index(self):
        # 1. 判断 self.doc_index 是否尚未初始化
        if self.doc_index is None:
            # 2. 如果尚未初始化，调用 load_docs()
            docs = load_docs()
            # 3. 调用 run_build_doc_index() 构建索引
            index = run_build_doc_index(docs)
            # 并保存到 self.doc_index
            self.doc_index = index
        # 4. 返回 self.doc_index
        return self.doc_index

    def search_docs(self, query: str, k: int = 5):
        index = self.get_doc_index()
        return run_search_docs(index, query, k)

    def read_doc(self, doc_id: str, start_line: int = 1):
        index = self.get_doc_index()
        return run_read_doc(index, doc_id, start_line)
