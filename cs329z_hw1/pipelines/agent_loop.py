import json
from typing import Any, Literal

from cs329z_hw1 import sandbox
from cs329z_hw1.adapters import run_build_doc_index, run_read_doc, run_search_docs
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.data import load_docs
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.pipelines.protocol import parse_tool_response, render_tools
from cs329z_hw1.pipelines.tool_registry import ToolRegistry
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import AgentConfig, AgentResult, LMCallable, ToolResult, ToolSpec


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
        self,
        CARDINAL_TOOLS: dict[str, dict[str, Any]],
    ) -> list[ToolSpec]:

        all_cardinal_tools = []

        tool_functions = {
            "search_docs": self.search_docs,
            "read_doc": self.read_doc,
            "run_terminal": self.run_terminal,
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
            "run_terminal": (
                "Execute shell commands in the sandbox workspace. "
                "Use Python to analyze emails.jsonl for exact counting, "
                "filtering, sorting, aggregation, and data analysis. "
                "Return stdout, stderr, exit code, and failure reason. "
                "Large outputs may be truncated."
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
        user_message_dict = {"role": "user", "content": user_message}
        self.messages.append(user_message_dict)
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
            self.compact_context(user_message_dict)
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

    def truncate_terminal_output(self, content: str, max_tokens: int = 1000) -> str:
        # 1. 判断是否需要裁剪
        if count_tokens(content) <= max_tokens:
            return content

        # 2. 计算最大字符数量
        max_chars = max_tokens * 4

        # 3. 定义省略标记，计算可用字符数量
        marker = "\n...[output truncated]...\n"
        available_chars = max_chars - len(marker)

        if available_chars <= 0:
            return content[:max_chars]

        # 4. 分配头部和尾部的长度
        head_size = available_chars // 2
        tail_size = -(available_chars - head_size)

        result = content[:head_size] + marker + content[tail_size:]

        # 5. 使用切片拼接并返回
        return result

    def run_terminal(self, cmd: str):
        # 调用 sandbox.run_terminal()
        terminal_result = sandbox.run_terminal(
            cmd=cmd,
            workspace=self.config.workspace,
            timeout=self.config.terminal_timeout,
        )
        # 判断 status
        status = "ok"

        if (
            terminal_result.timed_out
            or terminal_result.rejected
            or terminal_result.exit_code != 0
        ):
            status = "tool_error"

        # 构建 content （stdout stderr exit_code reason）
        stdout = self.truncate_terminal_output(terminal_result.stdout)
        stderr = terminal_result.stderr
        exit_code = terminal_result.exit_code
        reason = terminal_result.reason

        content = f"stdout: {stdout}\nstderr: {stderr}\n exit_code: {exit_code}\n reason:{reason}"

        return ToolResult(status=status, content=content)

    def summarize_history(self, history_messages: list[dict]) -> str:
        if not history_messages:
            return ""

        # 1. 选择用于生成摘要的模型
        summarize_llm = (
            self.config.aux_lm if self.config.aux_lm is not None else self.lm
        )

        # 2. 将历史消息转换为文本
        history_text = json.dumps(history_messages)

        # 3. 构建摘要 Prompt
        summarize_prompt = f"""
        Due to context length limitations, historical messages must be compressed into summaries, retaining user constraints, important facts, numbers, dates, task progress, and tool discoveries, while deleting unnecessary details.
        Preserve important information from previous summaries. 
        Preserve exact numbers, dates, names, and user constraints.
        Do not invent information.
        Return only a concise summary.
        
        {history_text}
        """
        messages = [{"role": "user", "content": summarize_prompt}]

        # 4. 调用模型并返回摘要
        summarize = summarize_llm(messages)
        return summarize

    def compact_context(self, current_user_message: dict) -> None:
        # 1. 获取上下文预算
        budget = self.config.context_budget

        # 2. 计算当前 messages 的 Token 数
        current_tokens = count_message_tokens(self.messages)

        # 3. 如果没有超过预算，直接 return
        if current_tokens <= budget:
            return

        # 4. 获取 system message
        system_message = self.messages[:1]

        # 5. 遍历 self.messages，定位当前用户消息的下标
        for idx, message in enumerate(self.messages):
            if message is current_user_message:
                cur_idx = idx
                break
        else:
            raise ValueError("Current user message not found.")

        # 6. 根据下标提取历史消息
        history_messages = self.messages[1:cur_idx]

        # 7. 根据下标提取当前任务的所有消息
        current_turn_messages = self.messages[cur_idx:]

        # 8. 调用 summarize_history() 生成历史摘要
        summarize = self.summarize_history(history_messages)

        # 9. 将摘要包装为一条 message
        summarize_message = []
        if summarize:
            summarize_message.append(
                {
                    "role": "user",
                    "content": f"Summary of earlier conversation:\n{summarize}",
                }
            )

        # 10. 重新组装 self.messages
        self.messages = system_message + summarize_message + current_turn_messages

        while count_message_tokens(self.messages) > budget:
            # 11. 计算压缩后的 Token 数
            current_tokens_after_compressed = count_message_tokens(self.messages)

            # 12. 如果仍然超出预算，计算超出的 Token 数
            exceeded_tokens = max(
                0, current_tokens_after_compressed - self.config.context_budget
            )

            if exceeded_tokens == 0:
                return

            # 13. 在当前任务中找到可裁剪的消息
            current_user_idx = len(system_message) + len(summarize_message)

            max_idx = None
            max_tokens = 0

            for idx in range(current_user_idx + 1, len(self.messages)):
                cur_tokens = count_tokens(self.messages[idx]["content"])
                if cur_tokens > max_tokens:
                    max_tokens = cur_tokens
                    max_idx = idx

            if max_idx is None and summarize_message:
                max_idx = 1
                max_tokens = count_tokens(self.messages[1]["content"])

            # 14. 计算该消息裁剪后允许保留的 Token 数
            target_tokens = max(0, max_tokens - exceeded_tokens)

            # 15. 裁剪消息并重新检查总 Token 数
            if max_idx is not None:
                truncated_content = self.truncate_terminal_output(
                    self.messages[max_idx]["content"], target_tokens
                )
                self.messages[max_idx] = {
                    "role": self.messages[max_idx]["role"],
                    "content": truncated_content,
                }
