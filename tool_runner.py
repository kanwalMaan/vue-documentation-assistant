import json
import logging

from langchain_core.messages import ToolMessage

logger = logging.getLogger(__name__)


def run_tool_chat(llm_with_tools, tools_by_name, messages):
    conversation = list(messages)
    tool_results = []
    total_calls = 0

    for round_number in range(4):
        print("Model round:", round_number + 1)

        response = llm_with_tools.invoke(conversation)

        if not response.tool_calls:
            if not isinstance(response.content, str):
                raise ValueError("The model did not return a text answer.")

            if not response.content.strip():
                raise ValueError("The model returned an empty answer.")

            return response.content, tool_results

        conversation.append(response)

        for tool_call in response.tool_calls:
            total_calls += 1

            if total_calls > 6:
                raise RuntimeError("The tool-call limit was reached.")

            name = tool_call["name"]
            arguments = tool_call["args"]

            print("Tool requested:", name)
            print("Arguments:", arguments)

            selected_tool = tools_by_name.get(name)

            if selected_tool is None:
                result = {"error": "This tool is not allowed."}
            else:
                try:
                    result = selected_tool.invoke(arguments)
                except Exception:
                    logger.exception("Tool failed: %s", name)
                    result = {
                        "error": "The tool failed. Do not invent its result."
                    }

            if isinstance(result, dict) and result.get("error"):
                print("Tool error:", result["error"])
            else:
                print("Tool completed successfully.")

            tool_results.append(
                {
                    "name": name,
                    "arguments": arguments,
                    "result": result,
                }
            )

            conversation.append(
                ToolMessage(
                    content=json.dumps(result, ensure_ascii=False),
                    tool_call_id=tool_call["id"],
                )
            )

    raise RuntimeError(
        "The model did not finish within the tool-round limit."
    )