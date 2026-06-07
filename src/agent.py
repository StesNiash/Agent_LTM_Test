import json
from src.config import config
from src.llm import LLM
from src.memory import MemoryStore

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Save an important fact or observation to long-term memory for future recall.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "The fact to remember"},
                    "importance": {"type": "number", "description": "Importance 1-10 (10 = critical)"},
                },
                "required": ["content", "importance"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "Search long-term memory for relevant past information.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to search for"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Call this when the objective is achieved or you need user input.",
            "parameters": {
                "type": "object",
                "properties": {
                    "result": {"type": "string", "description": "Summary of what was achieved"},
                    "needs_input": {"type": "boolean", "description": "True if stuck and need user help"},
                },
                "required": ["result"],
            },
        },
    },
]


class Agent:
    def __init__(self, llm: LLM, memory: MemoryStore):
        self.llm = llm
        self.memory = memory
        self.client = llm.client
        self.messages: list[dict] = []
        self.scratchpad = ""
        self.step = 0

    SYSTEM_PROMPT = """You are an autonomous AI agent. You have an objective and you work toward it step by step.

Long-term memory is automatically checked each step — relevant facts from the past appear in the "Retrieved memories" section below. Use them to guide your decisions.

You can also explicitly save and search memories using tools.

Guidelines:
- Think out loud in free text before each action.
- Save important findings with `save_memory`.
- Use `search_memory` when you need to recall specific details.
- When the objective is met, call `finish`.

Current objective: {objective}

Retrieved memories:
{memories}

Scratchpad (your notes):
{scratchpad}"""

    CONSOLIDATION_PROMPT = """Extract factual statements from the following agent step that are worth remembering long-term. Return a JSON array: [{{"content": "fact", "importance": int 1-10}}]

Step:
{step}"""

    def run(self, objective: str) -> str:
        print(f"\n{'='*60}")
        print(f"OBJECTIVE: {objective}")
        print(f"{'='*60}\n")

        while self.step < config.max_steps:
            self.step += 1
            print(f"\n--- Step {self.step}/{config.max_steps} ---")

            context = f"Step {self.step}. Scratchpad: {self.scratchpad}"
            memories = self.memory.gate(context)
            mem_text = "\n".join(f"- [{m['importance']}/10] {m['content']}" for m in memories) if memories else "(no relevant memories)"

            system = self.SYSTEM_PROMPT.format(
                objective=objective,
                memories=mem_text,
                scratchpad=self.scratchpad or "(empty)",
            )

            response = self.client.chat.completions.create(
                model=self.llm.model,
                messages=[{"role": "system", "content": system}, *self.messages],
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.7,
            )

            msg = response.choices[0].message

            if msg.content:
                print(f"  Thought: {msg.content[:300]}")
                if any(w in msg.content.lower() for w in ["i learned", "i discovered", "important", "remember"]):
                    pass

            if msg.tool_calls:
                self.messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function", "function": tc.function}
                        for tc in msg.tool_calls
                    ],
                })
                for tc in msg.tool_calls:
                    fn = tc.function.name
                    args = json.loads(tc.function.arguments)
                    print(f"  Tool: {fn}({json.dumps(args)[:100]})")
                    result = self._execute_tool(fn, args)
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    })
                    if fn == "finish":
                        return json.loads(tc.function.arguments).get("result", "Done")
            else:
                self.messages.append({"role": "assistant", "content": msg.content or ""})

            last_action = msg.tool_calls[0].function.arguments if msg.tool_calls else msg.content or ""
            self._consolidate(last_action)

        return "Max steps reached."

    def _execute_tool(self, fn: str, args: dict) -> str:
        if fn == "save_memory":
            mid = self.memory.save(args["content"], args.get("importance", 5.0))
            self.scratchpad += f"\n[Step {self.step}] Saved: {args['content'][:60]}..."
            return json.dumps({"saved": mid, "content": args["content"][:80]})

        if fn == "search_memory":
            results = self.memory.search(args["query"])
            if results:
                text = "\n".join(f"[{r['importance']}/10 sim={r['similarity']:.2f}] {r['content']}" for r in results)
                return text
            return "No results found."

        if fn == "finish":
            return ""

        return json.dumps({"error": f"Unknown tool: {fn}"})

    def _consolidate(self, step_text: str):
        if len(step_text) < 40:
            return
        resp = self.llm.chat(
            [{"role": "user", "content": self.CONSOLIDATION_PROMPT.format(step=step_text[:1200])}],
            temperature=0.1,
        )
        try:
            facts = json.loads(resp)
            for fact in facts:
                mid = self.memory.save(fact["content"], fact.get("importance", 5))
                print(f"    -> memory [{fact.get('importance', 5)}]: {fact['content'][:80]}")
        except (json.JSONDecodeError, KeyError):
            pass
