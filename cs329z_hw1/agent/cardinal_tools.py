"""Lazy bindings for the course-provided Cardinal tool schemas."""

import json
from dataclasses import asdict

from cs329z_hw1 import data, sandbox
from cs329z_hw1.agent.documents import build_doc_index, search_docs, read_doc
from cs329z_hw1.agent.memory import MemoryStore
from cs329z_hw1.cardinal import cardinal_spec
from cs329z_hw1.pipelines.bm25 import build_index, search
from cs329z_hw1.pipelines.daily_digest import summarize_day
from cs329z_hw1.pipelines.email_qa import answer_question
from cs329z_hw1.types import AgentConfig, LMCallable, ToolSpec


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False)


class CardinalTools:
    def __init__(self, config: AgentConfig, lm: LMCallable) -> None:
        self.config = config
        self.aux_lm = config.aux_lm if config.aux_lm is not None else lm
        self.memory = MemoryStore(config.memory_dir)
        self._emails = None
        self._emails_by_id = None
        self._email_index = None
        self._doc_index = None

    def _load_emails(self):
        if self._emails is None:
            self._emails = data.load_emails()
            self._emails_by_id = {email["id"]: email for email in self._emails}
        return self._emails

    def _search_emails(self, query: str, k: int = 5) -> list[dict]:
        emails = self._load_emails()
        if self._email_index is None:
            self._email_index = build_index([data.email_text(email) for email in emails])
        return [emails[i] for i, _ in search(self._email_index, query, k)]

    def search_emails(self, query: str, k: int = 5) -> str:
        return _json(self._search_emails(query, k))

    def read_email(self, email_id: str) -> str:
        self._load_emails()
        return _json(self._emails_by_id[email_id])

    def email_qa(self, question: str) -> str:
        return _json(answer_question(question, self._search_emails, self.aux_lm))

    def daily_digest(self, date: str) -> str:
        return summarize_day(data.emails_on(date), self.aux_lm)

    def _documents(self):
        if self._doc_index is None:
            self._doc_index = build_doc_index(data.load_docs())
        return self._doc_index

    def search_docs(self, query: str, k: int = 5) -> str:
        return _json(search_docs(self._documents(), query, k))

    def read_doc(self, doc_id: str, start_line: int = 1) -> str:
        return _json(read_doc(self._documents(), doc_id, start_line))

    def run_terminal(self, cmd: str) -> str:
        result = sandbox.run_terminal(cmd, workspace=self.config.workspace,
                                      timeout=self.config.terminal_timeout)
        output = _json(asdict(result))
        if result.timed_out:
            raise RuntimeError("Command timed out. " + output)
        if result.rejected or result.exit_code != 0:
            raise RuntimeError(output)
        return output

    def ask_user(self, question: str) -> str:
        if self.config.user is None:
            raise ValueError("No user interface is configured to answer questions.")
        return self.config.user.ask(question)

    def specs(self) -> list[ToolSpec]:
        bindings = [
            ("search_emails", "Search email subjects and bodies by keywords; returns ranked emails. Default k=5.", self.search_emails),
            ("read_email", "Read a complete email by its exact email ID.", self.read_email),
            ("email_qa", "Answer a factual question from the email archive, with evidence IDs. Supports multi-step research.", self.email_qa),
            ("daily_digest", "Summarize the important emails on a date (YYYY-MM-DD), urgent actions first.", self.daily_digest),
            ("search_docs", "Search company policies, specifications and organizational documents. Returns short passages and start_line pointers. Use focused keywords and read_doc for surrounding detail.", self.search_docs),
            ("read_doc", "Read a bounded document window at start_line (default 1). Continue at end_line+1 if needed. Prefer the line returned by search_docs; stop once the answer is found.", self.read_doc),
            ("run_terminal", "Run a shell command through the course sandbox, returning stdout, stderr, exit_code and failure details. Use python3 for calculations; the default workspace contains emails.jsonl and docs. Avoid printing huge output; compute a concise result instead.", self.run_terminal),
            ("remember", "Persist durable user facts, preferences, team membership and personal terminology for future conversations. When the user gives such context, CALL this tool before saying you will remember it; an acknowledgement alone does not save anything. Requires configured memory storage.", self.memory.remember),
            ("recall", "Search facts saved in earlier conversations. Call before answering questions that depend on personal context, including ambiguous references such as my team or the spec. Use short distinctive keywords, then use the remembered context in further searches.", self.memory.recall),
            ("ask_user", "Ask the user a concise question when required information or a preference is missing.", self.ask_user),
        ]
        return [cardinal_spec(name, description, fn) for name, description, fn in bindings]


def session_tools(tools: list[ToolSpec] | None, config: AgentConfig, lm: LMCallable) -> list[ToolSpec]:
    defaults = CardinalTools(config, lm).specs()
    if tools is None:
        return defaults
    selected = list(tools)
    names = {tool.name for tool in selected}
    extra = set()
    if config.user is not None:
        extra.add("ask_user")
    if config.memory_dir is not None:
        extra.update(("remember", "recall"))
    selected.extend(tool for tool in defaults if tool.name in extra and tool.name not in names)
    return selected
