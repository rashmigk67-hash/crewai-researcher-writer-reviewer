# CrewAI Researcher–Writer–Reviewer Workflow

A sequential multi-agent Python application built with **CrewAI**, **Ollama**, and **Streamlit** that separates evidence gathering, report drafting, and quality auditing into three dedicated agents.

## Features
- **Sequential Multi-Agent Pipeline (`Process.sequential`):**
  1. **Researcher Agent:** Produces a structured Evidence Brief for the user-supplied topic.
  2. **Writer Agent:** Transforms the Evidence Brief into a readable, structured Markdown report.
  3. **Reviewer Agent:** Audits the draft against both the original Evidence Brief and the Writer's draft for completeness, clarity, and unsupported claims.
- **100% Local Inference:** Runs via local Ollama models (`llama3.2`, `mistral`, etc.).
- **Interactive Streamlit UI:** Displays the reviewed Markdown report and provides a one-click `.md` download button.
- **Error Handling:** Gracefully handles empty topics and Ollama connection failures.

## Setup & Execution

1. **Install and start Ollama** with a local model:
   ```bash
   ollama pull llama3.2
   ollama serve
