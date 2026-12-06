import os
import requests
import streamlit as st
from crewai import Agent, Task, Crew, Process, LLM

# Prevent CrewAI from demanding an OpenAI API key when running purely locally
os.environ.setdefault("OPENAI_API_KEY", "NA")

st.set_page_config(
    page_title="CrewAI Researcher–Writer–Reviewer",
    page_icon="📝",
    layout="wide",
)


def check_ollama_connection(base_url: str) -> tuple[bool, list[str] | str]:
    """Verify that the local Ollama server is running and return available models."""
    try:
        response = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        response.raise_for_status()
        models = [m["name"] for m in response.json().get("models", [])]
        return True, models
    except requests.exceptions.ConnectionError:
        return False, "Cannot connect to Ollama. Make sure the Ollama app is running (`ollama serve`)."
    except requests.exceptions.Timeout:
        return False, "Connection to Ollama timed out. Check if the service is overloaded or unresponsive."
    except Exception as exc:
        return False, f"Unexpected error checking Ollama: {exc}"


def run_research_crew(topic: str, model_name: str, base_url: str) -> str:
    """Build and execute the sequential Researcher -> Writer -> Reviewer CrewAI workflow."""
    local_llm = LLM(
        model=f"ollama/{model_name}",
        base_url=base_url,
        temperature=0.3,
    )

    # 1. Researcher Agent
    researcher = Agent(
        role="Senior Evidence Researcher",
        goal=f"Compile an accurate, structured, fact-dense evidence brief on: {topic}",
        backstory=(
            "You are a meticulous research analyst skilled at gathering key definitions, "
            "core mechanisms, real-world applications, benefits, limitations, and verifiable "
            "facts while clearly distinguishing established consensus from speculation."
        ),
        llm=local_llm,
        verbose=True,
        allow_delegation=False,
    )

    # 2. Writer Agent
    writer = Agent(
        role="Technical & Analytical Report Writer",
        goal="Transform the evidence brief into a well-organized, clear, readable Markdown report.",
        backstory=(
            "You are an experienced technical writer who turns raw research briefs into "
            "cohesive, logically structured reports with clear headings, bullet points, "
            "and accessible explanations without inventing facts beyond the provided brief."
        ),
        llm=local_llm,
        verbose=True,
        allow_delegation=False,
    )

    # 3. Reviewer Agent
    reviewer = Agent(
        role="Quality Assurance & Fact-Checking Reviewer",
        goal=(
            "Audit the drafted report against the original evidence brief for clarity, "
            "completeness, evidence usage, and unsupported claims, then produce the final polished report."
        ),
        backstory=(
            "You are a rigorous editorial reviewer. You cross-check every claim in the draft "
            "against the Researcher's evidence brief, remove or flag unsupported assertions, "
            "fill any omitted key points from the brief, and refine the prose for publication."
        ),
        llm=local_llm,
        verbose=True,
        allow_delegation=False,
    )

    # Task 1: Research
    research_task = Task(
        description=(
            f"Conduct thorough analytical research on the topic: '{topic}'.\n"
            "Produce a structured Evidence Brief covering:\n"
            "1. Core Definition & Background\n"
            "2. Key Concepts / Architecture / Mechanisms\n"
            "3. Real-World Applications & Examples\n"
            "4. Advantages, Challenges, and Limitations\n"
            "5. Key Takeaways & Verifiable Facts"
        ),
        expected_output=(
            "A well-organized Evidence Brief in Markdown with clear bulleted points, "
            "verified facts, and explicit scope boundaries."
        ),
        agent=researcher,
    )

    # Task 2: Write (receives Researcher output via context)
    write_task = Task(
        description=(
            f"Using ONLY the Researcher's Evidence Brief on '{topic}', write a comprehensive, "
            "well-structured report.\n"
            "Include:\n"
            "- An engaging Title and Executive Summary\n"
            "- Clearly titled thematic sections\n"
            "- Concrete examples and structured comparisons where applicable\n"
            "- A concise Conclusion\n"
            "Do not introduce unsupported claims not grounded in the brief."
        ),
        expected_output=(
            "A complete, cohesive draft report formatted in clean Markdown with headings, "
            "subheadings, and bullet points."
        ),
        agent=writer,
        context=[research_task],
    )

    # Task 3: Review (receives BOTH Researcher and Writer outputs via context)
    review_task = Task(
        description=(
            f"Review the Writer's draft report on '{topic}' against the Researcher's original Evidence Brief.\n"
            "Perform the following checks:\n"
            "1. **Completeness:** Ensure all critical facts from the Evidence Brief are represented.\n"
            "2. **Unsupported Claims:** Remove or qualify any statements in the draft not supported by the brief.\n"
            "3. **Clarity & Flow:** Improve transitions, formatting, and readability.\n"
            "Return the final refined report in clean Markdown, followed by a brief 'Reviewer Quality Audit' "
            "section summarizing the improvements made."
        ),
        expected_output=(
            "The final, publication-ready Markdown report along with a concise Reviewer Quality Audit summary."
        ),
        agent=reviewer,
        context=[research_task, write_task],
    )

    crew = Crew(
        agents=[researcher, writer, reviewer],
        tasks=[research_task, write_task, review_task],
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    return str(result)


# --- Streamlit UI ---
st.title("🔍 CrewAI Researcher → Writer → Reviewer Workflow")
st.markdown(
    "Generate a verified, structured Markdown report using a sequential three-agent CrewAI pipeline "
    "powered by a local **Ollama** model."
)

with st.sidebar:
    st.header("⚙️ Ollama Configuration")
    ollama_url = st.text_input("Ollama Base URL", value="http://localhost:11434")

    is_connected, info = check_ollama_connection(ollama_url)
    if is_connected:
        st.success("Ollama Connected")
        available_models = info if info else ["llama3.2", "llama3.1", "mistral"]
        selected_model = st.selectbox("Select Local Model", options=available_models, index=0)
    else:
        st.error("Ollama Disconnected")
        st.caption(info)
        selected_model = st.text_input("Model Name (fallback)", value="llama3.2")

    st.divider()
    st.markdown("**Pipeline Architecture:**")
    st.markdown("1. **Researcher** → Evidence Brief\n2. **Writer** → Structured Draft\n3. **Reviewer** → Audited Final Report")

if "final_report" not in st.session_state:
    st.session_state.final_report = ""
if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""

topic_input = st.text_input(
    "Enter Research Topic",
    placeholder="e.g., Retrieval-Augmented Generation (RAG) in Enterprise Healthcare",
)

generate_btn = st.button("🚀 Generate Reviewed Report", type="primary")

if generate_btn:
    cleaned_topic = topic_input.strip()

    # Graceful handling for missing topic
    if not cleaned_topic:
        st.warning("⚠️ Please enter a research topic before running the workflow.")
    # Graceful handling for model connection error
    elif not is_connected:
        st.error(
            f"❌ Model Connection Error: {info}\n\n"
            "Start Ollama locally (e.g., run `ollama run llama3.2` in your terminal) and try again."
        )
    else:
        with st.spinner("Running sequential agents: Researcher → Writer → Reviewer... This may take a minute."):
            try:
                report_md = run_research_crew(
                    topic=cleaned_topic,
                    model_name=selected_model,
                    base_url=ollama_url,
                )
                st.session_state.final_report = report_md
                st.session_state.last_topic = cleaned_topic
                st.success("✅ Report generated and reviewed successfully!")
            except Exception as err:
                st.error(f"❌ Workflow execution failed: {err}")

if st.session_state.final_report:
    st.divider()
    col1, col2 = st.columns([4, 1])
    with col1:
        st.subheader(f"📄 Final Reviewed Report: {st.session_state.last_topic}")
    with col2:
        safe_filename = "_".join(st.session_state.last_topic.lower().split())[:40] or "report"
        st.download_button(
            label="⬇️ Download Markdown",
            data=st.session_state.final_report,
            file_name=f"{safe_filename}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown(st.session_state.final_report)
